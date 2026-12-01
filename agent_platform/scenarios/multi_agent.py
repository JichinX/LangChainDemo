from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from agent_platform.domain import AgentState
from agent_platform.runtime.nodes import (
    approval_branch,
    approval_gate,
    make_approval_preparer,
)
from agent_platform.scenarios.base import (
    Scenario,
    ScenarioDependencies,
    ScenarioMetadata,
)


class MultiAgentScenario(Scenario):
    metadata = ScenarioMetadata(
        name="multi_agent",
        title="多智能体协作",
        description="Supervisor 分发研究、批判和规划角色，聚合后进入人工审批。",
    )

    def build(self, dependencies: ScenarioDependencies) -> StateGraph[AgentState]:
        graph = StateGraph(AgentState)

        @dependencies.node("supervisor", 0.1)
        async def supervisor(state: AgentState) -> dict[str, Any]:
            roles = ["researcher", "critic", "planner"]
            revision = int(state.get("revision", 0))
            return {
                "plan": [
                    {
                        "id": role,
                        "role": role,
                        "revision": revision,
                        "status": "assigned",
                    }
                    for role in roles
                ]
            }

        def dispatch_specialists(state: AgentState) -> list[Send]:
            return [
                Send(
                    "specialist",
                    {
                        **state,
                        "specialist_role": item["role"],
                    },
                )
                for item in state["plan"]
            ]

        @dependencies.node("specialist", 0.4)
        async def specialist(state: AgentState) -> dict[str, Any]:
            role = state["specialist_role"]
            feedback = state.get("blackboard", {}).get("review_feedback", "")
            fallback_by_role = {
                "researcher": "收集已知信息，标记缺失证据和需要验证的假设。",
                "critic": "检查结论可验证性、失败模式、权限边界和回滚方案。",
                "planner": "给出阶段目标、验收标准和人工审批检查点。",
            }
            generation = await dependencies.model.generate(
                system_prompt=f"你是多智能体系统中的 {role}，从该角色视角给出简洁、可执行的意见。",
                user_prompt=f"任务：{state['task']}\n上一轮反馈：{feedback}",
                fallback=fallback_by_role[role],
            )
            return {
                "findings": [
                    {
                        "role": role,
                        "content": generation.text,
                        "generation": generation.as_dict(),
                    }
                ]
            }

        @dependencies.node("synthesize_team", 0.65)
        async def synthesize_team(state: AgentState) -> dict[str, Any]:
            findings = state.get("findings", [])
            perspective_text = "\n".join(f"[{item['role']}] {item['content']}" for item in findings)
            feedback = state.get("blackboard", {}).get("review_feedback", "")
            fallback = (
                f"# 协作结论\n\n任务：{state['task']}\n\n"
                f"{perspective_text}\n\n"
                f"审核反馈：{feedback or '无'}\n\n"
                "执行前需通过人工审批，并保留可回滚路径。"
            )
            generation = await dependencies.model.generate(
                system_prompt=(
                    "你是多智能体协调者。整合不同角色观点，处理冲突，输出可执行计划与风险边界。"
                ),
                user_prompt=f"任务：{state['task']}\n角色意见：\n{perspective_text}",
                fallback=fallback,
            )
            return {
                "result": generation.text,
                "blackboard": {
                    "draft": generation.text,
                    "generation": generation.as_dict(),
                },
            }

        prepare_approval = make_approval_preparer(
            kind="multi_agent_plan",
            title="多智能体方案待审核",
            payload=lambda state: {
                "draft": state["blackboard"].get("draft", state.get("result", "")),
                "roles": [item.get("role") for item in state.get("findings", [])],
            },
            is_cancelled=dependencies.is_cancelled,
        )

        @dependencies.node("revise_team", 0.7)
        async def revise_team(state: AgentState) -> dict[str, Any]:
            decision = state.get("approvals", [])[-1]
            return {
                "revision": int(state.get("revision", 0)) + 1,
                "blackboard": {
                    "review_feedback": decision.get("comment", ""),
                },
            }

        @dependencies.node("finalize_team", 1.0)
        async def finalize_team(state: AgentState) -> dict[str, Any]:
            draft = state.get("blackboard", {}).get("draft", state.get("result", ""))
            return {
                "status": "completed",
                "result": draft,
                "artifacts": [
                    {
                        "kind": "markdown",
                        "name": "multi-agent-plan.md",
                        "content": draft,
                    }
                ],
            }

        graph.add_node("supervisor", supervisor)
        graph.add_node("specialist", specialist)
        graph.add_node("synthesize_team", synthesize_team)
        graph.add_node("prepare_approval", prepare_approval)
        graph.add_node("approval_gate", approval_gate)
        graph.add_node("revise_team", revise_team)
        graph.add_node("finalize_team", finalize_team)

        graph.add_edge(START, "supervisor")
        graph.add_conditional_edges("supervisor", dispatch_specialists, ["specialist"])
        graph.add_edge("specialist", "synthesize_team")
        graph.add_edge("synthesize_team", "prepare_approval")
        graph.add_edge("prepare_approval", "approval_gate")
        graph.add_conditional_edges(
            "approval_gate",
            approval_branch,
            {
                "approved": "finalize_team",
                "rejected": "revise_team",
            },
        )
        graph.add_edge("revise_team", "supervisor")
        graph.add_edge("finalize_team", END)
        return graph
