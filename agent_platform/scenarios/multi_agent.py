from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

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

_CORE_ROLES = ("researcher", "critic", "planner")
_ALLOWED_ROLES = {*_CORE_ROLES, "security_reviewer", "domain_expert"}


class SupervisorDecision(BaseModel):
    roles: list[str] = Field(
        default_factory=lambda: list(_CORE_ROLES),
        description="Specialist roles required for this task.",
    )
    rationale: str = Field(
        default="Use the core research, critique, and planning team.",
        description="Why these roles are needed.",
    )


class SpecialistState(TypedDict, total=False):
    task: str
    specialist_role: str
    feedback: str
    content: str
    generation: dict[str, Any]


class MultiAgentScenario(Scenario):
    metadata = ScenarioMetadata(
        name="multi_agent",
        title="多智能体协作",
        description="Supervisor 分发研究、批判和规划角色，聚合后进入人工审批。",
    )

    def build(self, dependencies: ScenarioDependencies) -> StateGraph[AgentState]:
        graph = StateGraph(AgentState)

        specialist_graph = StateGraph(SpecialistState)

        async def specialist_context(state: SpecialistState) -> dict[str, Any]:
            role = state["specialist_role"]
            feedback = state.get("feedback", "")
            return {"feedback": (f"Role: {role}\nPrevious review feedback: {feedback or 'none'}")}

        async def specialist_generate(state: SpecialistState) -> dict[str, Any]:
            role = state["specialist_role"]
            fallback_by_role = {
                "researcher": "收集已知信息，标记缺失证据和需要验证的假设。",
                "critic": "检查结论可验证性、失败模式、权限边界和回滚方案。",
                "planner": "给出阶段目标、验收标准和人工审批检查点。",
                "security_reviewer": "检查权限边界、敏感数据、攻击面和最小权限原则。",
                "domain_expert": "从任务所属领域补充专业约束和常见失败模式。",
            }
            prompt = dependencies.prompts().select(
                "multi_agent.specialist",
                v1=(f"你是多智能体系统中的 {role}。从该角色视角给出简洁、可执行、可验证的意见。"),
                v2=(
                    f"你是 {role} 专家。只输出该角色独有的判断、风险和验收建议，"
                    "避免重复其他角色的工作。"
                ),
            )
            generation = await dependencies.model.generate(
                system_prompt=prompt.text,
                user_prompt=(f"任务：{state['task']}\n上一轮反馈：{state.get('feedback', '')}"),
                fallback=fallback_by_role.get(role, "从专业角色角度补充风险与建议。"),
                prompt_metadata=prompt.as_dict(),
            )
            return {
                "content": generation.text,
                "generation": generation.as_dict(),
            }

        specialist_graph.add_node("specialist_context", specialist_context)
        specialist_graph.add_node("specialist_generate", specialist_generate)
        specialist_graph.add_edge(START, "specialist_context")
        specialist_graph.add_edge("specialist_context", "specialist_generate")
        specialist_graph.add_edge("specialist_generate", END)
        specialist_app = specialist_graph.compile(name="specialist-subgraph")

        @dependencies.node("supervisor", 0.1)
        async def supervisor(state: AgentState) -> dict[str, Any]:
            user_id = str(state.get("inputs", {}).get("user_id") or "demo-user")
            memories = await dependencies.memory.recall(user_id)
            feedback = state.get("blackboard", {}).get("review_feedback", "")
            sensitive_task = any(
                keyword in state["task"] for keyword in ("安全", "敏感", "权限", "账号", "合规")
            )
            fallback_roles = [*_CORE_ROLES]
            if sensitive_task:
                fallback_roles.append("security_reviewer")
            prompt = dependencies.prompts().select(
                "multi_agent.supervisor",
                v1=(
                    "你是多智能体主管。根据任务和上一轮审核反馈，决定需要的专家角色。"
                    " researcher、critic、planner 是必选核心角色；如果任务涉及安全，"
                    "增加 security_reviewer；涉及领域判断时增加 domain_expert。"
                ),
                v2=(
                    "你是动态多智能体主管。基于任务风险、领域复杂度和上一轮反馈，"
                    "在 researcher、critic、planner 核心角色之外选择安全或领域专家。"
                ),
            )
            decision, generation = await dependencies.model.generate_structured(
                schema=SupervisorDecision,
                model_role="light",
                system_prompt=prompt.text,
                user_prompt=(
                    f"任务：{state['task']}\n审核反馈：{feedback or '无'}\n相关长期记忆：{memories}"
                ),
                fallback=SupervisorDecision(
                    roles=fallback_roles,
                    rationale="Offline heuristic selected the required review roles.",
                ),
                prompt_metadata=prompt.as_dict(),
            )
            selected = {
                str(role).strip() for role in decision.roles if str(role).strip() in _ALLOWED_ROLES
            }
            roles = [*_CORE_ROLES]
            roles.extend(
                role
                for role in ("security_reviewer", "domain_expert")
                if role in selected and role not in roles
            )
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
                ],
                "blackboard": {
                    "supervisor": {
                        "user_id": user_id,
                        "roles": roles,
                        "rationale": decision.rationale,
                        "generation": generation.as_dict(),
                    },
                    "memory": memories,
                },
            }

        def dispatch_specialists(state: AgentState) -> list[Send]:
            return [
                Send(
                    "specialist_team",
                    {
                        **state,
                        "specialist_role": item["role"],
                    },
                )
                for item in state["plan"]
            ]

        @dependencies.node("specialist_team", 0.4)
        async def specialist_team(state: AgentState) -> dict[str, Any]:
            role = state["specialist_role"]
            feedback = state.get("blackboard", {}).get("review_feedback", "")
            result = await specialist_app.ainvoke(
                {
                    "task": state["task"],
                    "specialist_role": role,
                    "feedback": feedback,
                }
            )
            return {
                "findings": [
                    {
                        "role": role,
                        "content": result["content"],
                        "generation": result["generation"],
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
            prompt = dependencies.prompts().select(
                "multi_agent.synthesize",
                v1=("你是多智能体协调者。整合不同角色观点，处理冲突，输出可执行计划与风险边界。"),
                v2=(
                    "你是多智能体裁决者。先指出角色冲突，再给出可执行计划、"
                    "验收标准和明确的停止条件。"
                ),
            )
            generation = await dependencies.model.generate(
                system_prompt=prompt.text,
                user_prompt=f"任务：{state['task']}\n角色意见：\n{perspective_text}",
                fallback=fallback,
                prompt_metadata=prompt.as_dict(),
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
            user_id = str(
                state.get("blackboard", {}).get("supervisor", {}).get("user_id")
                or state.get("inputs", {}).get("user_id")
                or "demo-user"
            )
            await dependencies.memory.remember(
                user_id,
                "last_multi_agent_plan",
                {
                    "task": state["task"],
                    "result": draft[:4_000],
                    "run_id": state["run_id"],
                },
            )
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

        graph.add_node(
            "supervisor",
            supervisor,
            retry_policy=dependencies.model_retry_policy(),
        )
        graph.add_node(
            "specialist_team",
            specialist_team,
            retry_policy=dependencies.model_retry_policy(),
        )
        graph.add_node(
            "synthesize_team",
            synthesize_team,
            retry_policy=dependencies.model_retry_policy(),
        )
        graph.add_node("prepare_approval", prepare_approval)
        graph.add_node("approval_gate", approval_gate)
        graph.add_node("revise_team", revise_team)
        graph.add_node("finalize_team", finalize_team)

        graph.add_edge(START, "supervisor")
        graph.add_conditional_edges(
            "supervisor",
            dispatch_specialists,
            ["specialist_team"],
        )
        graph.add_edge("specialist_team", "synthesize_team")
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
