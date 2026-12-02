from __future__ import annotations

import re
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from agent_platform.domain import AgentState
from agent_platform.execution import emit_trace, inject_fault_once
from agent_platform.model import Generation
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
from agent_platform.tool_agent import ToolAgentResult, ToolCallingAgent
from agent_platform.tools import create_context_search_tool, search_sources


class ResearchScenario(Scenario):
    metadata = ScenarioMetadata(
        name="research",
        title="研究助手",
        description="并行检索用户资料、汇总结论，并在审批后定稿。",
    )

    def build(self, dependencies: ScenarioDependencies) -> StateGraph[AgentState]:
        graph = StateGraph(AgentState)

        @dependencies.node("plan_research", 0.1)
        async def plan_research(state: AgentState) -> dict[str, Any]:
            user_id = str(state.get("inputs", {}).get("user_id") or "demo-user")
            memories = await dependencies.memory.recall(user_id)
            raw_questions = state.get("inputs", {}).get("questions")
            if isinstance(raw_questions, list) and raw_questions:
                questions = [str(item).strip() for item in raw_questions if str(item).strip()]
            else:
                questions = [
                    part.strip() for part in re.split(r"[；;\n]+", state["task"]) if part.strip()
                ]
            if not questions:
                questions = [state["task"]]
            plan = [
                {"id": f"q{index}", "question": question, "status": "pending"}
                for index, question in enumerate(questions[:6], start=1)
            ]
            return {
                "plan": plan,
                "blackboard": {
                    "user_id": user_id,
                    "memory": memories,
                },
            }

        def fan_out_research(state: AgentState) -> list[Send]:
            return [
                Send("research_question", {**state, "research_query": item["question"]})
                for item in state["plan"]
            ]

        @dependencies.node("research_question", 0.35)
        async def research_question(state: AgentState) -> dict[str, Any]:
            query = state["research_query"]
            sources = state.get("inputs", {}).get("sources", [])
            safe_sources = [item for item in sources if isinstance(item, dict)]
            search_tool = create_context_search_tool(safe_sources)
            agent = ToolCallingAgent(
                model=dependencies.model,
                tools=[search_tool],
                max_rounds=3,
                timeout_seconds=dependencies.settings.model_timeout_seconds,
            )

            async def fallback() -> ToolAgentResult:
                inject_fault_once("tool_error")
                emit_trace("tool_start", name="search_corpus", args={"query": query})
                matches = search_sources(query, safe_sources)
                emit_trace("tool_end", name="search_corpus", duration_ms=0)
                return ToolAgentResult(
                    text="",
                    generation=Generation(text="", source="offline_fallback"),
                    tool_runs=(
                        {
                            "name": "search_corpus",
                            "args": {"query": query},
                            "round": 1,
                            "result": matches,
                        },
                    ),
                )

            if safe_sources:
                result = await agent.run(
                    system_prompt=(
                        "你是研究检索智能体。必须调用 search_corpus 工具获取证据，"
                        "可以改写查询并进行多轮检索。不得脱离工具结果回答。"
                    ),
                    user_prompt=(
                        f"总任务：{state['task']}\n当前问题：{query}\n"
                        f"可用资料数量：{len(safe_sources)}"
                    ),
                    fallback=fallback,
                    require_tool_call=True,
                )
            else:
                result = await fallback()
            evidence_by_key: dict[str, dict[str, str]] = {}
            for tool_run in result.tool_runs:
                tool_result = tool_run.get("result")
                if not isinstance(tool_result, list):
                    continue
                for match in tool_result:
                    if not isinstance(match, dict):
                        continue
                    key = f"{match.get('title', '')}:{match.get('excerpt', '')}"
                    evidence_by_key[key] = {
                        "title": str(match.get("title", "")),
                        "excerpt": str(match.get("excerpt", "")),
                        "url": str(match.get("url", "")),
                    }
            matches = list(evidence_by_key.values())
            finding: dict[str, Any] = {
                "query": query,
                "evidence": matches,
                "agent_summary": result.text,
                "generation": result.generation.as_dict(),
                "tool_runs": list(result.tool_runs),
            }
            if not matches:
                finding["note"] = "未提供与该问题匹配的本地资料。"
            return {"findings": [finding]}

        @dependencies.node("synthesize_research", 0.6)
        async def synthesize_research(state: AgentState) -> dict[str, Any]:
            findings = state.get("findings", [])
            evidence_lines = [
                f"- {item['query']}: "
                + (
                    "; ".join(
                        f"{match.get('title')} - {match.get('excerpt')}"
                        for match in item.get("evidence", [])
                    )
                    or item.get("note", "无证据")
                )
                for item in findings
            ]
            feedback = state.get("blackboard", {}).get("review_feedback", "")
            fallback = (
                f"# 研究草稿\n\n任务：{state['task']}\n\n"
                + "\n".join(evidence_lines)
                + (f"\n\n人工反馈：{feedback}" if feedback else "")
                + "\n\n结论仅基于当前提供的资料；未覆盖的事实不做推断。"
            )
            prompt = dependencies.prompts().select(
                "research.synthesize",
                v1=(
                    "你是严谨的研究助手。只能依据用户提供的证据写作，"
                    "明确区分事实和推断，并指出证据缺口。"
                ),
                v2=(
                    "你是证据优先的研究助手。所有事实必须引用输入证据，"
                    "推断必须显式标注，并优先输出关键证据缺口。"
                ),
            )
            generation = await dependencies.model.generate(
                system_prompt=prompt.text,
                user_prompt=(
                    f"任务：{state['task']}\n证据：\n"
                    + "\n".join(evidence_lines)
                    + f"\n人工反馈：{feedback}"
                ),
                fallback=fallback,
                prompt_metadata=prompt.as_dict(),
            )
            return {
                "result": generation.text,
                "blackboard": {
                    "draft": generation.text,
                    "review_feedback": feedback,
                    "generation": generation.as_dict(),
                },
            }

        prepare_approval = make_approval_preparer(
            kind="research_draft",
            title="研究草稿待审核",
            payload=lambda state: {
                "draft": state["blackboard"].get("draft", state.get("result", "")),
                "finding_count": len(state.get("findings", [])),
                "generation": state["blackboard"].get("generation", {}),
                "memory_keys": [
                    item.get("key") for item in state.get("blackboard", {}).get("memory", [])
                ],
            },
            is_cancelled=dependencies.is_cancelled,
        )

        @dependencies.node("revise_research", 0.65)
        async def revise_research(state: AgentState) -> dict[str, Any]:
            approval = state.get("approvals", [])[-1]
            revision = int(state.get("revision", 0)) + 1
            return {
                "revision": revision,
                "blackboard": {
                    "review_feedback": approval.get("comment", ""),
                },
            }

        @dependencies.node("finalize_research", 1.0)
        async def finalize_research(state: AgentState) -> dict[str, Any]:
            draft = state.get("blackboard", {}).get("draft", state.get("result", ""))
            user_id = str(
                state.get("blackboard", {}).get("user_id")
                or state.get("inputs", {}).get("user_id")
                or "demo-user"
            )
            await dependencies.memory.remember(
                user_id,
                "last_research",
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
                        "name": "research-report.md",
                        "content": draft,
                    }
                ],
            }

        graph.add_node("plan_research", plan_research)
        graph.add_node(
            "research_question",
            research_question,
            retry_policy=dependencies.tool_retry_policy(),
        )
        graph.add_node(
            "synthesize_research",
            synthesize_research,
            retry_policy=dependencies.model_retry_policy(),
        )
        graph.add_node("prepare_approval", prepare_approval)
        graph.add_node("approval_gate", approval_gate)
        graph.add_node("revise_research", revise_research)
        graph.add_node("finalize_research", finalize_research)

        graph.add_edge(START, "plan_research")
        graph.add_conditional_edges(
            "plan_research",
            fan_out_research,
            ["research_question"],
        )
        graph.add_edge("research_question", "synthesize_research")
        graph.add_edge("synthesize_research", "prepare_approval")
        graph.add_edge("prepare_approval", "approval_gate")
        graph.add_conditional_edges(
            "approval_gate",
            approval_branch,
            {
                "approved": "finalize_research",
                "rejected": "revise_research",
            },
        )
        graph.add_edge("revise_research", "synthesize_research")
        graph.add_edge("finalize_research", END)
        return graph
