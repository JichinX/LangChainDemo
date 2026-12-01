from __future__ import annotations

import re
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
from agent_platform.tools import search_corpus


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
            return {"plan": plan}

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
            matches = await search_corpus.ainvoke({"query": query, "sources": safe_sources})
            finding: dict[str, Any] = {
                "query": query,
                "evidence": matches,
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
            generation = await dependencies.model.generate(
                system_prompt=(
                    "你是严谨的研究助手。只能依据用户提供的证据写作，"
                    "明确区分事实和推断，并指出证据缺口。"
                ),
                user_prompt=(
                    f"任务：{state['task']}\n证据：\n"
                    + "\n".join(evidence_lines)
                    + f"\n人工反馈：{feedback}"
                ),
                fallback=fallback,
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
        graph.add_node("research_question", research_question)
        graph.add_node("synthesize_research", synthesize_research)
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
