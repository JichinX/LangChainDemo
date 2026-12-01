from __future__ import annotations

import math
from typing import Any

from langgraph.graph import END, START, StateGraph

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


class ApprovalWorkflowScenario(Scenario):
    metadata = ScenarioMetadata(
        name="approval",
        title="审批工作流",
        description="根据金额和风险生成审批策略，人工确认后幂等执行。",
    )

    def build(self, dependencies: ScenarioDependencies) -> StateGraph[AgentState]:
        graph = StateGraph(AgentState)

        @dependencies.node("evaluate_policy", 0.2)
        async def evaluate_policy(state: AgentState) -> dict[str, Any]:
            inputs = state.get("inputs", {})
            try:
                amount = float(inputs.get("amount", 0))
            except TypeError, ValueError:
                amount = 0.0
            if not math.isfinite(amount) or amount < 0:
                raise ValueError("amount must be a finite non-negative number")
            category = str(inputs.get("category", "general"))
            risk = str(inputs.get("risk", "low")).lower()

            approvers = ["manager"]
            if amount >= 5_000:
                approvers.append("finance")
            if risk in {"high", "critical"}:
                approvers.append("risk_owner")
            policy = {
                "amount": amount,
                "category": category,
                "risk": risk,
                "required_approvers": approvers,
                "decision": "manual_review",
            }
            return {"blackboard": {"policy": policy}}

        def required_roles(state: AgentState) -> list[str]:
            return list(state["blackboard"]["policy"]["required_approvers"])

        def approved_roles(state: AgentState) -> list[str]:
            roles: set[str] = set()
            for approval in state.get("approvals", []):
                if approval.get("approved"):
                    roles.update(approval.get("approved_roles", []))
            return sorted(roles)

        prepare_approval = make_approval_preparer(
            kind="business_action",
            title="业务操作待审批",
            payload=lambda state: {
                "task": state["task"],
                "policy": state["blackboard"]["policy"],
                "requester": state.get("inputs", {}).get("requester", "unknown"),
                "approved_roles": approved_roles(state),
                "remaining_roles": [
                    role for role in required_roles(state) if role not in approved_roles(state)
                ],
            },
            is_cancelled=dependencies.is_cancelled,
        )

        @dependencies.node("validate_approval_scope", 0.55)
        async def validate_approval_scope(state: AgentState) -> dict[str, Any]:
            latest = state.get("approvals", [])[-1]
            decision_roles = set(latest.get("approved_roles", []))
            if len(decision_roles) != 1:
                raise ValueError("each approval decision must authorize exactly one role")

            required = set(required_roles(state))
            unauthorized = decision_roles - required
            if unauthorized:
                raise ValueError(f"approval role is not required by policy: {sorted(unauthorized)}")

            roles = (set(approved_roles(state)) | decision_roles) & required
            remaining = sorted(required - roles)
            authorization = {
                "required_roles": sorted(required),
                "approved_roles": sorted(roles),
                "remaining_roles": remaining,
                "complete": not remaining,
            }
            update: dict[str, Any] = {
                "blackboard": {"authorization": authorization},
            }
            if not remaining:
                update["verification"] = [
                    {
                        "name": "required_approvers",
                        "passed": True,
                        "approved_roles": sorted(roles),
                    }
                ]
            return update

        def approval_scope_branch(state: AgentState) -> str:
            authorization = state["blackboard"]["authorization"]
            return "approved" if authorization["complete"] else "needs_more_approval"

        @dependencies.node("execute_action", 0.75)
        async def execute_action(state: AgentState) -> dict[str, Any]:
            authorization = state.get("blackboard", {}).get("authorization", {})
            required = set(state["blackboard"]["policy"]["required_approvers"])
            approved = set(authorization.get("approved_roles", []))
            if not authorization.get("complete") or not required.issubset(approved):
                raise ValueError("all required approval roles must approve before execution")

            edits = state.get("blackboard", {}).get("execution_payload", {})
            policy = {**state["blackboard"]["policy"], **edits}
            idempotency_key = str(
                state.get("blackboard", {}).get("idempotency_key")
                or f"{state['run_id']}:{policy['category']}"
            )

            receipt = {
                "receipt_id": f"rcpt-{state['run_id'][:12]}",
                "idempotency_key": idempotency_key,
                "executed": True,
                "policy": policy,
            }
            return {
                "blackboard": {
                    "policy": policy,
                    "receipt": receipt,
                    "idempotency_key": idempotency_key,
                },
                "artifacts": [
                    {
                        "kind": "json",
                        "name": "execution-receipt.json",
                        "content": receipt,
                    }
                ],
            }

        @dependencies.node("complete_approval", 1.0)
        async def complete_approval(state: AgentState) -> dict[str, Any]:
            receipt = state["blackboard"]["receipt"]
            return {
                "status": "completed",
                "result": (
                    f"操作已执行，回执 {receipt['receipt_id']}，"
                    f"幂等键 {receipt['idempotency_key']}。"
                ),
            }

        @dependencies.node("reject_approval", 0.9)
        async def reject_approval(state: AgentState) -> dict[str, Any]:
            decision = state.get("approvals", [])[-1]
            return {
                "status": "rejected",
                "result": f"操作未执行。审批意见：{decision.get('comment') or '无'}",
            }

        graph.add_node("evaluate_policy", evaluate_policy)
        graph.add_node("prepare_approval", prepare_approval)
        graph.add_node("approval_gate", approval_gate)
        graph.add_node("validate_approval_scope", validate_approval_scope)
        graph.add_node("execute_action", execute_action)
        graph.add_node("complete_approval", complete_approval)
        graph.add_node("reject_approval", reject_approval)

        graph.add_edge(START, "evaluate_policy")
        graph.add_edge("evaluate_policy", "prepare_approval")
        graph.add_edge("prepare_approval", "approval_gate")
        graph.add_conditional_edges(
            "approval_gate",
            approval_branch,
            {
                "approved": "validate_approval_scope",
                "rejected": "reject_approval",
            },
        )
        graph.add_conditional_edges(
            "validate_approval_scope",
            approval_scope_branch,
            {
                "needs_more_approval": "prepare_approval",
                "approved": "execute_action",
            },
        )
        graph.add_edge("execute_action", "complete_approval")
        graph.add_edge("complete_approval", END)
        graph.add_edge("reject_approval", END)
        return graph
