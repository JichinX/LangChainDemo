from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

from langgraph.types import interrupt

from agent_platform.domain import (
    AgentState,
    ApprovalDecision,
    ApprovalRequest,
    RunCancelledError,
    StepBudgetExceededError,
)

Node = Callable[[AgentState], Awaitable[dict[str, Any]]]
PayloadFactory = Callable[[AgentState], dict[str, Any]]


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def make_event(event_type: str, node: str, message: str, **data: Any) -> dict[str, Any]:
    return {
        "type": event_type,
        "node": node,
        "message": message,
        "timestamp": utc_now(),
        **data,
    }


def tracked_node(
    *,
    name: str,
    progress: float,
    is_cancelled: Callable[[str], bool],
) -> Callable[[Node], Node]:
    """Apply shared cancellation, budget, timing, status, and event behavior."""

    def decorator(function: Node) -> Node:
        async def wrapped(state: AgentState) -> dict[str, Any]:
            run_id = state["run_id"]
            if is_cancelled(run_id):
                raise RunCancelledError(f"run {run_id} was cancelled")

            step = int(state.get("step", 0)) + 1
            max_steps = int(state.get("max_steps", 16))
            if step > max_steps:
                raise StepBudgetExceededError(f"step budget exhausted ({step - 1}/{max_steps})")

            started = time.perf_counter()
            output = await function(state)
            elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
            output["step"] = step
            output["progress"] = max(0.0, min(1.0, progress))

            events = output.pop("events", [])
            events.append(
                make_event(
                    "node_completed",
                    name,
                    f"{name} completed",
                    duration_ms=elapsed_ms,
                    step=step,
                    progress=progress,
                )
            )
            output["events"] = events
            return output

        wrapped.__name__ = name
        return wrapped

    return decorator


def make_approval_preparer(
    *,
    kind: str,
    title: str,
    payload: PayloadFactory,
    is_cancelled: Callable[[str], bool],
) -> Node:
    @tracked_node(name="prepare_approval", progress=0.75, is_cancelled=is_cancelled)
    async def prepare(state: AgentState) -> dict[str, Any]:
        request: ApprovalRequest = {
            "kind": kind,
            "title": title,
            "payload": payload(state),
            "requested_at": utc_now(),
        }
        return {"pending_approval": request}

    return prepare


def normalize_approval_decision(value: object) -> ApprovalDecision:
    """Validate an approval response without coercing unsafe truthy values."""

    if not isinstance(value, dict):
        raise ValueError("approval response must be an object")
    approved = value.get("approved")
    if not isinstance(approved, bool):
        raise ValueError("approval response 'approved' must be a boolean")
    edits = value.get("edits")
    if edits is None:
        edits = {}
    if not isinstance(edits, dict):
        raise ValueError("approval response 'edits' must be an object")
    approved_roles = value.get("approved_roles")
    if approved_roles is None:
        approved_roles = []
    if not isinstance(approved_roles, list) or not all(
        isinstance(role, str) and role.strip() for role in approved_roles
    ):
        raise ValueError("approval response 'approved_roles' must be a list of strings")
    return {
        "approved": approved,
        "actor": str(value.get("actor") or "human"),
        "approved_roles": [role.strip() for role in approved_roles],
        "comment": str(value.get("comment") or ""),
        "edits": edits,
    }


async def approval_gate(state: AgentState) -> dict[str, Any]:
    """Pause the graph until a human decision is provided through Command(resume=...)."""

    request = state.get("pending_approval")
    if not request:
        raise ValueError("approval gate entered without a pending approval request")

    raw_decision = interrupt(request)
    decision = normalize_approval_decision(raw_decision)
    decision["decided_at"] = utc_now()
    update: dict[str, Any] = {
        "pending_approval": None,
        "approvals": [decision],
        "events": [
            make_event(
                "approval_decided",
                "approval_gate",
                "approved" if decision["approved"] else "rejected",
                approved=decision["approved"],
            )
        ],
    }
    if decision["edits"]:
        update["blackboard"] = decision["edits"]
    return update


def approval_branch(state: AgentState) -> str:
    approvals = state.get("approvals", [])
    if approvals and bool(approvals[-1].get("approved")):
        return "approved"
    return "rejected"
