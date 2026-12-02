from __future__ import annotations

import operator
from enum import StrEnum
from typing import Annotated, Any, TypedDict


class RunStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    AWAITING_APPROVAL = "awaiting_approval"
    INTERRUPTED = "interrupted"
    COMPLETED = "completed"
    REJECTED = "rejected"
    CANCELLING = "cancelling"
    CANCELLED = "cancelled"
    FAILED = "failed"


def merge_blackboard(
    left: dict[str, Any] | None,
    right: dict[str, Any] | None,
) -> dict[str, Any]:
    """Merge concurrent node updates without losing unrelated keys."""

    return {**(left or {}), **(right or {})}


def max_number(left: float | int | None, right: float | int | None) -> float | int:
    return max(left or 0, right or 0)


class AgentState(TypedDict, total=False):
    """Common graph state used by all scenarios.

    Reducers are deliberately defined only for append/merge channels. Scalar fields
    use LangGraph's last-value semantics, which keeps resumable state predictable.
    """

    run_id: str
    scenario: str
    task: str
    inputs: dict[str, Any]
    execution_mode: str
    fault_mode: str | None
    status: str
    step: Annotated[int, max_number]
    max_steps: int
    progress: Annotated[float, max_number]
    revision: int
    plan: list[dict[str, Any]]
    findings: Annotated[list[dict[str, Any]], operator.add]
    verification: Annotated[list[dict[str, Any]], operator.add]
    events: Annotated[list[dict[str, Any]], operator.add]
    artifacts: Annotated[list[dict[str, Any]], operator.add]
    approvals: Annotated[list[dict[str, Any]], operator.add]
    blackboard: Annotated[dict[str, Any], merge_blackboard]
    pending_approval: dict[str, Any] | None
    result: str
    error: str | None

    # Internal fan-out fields. They are part of the schema so Send payloads
    # remain checkpointable and visible in history.
    research_query: str
    specialist_role: str


class ApprovalRequest(TypedDict):
    kind: str
    title: str
    payload: dict[str, Any]
    requested_at: str


class ApprovalDecision(TypedDict, total=False):
    approved: bool
    actor: str
    approved_roles: list[str]
    comment: str
    edits: dict[str, Any]
    decided_at: str


class PlatformError(Exception):
    """Base error for API-friendly platform failures."""


class RunNotFoundError(PlatformError):
    pass


class ScenarioNotFoundError(PlatformError):
    pass


class RunConflictError(PlatformError):
    pass


class RunCancelledError(PlatformError):
    pass


class StepBudgetExceededError(PlatformError):
    pass
