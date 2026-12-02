from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Literal

ExecutionMode = Literal["live", "replay"]


@dataclass(slots=True)
class ExecutionScope:
    mode: ExecutionMode = "live"
    fault_mode: str | None = None
    triggered_faults: set[str] = field(default_factory=set)
    event_sink: Callable[[dict[str, Any]], None] | None = None


_CURRENT_SCOPE: ContextVar[ExecutionScope | None] = ContextVar(
    "agent_execution_scope",
    default=None,
)


def current_execution_scope() -> ExecutionScope:
    return _CURRENT_SCOPE.get() or ExecutionScope()


def set_execution_scope(scope: ExecutionScope | None):
    return _CURRENT_SCOPE.set(scope)


def reset_execution_scope(token) -> None:
    _CURRENT_SCOPE.reset(token)


def should_use_live_model() -> bool:
    return current_execution_scope().mode != "replay"


def inject_fault_once(name: str) -> None:
    scope = _CURRENT_SCOPE.get()
    if scope is None or scope.fault_mode != name:
        return
    if name in scope.triggered_faults:
        return
    scope.triggered_faults.add(name)
    if name == "model_timeout":
        raise TimeoutError("injected model timeout")
    if name == "tool_error":
        raise RuntimeError("injected tool failure")


def emit_trace(event_type: str, **data: Any) -> None:
    scope = _CURRENT_SCOPE.get()
    if scope is None or scope.event_sink is None:
        return
    scope.event_sink({"event": event_type, **data})
