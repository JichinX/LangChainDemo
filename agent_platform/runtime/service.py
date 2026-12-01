from __future__ import annotations

import asyncio
import uuid
from contextlib import AbstractAsyncContextManager
from typing import Any

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from agent_platform.config import Settings
from agent_platform.domain import (
    AgentState,
    ApprovalDecision,
    RunCancelledError,
    RunConflictError,
    RunNotFoundError,
    RunStatus,
    ScenarioNotFoundError,
    StepBudgetExceededError,
)
from agent_platform.model import ModelGateway
from agent_platform.runtime.nodes import normalize_approval_decision
from agent_platform.runtime.repository import RunRecord, RunRepository
from agent_platform.scenarios import Scenario, builtin_scenarios
from agent_platform.scenarios.base import ScenarioDependencies


class AgentPlatform:
    """Owns graph compilation, persistent runs, and long-running execution."""

    def __init__(
        self,
        settings: Settings,
        *,
        model: ModelGateway | None = None,
        scenarios: tuple[Scenario, ...] | None = None,
    ) -> None:
        self.settings = settings
        self._model = model or ModelGateway(settings)
        self._scenarios = {
            scenario.metadata.name: scenario for scenario in (scenarios or builtin_scenarios())
        }
        self._repository = RunRepository(settings.checkpoint_path)
        self._checkpoint_context: AbstractAsyncContextManager[AsyncSqliteSaver] | None = None
        self._checkpointer: AsyncSqliteSaver | None = None
        self._graphs: dict[str, Any] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._cancel_events: dict[str, asyncio.Event] = {}
        self._transition_lock = asyncio.Lock()
        self._started = False
        self._stopping = False

    async def start(self) -> None:
        if self._started:
            return
        self.settings.prepare_directories()
        await self._repository.start()
        await self._repository.interrupt_active_runs()

        self._checkpoint_context = AsyncSqliteSaver.from_conn_string(
            str(self.settings.checkpoint_path)
        )
        self._checkpointer = await self._checkpoint_context.__aenter__()
        dependencies = ScenarioDependencies(
            settings=self.settings,
            model=self._model,
            is_cancelled=self.is_cancelled,
        )
        self._graphs = {
            name: scenario.build(dependencies).compile(
                checkpointer=self._checkpointer,
                name=f"{name}-agent",
            )
            for name, scenario in self._scenarios.items()
        }
        self._started = True

    async def stop(self) -> None:
        if not self._started:
            return
        self._stopping = True
        tasks = list(self._tasks.values())
        for event in self._cancel_events.values():
            event.set()
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        await self._repository.close()
        if self._checkpoint_context is not None:
            await self._checkpoint_context.__aexit__(None, None, None)
        self._checkpoint_context = None
        self._checkpointer = None
        self._graphs.clear()
        self._started = False
        self._stopping = False

    def list_scenarios(self) -> list[dict[str, Any]]:
        return [
            {
                "name": scenario.metadata.name,
                "title": scenario.metadata.title,
                "description": scenario.metadata.description,
                "supports_human_edits": scenario.metadata.supports_human_edits,
            }
            for scenario in self._scenarios.values()
        ]

    def runtime_info(self) -> dict[str, Any]:
        return {
            "model": self.settings.openai_model,
            "base_url": self.settings.model_base_url,
            "llm_enabled": self._model.enabled,
            "strict_model": self.settings.strict_model,
            "default_max_steps": self.settings.default_max_steps,
        }

    async def start_run(
        self,
        *,
        scenario: str,
        task: str,
        inputs: dict[str, Any] | None = None,
        max_steps: int | None = None,
    ) -> dict[str, Any]:
        self._ensure_started()
        if scenario not in self._scenarios:
            raise ScenarioNotFoundError(f"unknown scenario: {scenario}")
        if not task.strip():
            raise ValueError("task must not be empty")

        run_id = uuid.uuid4().hex
        limit = self.settings.default_max_steps if max_steps is None else max_steps
        if not 2 <= limit <= 50:
            raise ValueError("max_steps must be between 2 and 50")

        initial_state: AgentState = {
            "run_id": run_id,
            "scenario": scenario,
            "task": task.strip(),
            "inputs": inputs or {},
            "status": RunStatus.QUEUED.value,
            "step": 0,
            "max_steps": limit,
            "progress": 0.0,
            "revision": 0,
            "plan": [],
            "findings": [],
            "verification": [],
            "events": [],
            "artifacts": [],
            "approvals": [],
            "blackboard": {},
            "pending_approval": None,
            "result": "",
            "error": None,
        }
        record = RunRecord(
            run_id=run_id,
            scenario=scenario,
            task=task.strip(),
            status=RunStatus.QUEUED.value,
            created_at="",
            updated_at="",
            max_steps=limit,
        )
        await self._repository.save(record)
        self._schedule(run_id, scenario, initial_state)
        return record.as_dict()

    async def resume_run(
        self,
        run_id: str,
        *,
        decision: ApprovalDecision | dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        async with self._transition_lock:
            return await self._resume_run(run_id, decision=decision)

    async def _resume_run(
        self,
        run_id: str,
        *,
        decision: ApprovalDecision | dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self._ensure_started()
        record = await self._get_or_recover(run_id)
        if run_id in self._tasks and not self._tasks[run_id].done():
            raise RunConflictError(f"run {run_id} is already executing")
        if record.status in {
            RunStatus.QUEUED.value,
            RunStatus.INTERRUPTED.value,
        }:
            await self._refresh_interrupted_record(record)
        if record.status in {
            RunStatus.COMPLETED.value,
            RunStatus.REJECTED.value,
            RunStatus.CANCELLED.value,
        }:
            raise RunConflictError(f"run {run_id} is already {record.status}")

        graph = self._graphs[record.scenario]
        config = self._config(run_id)
        snapshot = await graph.aget_state(config)
        payload: Command[Any] | None
        if record.status == RunStatus.AWAITING_APPROVAL.value:
            if decision is None:
                raise RunConflictError("an approval decision is required for this run")
            payload = Command(resume=normalize_approval_decision(decision))
            record.pending_approval = None
        elif snapshot.next:
            payload = None
        else:
            raise RunConflictError(f"run {run_id} has no resumable checkpoint")

        record.status = RunStatus.QUEUED.value
        record.error = None
        await self._repository.save(record)
        self._schedule(run_id, record.scenario, payload)
        return record.as_dict()

    async def cancel_run(self, run_id: str) -> dict[str, Any]:
        async with self._transition_lock:
            return await self._cancel_run(run_id)

    async def _cancel_run(self, run_id: str) -> dict[str, Any]:
        self._ensure_started()
        record = await self._get_or_recover(run_id)
        if record.status in {
            RunStatus.COMPLETED.value,
            RunStatus.REJECTED.value,
            RunStatus.CANCELLED.value,
        }:
            raise RunConflictError(f"run {run_id} is already {record.status}")

        event = self._cancel_events.get(run_id)
        if event is not None:
            event.set()
        task = self._tasks.get(run_id)
        if task is not None and not task.done():
            record.status = RunStatus.CANCELLING.value
            await self._repository.save(record)
            task.cancel()
        else:
            record.status = RunStatus.CANCELLED.value
            record.result = "运行已由用户取消。"
            await self._repository.save(record)
        return record.as_dict()

    async def get_run(self, run_id: str) -> dict[str, Any]:
        self._ensure_started()
        record = await self._get_or_recover(run_id)
        graph = self._graphs[record.scenario]
        snapshot = await graph.aget_state(self._config(run_id))
        if record.status in {
            RunStatus.QUEUED.value,
            RunStatus.INTERRUPTED.value,
        }:
            await self._refresh_interrupted_record(record, snapshot=snapshot)
        values = dict(snapshot.values)
        return {
            **record.as_dict(),
            "state": values,
            "next": list(snapshot.next),
            "checkpoint_id": self._checkpoint_id(snapshot.config),
        }

    async def list_runs(self, limit: int = 100) -> list[dict[str, Any]]:
        self._ensure_started()
        records = await self._repository.list(limit)
        return [record.as_dict() for record in records]

    async def history(self, run_id: str, limit: int = 30) -> list[dict[str, Any]]:
        self._ensure_started()
        record = await self._get_or_recover(run_id)
        graph = self._graphs[record.scenario]
        history: list[dict[str, Any]] = []
        async for snapshot in graph.aget_state_history(
            self._config(run_id),
            limit=limit,
        ):
            values = dict(snapshot.values)
            history.append(
                {
                    "checkpoint_id": self._checkpoint_id(snapshot.config),
                    "status": values.get("status"),
                    "step": values.get("step"),
                    "progress": values.get("progress"),
                    "next": list(snapshot.next),
                    "created_at": snapshot.created_at,
                    "pending_approval": values.get("pending_approval"),
                }
            )
        return history

    async def wait_for_run(self, run_id: str) -> None:
        task = self._tasks.get(run_id)
        if task is not None:
            await task

    def is_cancelled(self, run_id: str) -> bool:
        event = self._cancel_events.get(run_id)
        return bool(event and event.is_set())

    def _schedule(
        self,
        run_id: str,
        scenario: str,
        payload: AgentState | Command[Any] | None,
    ) -> None:
        self._cancel_events[run_id] = asyncio.Event()
        task = asyncio.create_task(
            self._execute(run_id, scenario, payload),
            name=f"agent-run-{run_id}",
        )
        self._tasks[run_id] = task
        task.add_done_callback(lambda _: self._tasks.pop(run_id, None))

    async def _execute(
        self,
        run_id: str,
        scenario: str,
        payload: AgentState | Command[Any] | None,
    ) -> None:
        record = await self._repository.get(run_id)
        record.status = RunStatus.RUNNING.value
        record.error = None
        await self._repository.save(record)
        graph = self._graphs[scenario]
        config = self._config(run_id)
        try:
            await graph.ainvoke(payload, config)
        except asyncio.CancelledError:
            await self._mark_cancelled_or_interrupted(run_id)
        except RunCancelledError:
            await self._mark_cancelled_or_interrupted(run_id, user_cancelled=True)
        except StepBudgetExceededError as exc:
            await self._mark_failed(run_id, str(exc))
        except Exception as exc:
            await self._mark_failed(run_id, f"{type(exc).__name__}: {exc}")
        else:
            await self._settle(run_id, graph, config)
        finally:
            active = self._tasks.get(run_id)
            if active is asyncio.current_task():
                self._cancel_events.pop(run_id, None)

    async def _settle(self, run_id: str, graph: Any, config: dict[str, Any]) -> None:
        record = await self._repository.get(run_id)
        snapshot = await graph.aget_state(config)
        values = dict(snapshot.values)
        pending = values.get("pending_approval")
        if snapshot.next:
            if pending:
                record.status = RunStatus.AWAITING_APPROVAL.value
            else:
                record.status = RunStatus.INTERRUPTED.value
        else:
            graph_status = str(values.get("status", ""))
            if graph_status in RunStatus:
                record.status = graph_status
            else:
                record.status = RunStatus.COMPLETED.value
        record.pending_approval = pending
        record.result = str(values.get("result", ""))
        record.error = values.get("error")
        record.progress = float(values.get("progress", record.progress))
        record.revision = int(values.get("revision", record.revision))
        record.metadata = {
            "step": values.get("step", 0),
            "event_count": len(values.get("events", [])),
            "artifact_count": len(values.get("artifacts", [])),
        }
        await self._repository.save(record)

    async def _mark_cancelled_or_interrupted(
        self,
        run_id: str,
        *,
        user_cancelled: bool = False,
    ) -> None:
        record = await self._repository.get(run_id)
        if self._stopping and not user_cancelled:
            record.status = RunStatus.INTERRUPTED.value
        else:
            record.status = RunStatus.CANCELLED.value
            record.result = record.result or "运行已取消。"
        await self._repository.save(record)

    async def _mark_failed(self, run_id: str, message: str) -> None:
        record = await self._repository.get(run_id)
        record.status = RunStatus.FAILED.value
        record.error = message
        await self._repository.save(record)

    async def _get_or_recover(self, run_id: str) -> RunRecord:
        try:
            return await self._repository.get(run_id)
        except RunNotFoundError:
            pass

        config = self._config(run_id)
        for scenario, graph in self._graphs.items():
            snapshot = await graph.aget_state(config)
            if not snapshot.values:
                continue
            values = dict(snapshot.values)
            pending = values.get("pending_approval")
            status = (
                RunStatus.AWAITING_APPROVAL.value
                if snapshot.next and pending
                else RunStatus.INTERRUPTED.value
                if snapshot.next
                else str(values.get("status", RunStatus.COMPLETED.value))
            )
            record = RunRecord(
                run_id=run_id,
                scenario=str(values.get("scenario", scenario)),
                task=str(values.get("task", "")),
                status=status,
                created_at="",
                updated_at="",
                max_steps=int(values.get("max_steps", self.settings.default_max_steps)),
                pending_approval=pending,
                result=str(values.get("result", "")),
                error=values.get("error"),
                progress=float(values.get("progress", 0)),
                revision=int(values.get("revision", 0)),
            )
            await self._repository.save(record)
            return record
        raise RunNotFoundError(f"run {run_id} does not exist")

    async def _refresh_interrupted_record(
        self,
        record: RunRecord,
        *,
        snapshot: Any | None = None,
    ) -> None:
        """Reconcile metadata left behind by an abrupt process exit."""

        task = self._tasks.get(record.run_id)
        if task is not None and not task.done():
            return
        graph = self._graphs[record.scenario]
        current = snapshot or await graph.aget_state(self._config(record.run_id))
        values = dict(current.values)
        pending = values.get("pending_approval")
        if current.next:
            derived = RunStatus.AWAITING_APPROVAL.value if pending else RunStatus.INTERRUPTED.value
        else:
            graph_status = str(values.get("status", ""))
            derived = graph_status if graph_status in RunStatus else RunStatus.COMPLETED.value
        if derived == record.status:
            return
        record.status = derived
        record.pending_approval = pending
        record.result = str(values.get("result", record.result))
        record.progress = float(values.get("progress", record.progress))
        record.error = values.get("error")
        await self._repository.save(record)

    @staticmethod
    def _config(run_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": run_id}}

    @staticmethod
    def _checkpoint_id(config: dict[str, Any] | None) -> str | None:
        if not config:
            return None
        return config.get("configurable", {}).get("checkpoint_id")

    def _ensure_started(self) -> None:
        if not self._started:
            raise RuntimeError("AgentPlatform.start() must be called first")
