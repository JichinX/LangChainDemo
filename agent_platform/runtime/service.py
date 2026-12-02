from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager, asynccontextmanager, suppress
from typing import Any

import aiosqlite
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.store.sqlite.aio import AsyncSqliteStore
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
from agent_platform.execution import (
    ExecutionMode,
    ExecutionScope,
    reset_execution_scope,
    set_execution_scope,
)
from agent_platform.memory import LongTermMemory
from agent_platform.model import ModelGateway
from agent_platform.runtime.nodes import make_event, normalize_approval_decision, utc_now
from agent_platform.runtime.repository import RunRecord, RunRepository
from agent_platform.scenarios import Scenario, builtin_scenarios
from agent_platform.scenarios.base import ScenarioDependencies
from agent_platform.tools import safe_workspace_path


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
        self._store_connection: aiosqlite.Connection | None = None
        self._store: AsyncSqliteStore | None = None
        self._memory: LongTermMemory | None = None
        self._graphs: dict[str, Any] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._run_options: dict[str, dict[str, Any]] = {}
        self._run_metrics: dict[str, dict[str, Any]] = {}
        self._cancel_events: dict[str, asyncio.Event] = {}
        self._event_queues: dict[str, set[asyncio.Queue[str]]] = {}
        self._trace_history: dict[str, list[dict[str, Any]]] = {}
        self._transition_lock = asyncio.Lock()
        self._started = False
        self._stopping = False

    async def start(self) -> None:
        if self._started:
            return
        self.settings.prepare_directories()
        await self._repository.start()
        await self._repository.interrupt_active_runs()

        memory_path = self.settings.memory_path or self.settings.checkpoint_path.with_name(
            "agent_memory.sqlite"
        )
        memory_path.parent.mkdir(parents=True, exist_ok=True)
        self._store_connection = await aiosqlite.connect(memory_path, isolation_level=None)
        self._store = AsyncSqliteStore(self._store_connection)
        await self._store.setup()
        self._memory = LongTermMemory(self._store)
        self._checkpoint_context = AsyncSqliteSaver.from_conn_string(
            str(self.settings.checkpoint_path)
        )
        self._checkpointer = await self._checkpoint_context.__aenter__()
        dependencies = ScenarioDependencies(
            settings=self.settings,
            model=self._model,
            memory=self._memory,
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
        if self._store is not None:
            await self._store.stop_ttl_sweeper()
            worker = getattr(self._store, "_task", None)
            if worker is not None and not worker.done():
                worker.cancel()
                with suppress(asyncio.CancelledError):
                    await worker
        if self._store_connection is not None:
            await self._store_connection.close()
        await self._repository.close()
        if self._checkpoint_context is not None:
            await self._checkpoint_context.__aexit__(None, None, None)
        self._checkpoint_context = None
        self._checkpointer = None
        self._store = None
        self._store_connection = None
        self._memory = None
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
            "long_term_memory": True,
            "prompt_variant": self.settings.prompt_variant,
            "fallback_model": self.settings.fallback_model,
            "light_model": self.settings.light_model,
        }

    async def get_memory(self, user_id: str) -> list[dict[str, Any]]:
        self._ensure_started()
        if self._memory is None:
            raise RuntimeError("long-term memory is not initialized")
        return await self._memory.recall(user_id)

    async def list_workspace_files(self, limit: int = 200) -> list[dict[str, Any]]:
        root = self.settings.workspace_root

        def collect() -> list[dict[str, Any]]:
            files: list[dict[str, Any]] = []
            for path in root.rglob("*"):
                if not path.is_file():
                    continue
                relative = path.relative_to(root)
                if any(part.startswith(".") for part in relative.parts):
                    continue
                stat = path.stat()
                files.append(
                    {
                        "path": str(relative),
                        "size": stat.st_size,
                        "modified_at": stat.st_mtime,
                        "suffix": path.suffix,
                    }
                )
            files.sort(key=lambda item: item["modified_at"], reverse=True)
            return files[:limit]

        return await asyncio.to_thread(collect)

    async def read_workspace_file(self, relative_path: str) -> dict[str, Any]:
        target = safe_workspace_path(self.settings.workspace_root, relative_path)

        def read() -> dict[str, Any]:
            if not target.is_file():
                raise RunNotFoundError(f"workspace file not found: {relative_path}")
            if target.stat().st_size > 200_000:
                raise RunConflictError("workspace preview exceeds the 200 KB limit")
            try:
                content = target.read_text(encoding="utf-8")
            except UnicodeDecodeError as exc:
                raise RunConflictError("workspace preview requires UTF-8 text") from exc
            return {
                "path": relative_path,
                "content": content,
                "size": target.stat().st_size,
            }

        return await asyncio.to_thread(read)

    async def start_run(
        self,
        *,
        scenario: str,
        task: str,
        inputs: dict[str, Any] | None = None,
        max_steps: int | None = None,
        execution_mode: ExecutionMode = "live",
        fault_mode: str | None = None,
    ) -> dict[str, Any]:
        self._ensure_started()
        if scenario not in self._scenarios:
            raise ScenarioNotFoundError(f"unknown scenario: {scenario}")
        if not task.strip():
            raise ValueError("task must not be empty")
        if execution_mode not in {"live", "replay"}:
            raise ValueError("execution_mode must be 'live' or 'replay'")

        run_id = uuid.uuid4().hex
        limit = self.settings.default_max_steps if max_steps is None else max_steps
        if not 2 <= limit <= 50:
            raise ValueError("max_steps must be between 2 and 50")

        initial_state: AgentState = {
            "run_id": run_id,
            "scenario": scenario,
            "task": task.strip(),
            "inputs": inputs or {},
            "execution_mode": execution_mode,
            "fault_mode": fault_mode,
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
            metadata={
                "execution_mode": execution_mode,
                "fault_mode": fault_mode,
            },
        )
        await self._repository.save(record)
        self._schedule(
            run_id,
            scenario,
            initial_state,
            {"execution_mode": execution_mode, "fault_mode": fault_mode},
        )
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
        self._schedule(
            run_id,
            record.scenario,
            payload,
            {
                "execution_mode": record.metadata.get("execution_mode", "live"),
                "fault_mode": record.metadata.get("fault_mode"),
            },
        )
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
            self._publish_event(run_id, "cancelled")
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

    async def get_checkpoint(
        self,
        run_id: str,
        checkpoint_id: str,
    ) -> dict[str, Any]:
        self._ensure_started()
        record = await self._get_or_recover(run_id)
        graph = self._graphs[record.scenario]
        async for snapshot in graph.aget_state_history(
            self._config(run_id),
            limit=200,
        ):
            if self._checkpoint_id(snapshot.config) != checkpoint_id:
                continue
            return {
                "run_id": run_id,
                "checkpoint_id": checkpoint_id,
                "created_at": snapshot.created_at,
                "next": list(snapshot.next),
                "values": dict(snapshot.values),
                "metadata": dict(snapshot.metadata or {}),
            }
        raise RunNotFoundError(f"checkpoint {checkpoint_id} does not exist for run {run_id}")

    async def fork_run(
        self,
        run_id: str,
        *,
        checkpoint_id: str,
        updates: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self._ensure_started()
        source = await self._get_or_recover(run_id)
        graph = self._graphs[source.scenario]
        target = None
        async for snapshot in graph.aget_state_history(
            self._config(run_id),
            limit=200,
        ):
            if self._checkpoint_id(snapshot.config) == checkpoint_id:
                target = snapshot
                break
        if target is None:
            raise RunNotFoundError(f"checkpoint {checkpoint_id} does not exist for run {run_id}")

        values = dict(target.values)
        completed_nodes = [
            event.get("node")
            for event in values.get("events", [])
            if event.get("type") == "node_completed" and event.get("node")
        ]
        if not completed_nodes:
            raise RunConflictError("the selected checkpoint has no completed node to fork from")
        new_run_id = uuid.uuid4().hex
        values["run_id"] = new_run_id
        values["status"] = RunStatus.QUEUED.value
        values["result"] = ""
        values["error"] = None
        values.update(updates or {})
        values["events"] = [
            *values.get("events", []),
            make_event(
                "checkpoint_forked",
                "checkpoint_fork",
                f"forked from {run_id} at {checkpoint_id}",
                source_run_id=run_id,
                source_checkpoint_id=checkpoint_id,
            ),
        ]

        new_config = self._config(new_run_id)
        await graph.aupdate_state(
            new_config,
            values,
            as_node=completed_nodes[-1],
        )
        record = RunRecord(
            run_id=new_run_id,
            scenario=source.scenario,
            task=str(values.get("task", source.task)),
            status=RunStatus.QUEUED.value,
            created_at="",
            updated_at="",
            max_steps=int(values.get("max_steps", source.max_steps)),
            metadata={
                **source.metadata,
                "execution_mode": values.get("execution_mode", "live"),
                "fault_mode": values.get("fault_mode"),
                "forked_from": run_id,
                "forked_checkpoint": checkpoint_id,
                "forked_at": utc_now(),
            },
        )
        await self._repository.save(record)
        self._schedule(
            new_run_id,
            source.scenario,
            None,
            {
                "execution_mode": record.metadata.get("execution_mode", "live"),
                "fault_mode": record.metadata.get("fault_mode"),
            },
        )
        return record.as_dict()

    async def get_trace(self, run_id: str) -> dict[str, Any]:
        detail = await self.get_run(run_id)
        state = detail.get("state", {})
        events = state.get("events", [])
        nodes = [
            {
                "node": event.get("node"),
                "type": event.get("type"),
                "step": event.get("step"),
                "duration_ms": event.get("duration_ms"),
                "timestamp": event.get("timestamp"),
                "message": event.get("message"),
            }
            for event in events
        ]

        model_calls: list[dict[str, Any]] = []
        for label, generation in (
            ("workflow", state.get("blackboard", {}).get("generation")),
            (
                "supervisor",
                state.get("blackboard", {}).get("supervisor", {}).get("generation"),
            ),
        ):
            if isinstance(generation, dict) and generation.get("source"):
                model_calls.append({"scope": label, **generation})

        tools: list[dict[str, Any]] = []
        for finding in state.get("findings", []):
            generation = finding.get("generation")
            if isinstance(generation, dict) and generation.get("source"):
                model_calls.append(
                    {
                        "scope": f"finding:{finding.get('role') or finding.get('query')}",
                        **generation,
                    }
                )
            for tool_run in finding.get("tool_runs", []):
                tools.append(
                    {
                        "context": finding.get("query") or finding.get("role"),
                        **tool_run,
                    }
                )

        return {
            "run_id": run_id,
            "scenario": detail["scenario"],
            "status": detail["status"],
            "execution_mode": state.get("execution_mode", "live"),
            "fault_mode": state.get("fault_mode"),
            "nodes": nodes,
            "model_calls": model_calls,
            "tools": tools,
            "events": self._trace_history.get(run_id, []),
            "approvals": state.get("approvals", []),
            "verification": state.get("verification", []),
            "test_result": state.get("blackboard", {}).get("test_result"),
            "metrics": self._run_metrics.get(
                run_id,
                detail.get("metadata", {}).get("metrics", {}),
            ),
            "counts": {
                "nodes": len(nodes),
                "model_calls": len(model_calls),
                "tool_calls": len(tools),
                "approvals": len(state.get("approvals", [])),
            },
        }

    async def wait_for_run(self, run_id: str) -> None:
        task = self._tasks.get(run_id)
        if task is not None:
            await task

    @asynccontextmanager
    async def subscribe_run(
        self,
        run_id: str,
    ) -> AsyncIterator[asyncio.Queue[dict[str, Any]]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=512)
        subscribers = self._event_queues.setdefault(run_id, set())
        subscribers.add(queue)
        for event in self._trace_history.get(run_id, []):
            queue.put_nowait(event)
        try:
            yield queue
        finally:
            subscribers.discard(queue)
            if not subscribers:
                self._event_queues.pop(run_id, None)

    def _publish_event(
        self,
        run_id: str,
        event_type: str,
        payload: dict[str, Any] | None = None,
    ) -> None:
        event = {
            "kind": "state" if payload is None else "trace",
            "event": event_type,
            **(payload or {}),
        }
        for queue in list(self._event_queues.get(run_id, ())):
            if queue.full():
                with suppress(asyncio.QueueEmpty):
                    queue.get_nowait()
            queue.put_nowait(event)

    def _handle_trace_event(self, run_id: str, event: dict[str, Any]) -> None:
        history = self._trace_history.setdefault(run_id, [])
        history.append({"kind": "trace", **event})
        if len(history) > 1_000:
            del history[:-1_000]
        metrics = self._run_metrics.setdefault(
            run_id,
            {
                "model_calls": 0,
                "model_duration_ms": 0.0,
                "input_chars": 0,
                "output_chars": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "tool_calls": 0,
                "tool_errors": 0,
                "tool_duration_ms": 0.0,
                "stream_chunks": 0,
            },
        )
        event_type = event.get("event")
        if event_type == "model_start":
            metrics["model_calls"] += 1
        elif event_type == "model_end":
            metrics["model_duration_ms"] += float(event.get("duration_ms") or 0)
            metrics["input_chars"] += int(event.get("input_chars") or 0)
            metrics["output_chars"] += int(event.get("output_chars") or 0)
            metrics["input_tokens"] += int(event.get("input_tokens") or 0)
            metrics["output_tokens"] += int(event.get("output_tokens") or 0)
        elif event_type == "tool_start":
            metrics["tool_calls"] += 1
        elif event_type == "tool_end":
            metrics["tool_duration_ms"] += float(event.get("duration_ms") or 0)
            if event.get("error"):
                metrics["tool_errors"] += 1
        elif event_type == "token":
            metrics["stream_chunks"] += 1
        self._publish_event(run_id, str(event_type), event)

    def is_cancelled(self, run_id: str) -> bool:
        event = self._cancel_events.get(run_id)
        return bool(event and event.is_set())

    def _schedule(
        self,
        run_id: str,
        scenario: str,
        payload: AgentState | Command[Any] | None,
        options: dict[str, Any],
    ) -> None:
        self._cancel_events[run_id] = asyncio.Event()
        self._run_options[run_id] = options
        task = asyncio.create_task(
            self._execute(run_id, scenario, payload, options),
            name=f"agent-run-{run_id}",
        )
        self._tasks[run_id] = task
        task.add_done_callback(lambda _: self._tasks.pop(run_id, None))

    async def _execute(
        self,
        run_id: str,
        scenario: str,
        payload: AgentState | Command[Any] | None,
        options: dict[str, Any],
    ) -> None:
        record = await self._repository.get(run_id)
        self._run_metrics[run_id] = {
            "model_calls": 0,
            "model_duration_ms": 0.0,
            "input_chars": 0,
            "output_chars": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "tool_calls": 0,
            "tool_errors": 0,
            "tool_duration_ms": 0.0,
            "stream_chunks": 0,
            **record.metadata.get("metrics", {}),
        }
        record.status = RunStatus.RUNNING.value
        record.error = None
        await self._repository.save(record)
        graph = self._graphs[scenario]
        config = self._config(run_id)
        scope_token = set_execution_scope(
            ExecutionScope(
                mode=options.get("execution_mode", "live"),
                fault_mode=options.get("fault_mode"),
                event_sink=lambda event: self._handle_trace_event(run_id, event),
            )
        )
        try:
            async for _ in graph.astream(payload, config, stream_mode="values"):
                self._publish_event(run_id, "state")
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
            reset_execution_scope(scope_token)
            self._run_options.pop(run_id, None)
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
            **record.metadata,
            "step": values.get("step", 0),
            "event_count": len(values.get("events", [])),
            "artifact_count": len(values.get("artifacts", [])),
            "metrics": self._run_metrics.get(run_id, {}),
        }
        await self._repository.save(record)
        self._publish_event(run_id, "terminal")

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
        self._publish_event(run_id, "terminal")

    async def _mark_failed(self, run_id: str, message: str) -> None:
        record = await self._repository.get(run_id)
        record.status = RunStatus.FAILED.value
        record.error = message
        await self._repository.save(record)
        self._publish_event(run_id, "terminal")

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
                metadata={
                    "execution_mode": values.get("execution_mode", "live"),
                    "fault_mode": values.get("fault_mode"),
                },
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
