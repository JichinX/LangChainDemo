from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import aiosqlite

from agent_platform.domain import RunNotFoundError, RunStatus


def _now() -> str:
    return datetime.now(UTC).isoformat()


@dataclass(slots=True)
class RunRecord:
    run_id: str
    scenario: str
    task: str
    status: str
    created_at: str
    updated_at: str
    max_steps: int
    pending_approval: dict[str, Any] | None = None
    result: str = ""
    error: str | None = None
    progress: float = 0.0
    revision: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "scenario": self.scenario,
            "task": self.task,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "max_steps": self.max_steps,
            "pending_approval": self.pending_approval,
            "result": self.result,
            "error": self.error,
            "progress": self.progress,
            "revision": self.revision,
            "metadata": self.metadata,
        }


class RunRepository:
    """Persisted run index stored beside LangGraph checkpoints."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._connection: aiosqlite.Connection | None = None

    async def start(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = await aiosqlite.connect(self._path)
        self._connection.row_factory = aiosqlite.Row
        await self._connection.execute("PRAGMA journal_mode=WAL")
        await self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS agent_runs (
                run_id TEXT PRIMARY KEY,
                scenario TEXT NOT NULL,
                task TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                max_steps INTEGER NOT NULL,
                pending_approval TEXT,
                result TEXT NOT NULL DEFAULT '',
                error TEXT,
                progress REAL NOT NULL DEFAULT 0,
                revision INTEGER NOT NULL DEFAULT 0,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
            """
        )
        await self._connection.commit()

    async def close(self) -> None:
        if self._connection is not None:
            await self._connection.close()
            self._connection = None

    @property
    def connection(self) -> aiosqlite.Connection:
        if self._connection is None:
            raise RuntimeError("run repository is not started")
        return self._connection

    async def save(self, record: RunRecord) -> None:
        if not record.created_at:
            record.created_at = _now()
        record.updated_at = _now()
        await self.connection.execute(
            """
            INSERT INTO agent_runs (
                run_id, scenario, task, status, created_at, updated_at, max_steps,
                pending_approval, result, error, progress, revision, metadata
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                scenario = excluded.scenario,
                task = excluded.task,
                status = excluded.status,
                updated_at = excluded.updated_at,
                max_steps = excluded.max_steps,
                pending_approval = excluded.pending_approval,
                result = excluded.result,
                error = excluded.error,
                progress = excluded.progress,
                revision = excluded.revision,
                metadata = excluded.metadata
            """,
            (
                record.run_id,
                record.scenario,
                record.task,
                record.status,
                record.created_at,
                record.updated_at,
                record.max_steps,
                json.dumps(record.pending_approval, ensure_ascii=False)
                if record.pending_approval
                else None,
                record.result,
                record.error,
                record.progress,
                record.revision,
                json.dumps(record.metadata, ensure_ascii=False),
            ),
        )
        await self.connection.commit()

    async def get(self, run_id: str) -> RunRecord:
        cursor = await self.connection.execute(
            "SELECT * FROM agent_runs WHERE run_id = ?",
            (run_id,),
        )
        row = await cursor.fetchone()
        await cursor.close()
        if row is None:
            raise RunNotFoundError(f"run {run_id} does not exist")
        return self._from_row(row)

    async def list(self, limit: int = 100) -> list[RunRecord]:
        cursor = await self.connection.execute(
            "SELECT * FROM agent_runs ORDER BY created_at DESC LIMIT ?",
            (limit,),
        )
        rows = await cursor.fetchall()
        await cursor.close()
        return [self._from_row(row) for row in rows]

    async def interrupt_active_runs(self) -> int:
        """Make abandoned in-flight runs recoverable after a process restart."""

        active = (
            RunStatus.QUEUED.value,
            RunStatus.RUNNING.value,
            RunStatus.CANCELLING.value,
        )
        placeholders = ",".join("?" for _ in active)
        cursor = await self.connection.execute(
            f"""
            UPDATE agent_runs
            SET status = ?, updated_at = ?
            WHERE status IN ({placeholders})
            """,
            (RunStatus.INTERRUPTED.value, _now(), *active),
        )
        await self.connection.commit()
        return cursor.rowcount

    @staticmethod
    def _from_row(row: aiosqlite.Row) -> RunRecord:
        pending = json.loads(row["pending_approval"]) if row["pending_approval"] else None
        metadata = json.loads(row["metadata"]) if row["metadata"] else {}
        return RunRecord(
            run_id=row["run_id"],
            scenario=row["scenario"],
            task=row["task"],
            status=row["status"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            max_steps=row["max_steps"],
            pending_approval=pending,
            result=row["result"],
            error=row["error"],
            progress=float(row["progress"]),
            revision=row["revision"],
            metadata=metadata,
        )
