from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from langgraph.store.base import BaseStore


class LongTermMemory:
    """Thin project-level policy around LangGraph's cross-thread Store."""

    def __init__(self, store: BaseStore) -> None:
        self._store = store

    @staticmethod
    def _namespace(user_id: str) -> tuple[str, str]:
        return ("agent-memory", user_id)

    async def recall(self, user_id: str, *, limit: int = 8) -> list[dict[str, Any]]:
        items = await self._store.asearch(
            self._namespace(user_id),
            limit=max(1, min(limit, 20)),
        )
        return [
            {
                "key": item.key,
                "value": item.value,
                "updated_at": item.updated_at.isoformat() if item.updated_at else None,
            }
            for item in items
        ]

    async def remember(
        self,
        user_id: str,
        key: str,
        value: dict[str, Any],
    ) -> None:
        await self._store.aput(
            self._namespace(user_id),
            key,
            {
                **value,
                "recorded_at": datetime.now(UTC).isoformat(),
            },
        )
