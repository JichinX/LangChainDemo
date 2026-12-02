from __future__ import annotations

import asyncio

from agent_platform.execution import (
    ExecutionScope,
    current_execution_scope,
    reset_execution_scope,
    set_execution_scope,
)
from agent_platform.model import ModelGateway


def test_model_gateway_emits_token_and_model_events() -> None:
    class FakeChain:
        async def astream(self, inputs):
            assert inputs["system_prompt"] == "system"
            yield "hello"
            yield " world"

    async def scenario() -> None:
        events: list[dict] = []
        gateway = ModelGateway.__new__(ModelGateway)
        gateway._chain = FakeChain()
        gateway._model_name = "fake-model"
        gateway._timeout_seconds = 5
        gateway._strict = True
        token = set_execution_scope(ExecutionScope(mode="live", event_sink=events.append))
        try:
            result = await gateway.generate(
                system_prompt="system",
                user_prompt="question",
                fallback="fallback",
            )
        finally:
            reset_execution_scope(token)

        assert result.text == "hello world"
        assert [event["event"] for event in events] == [
            "model_start",
            "token",
            "token",
            "model_end",
        ]

    asyncio.run(scenario())


def test_execution_scope_is_isolated_by_context() -> None:
    async def scenario() -> None:
        first = asyncio.create_task(_scope_mode("replay"))
        second = asyncio.create_task(_scope_mode("live"))
        assert await asyncio.gather(first, second) == ["replay", "live"]

    asyncio.run(scenario())


async def _scope_mode(mode: str) -> str:
    token = set_execution_scope(ExecutionScope(mode=mode))
    try:
        await asyncio.sleep(0)
        return current_execution_scope().mode
    finally:
        reset_execution_scope(token)
