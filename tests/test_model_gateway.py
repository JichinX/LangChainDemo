from __future__ import annotations

import asyncio

from agent_platform.model import ModelGateway


class StaticChain:
    def __init__(self, text: str | None = None, error: Exception | None = None) -> None:
        self.text = text
        self.error = error

    async def astream(self, inputs):
        if self.error:
            raise self.error
        yield self.text or ""


def gateway_with_chains(
    *,
    primary,
    fallback=None,
    light=None,
) -> ModelGateway:
    gateway = ModelGateway.__new__(ModelGateway)
    gateway._chain = primary
    gateway._fallback_chain = fallback
    gateway._light_chain = light
    gateway._model_name = "primary-model"
    gateway._fallback_model_name = "fallback-model"
    gateway._light_model_name = "light-model"
    gateway._timeout_seconds = 5
    gateway._strict = True
    gateway._model = None
    gateway._fallback_model = None
    gateway._light_model = None
    return gateway


def test_gateway_falls_back_to_secondary_model() -> None:
    async def scenario() -> None:
        gateway = gateway_with_chains(
            primary=StaticChain(error=TimeoutError("primary timeout")),
            fallback=StaticChain("fallback answer"),
        )
        result = await gateway.generate(
            system_prompt="system",
            user_prompt="question",
            fallback="offline",
        )
        assert result.text == "fallback answer"
        assert result.source == "langchain_chat_model_fallback"
        assert result.model == "fallback-model"

    asyncio.run(scenario())


def test_gateway_routes_light_role_to_light_model() -> None:
    async def scenario() -> None:
        gateway = gateway_with_chains(
            primary=StaticChain("primary answer"),
            light=StaticChain("light answer"),
        )
        result = await gateway.generate(
            system_prompt="system",
            user_prompt="question",
            fallback="offline",
            model_role="light",
        )
        assert result.text == "light answer"
        assert result.model == "light-model"

    asyncio.run(scenario())
