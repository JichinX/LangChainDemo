from __future__ import annotations

import asyncio

from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from agent_platform.execution import ExecutionScope, reset_execution_scope, set_execution_scope
from agent_platform.model import ModelGateway
from agent_platform.tool_agent import ToolAgentResult, ToolCallingAgent


def test_tool_calling_agent_executes_model_selected_tool() -> None:
    @tool
    def lookup(query: str) -> list[str]:
        """Look up a short list of facts."""

        return [f"fact for {query}"]

    class FakeBoundModel:
        def __init__(self) -> None:
            self.calls = 0

        async def ainvoke(self, messages):
            self.calls += 1
            if self.calls == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call-1",
                            "name": "lookup",
                            "args": {"query": "resume"},
                        }
                    ],
                )
            return AIMessage(content="The tool returned the needed fact.")

    class FakeGateway(ModelGateway):
        def __init__(self) -> None:
            self._model_name = "fake"
            self._strict = False
            self.bound = FakeBoundModel()

        def bind_tools(self, tools):
            return self.bound

    async def scenario() -> None:
        gateway = FakeGateway()
        agent = ToolCallingAgent(model=gateway, tools=[lookup], max_rounds=2)
        events: list[dict] = []
        token = set_execution_scope(ExecutionScope(mode="live", event_sink=events.append))

        async def fallback() -> ToolAgentResult:
            raise AssertionError("fallback should not be used")

        try:
            result = await agent.run(
                system_prompt="Use the tool.",
                user_prompt="Find the resume fact.",
                fallback=fallback,
            )
        finally:
            reset_execution_scope(token)
        assert result.text == "The tool returned the needed fact."
        assert result.tool_runs[0]["name"] == "lookup"
        assert result.tool_runs[0]["result"] == ["fact for resume"]
        assert gateway.bound.calls == 2
        assert "tool_start" in {event["event"] for event in events}
        assert "tool_end" in {event["event"] for event in events}

    asyncio.run(scenario())
