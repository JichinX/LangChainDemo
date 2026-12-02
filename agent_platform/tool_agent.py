from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool

from agent_platform.execution import emit_trace
from agent_platform.model import Generation, ModelGateway


@dataclass(frozen=True, slots=True)
class ToolAgentResult:
    text: str
    generation: Generation
    tool_runs: tuple[dict[str, Any], ...] = field(default_factory=tuple)


ToolFallback = Callable[[], Awaitable[ToolAgentResult]]


class ToolCallingAgent:
    """A bounded LangChain tool-calling loop that remains checkpoint-friendly."""

    def __init__(
        self,
        *,
        model: ModelGateway,
        tools: list[BaseTool],
        max_rounds: int = 3,
        timeout_seconds: float = 60,
    ) -> None:
        self._model = model
        self._tools = {tool.name: tool for tool in tools}
        self._tools_list = tools
        self._max_rounds = max_rounds
        self._timeout_seconds = timeout_seconds

    async def run(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        fallback: ToolFallback,
        require_tool_call: bool = True,
    ) -> ToolAgentResult:
        bound_model = self._model.bind_tools(self._tools_list)
        if bound_model is None:
            return await fallback()

        messages: list[Any] = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
        tool_runs: list[dict[str, Any]] = []
        try:
            for round_index in range(self._max_rounds):
                model_started = time.perf_counter()
                emit_trace(
                    "model_start",
                    source="langchain_tool_agent",
                    model=self._model.model_name,
                    round=round_index + 1,
                )
                async with asyncio.timeout(self._timeout_seconds):
                    response = await bound_model.ainvoke(messages)
                usage = getattr(response, "usage_metadata", None) or {}
                emit_trace(
                    "model_end",
                    source="langchain_tool_agent",
                    model=self._model.model_name,
                    round=round_index + 1,
                    duration_ms=round((time.perf_counter() - model_started) * 1000, 2),
                    input_chars=sum(len(str(message.content)) for message in messages),
                    output_chars=len(str(response.content)),
                    input_tokens=usage.get("input_tokens"),
                    output_tokens=usage.get("output_tokens"),
                    total_tokens=usage.get("total_tokens"),
                )
                messages.append(response)
                tool_calls = list(response.tool_calls or [])

                if not tool_calls:
                    if require_tool_call and not tool_runs:
                        messages.append(
                            HumanMessage(
                                content=(
                                    "You must call at least one available tool before answering. "
                                    "Continue by making the appropriate tool call."
                                )
                            )
                        )
                        continue
                    return ToolAgentResult(
                        text=str(response.content).strip(),
                        generation=Generation(
                            text=str(response.content).strip(),
                            source="langchain_tool_agent",
                            model=self._model.model_name,
                        ),
                        tool_runs=tuple(tool_runs),
                    )

                for tool_call in tool_calls:
                    name = str(tool_call.get("name", ""))
                    args = dict(tool_call.get("args") or {})
                    call_id = str(tool_call.get("id", f"tool-{round_index}-{len(tool_runs)}"))
                    tool = self._tools.get(name)
                    run: dict[str, Any] = {
                        "name": name,
                        "args": args,
                        "round": round_index + 1,
                    }
                    tool_started = time.perf_counter()
                    emit_trace("tool_start", name=name, args=args)
                    if tool is None:
                        error = f"unknown tool: {name}"
                        run["error"] = error
                        content = json.dumps({"error": error}, ensure_ascii=False)
                        emit_trace(
                            "tool_end",
                            name=name,
                            duration_ms=round(
                                (time.perf_counter() - tool_started) * 1000,
                                2,
                            ),
                            error=error,
                        )
                    else:
                        try:
                            result = await tool.ainvoke(args)
                            run["result"] = result
                            content = json.dumps(result, ensure_ascii=False, default=str)
                            emit_trace(
                                "tool_end",
                                name=name,
                                duration_ms=round(
                                    (time.perf_counter() - tool_started) * 1000,
                                    2,
                                ),
                            )
                        except Exception as exc:
                            error = f"{type(exc).__name__}: {exc}"
                            run["error"] = error
                            content = json.dumps({"error": error}, ensure_ascii=False)
                            emit_trace(
                                "tool_end",
                                name=name,
                                duration_ms=round(
                                    (time.perf_counter() - tool_started) * 1000,
                                    2,
                                ),
                                error=error,
                            )
                    tool_runs.append(run)
                    messages.append(ToolMessage(content=content, tool_call_id=call_id))
            if tool_runs and self._model.chat_model is not None:
                messages.append(
                    HumanMessage(
                        content=(
                            "Tool-call budget is exhausted. Stop calling tools and "
                            "answer using the evidence already returned."
                        )
                    )
                )
                async with asyncio.timeout(self._timeout_seconds):
                    final_response = await self._model.chat_model.ainvoke(messages)
                final_text = str(final_response.content).strip()
                if final_text:
                    return ToolAgentResult(
                        text=final_text,
                        generation=Generation(
                            text=final_text,
                            source="langchain_tool_agent",
                            model=self._model.model_name,
                        ),
                        tool_runs=tuple(tool_runs),
                    )
            if self._model.strict:
                raise RuntimeError(f"tool-calling agent exceeded {self._max_rounds} rounds")
            return await fallback()
        except Exception as exc:
            if self._model.strict:
                raise
            result = await fallback()
            return ToolAgentResult(
                text=result.text,
                generation=Generation(
                    text=result.text,
                    source="offline_fallback",
                    model=self._model.model_name,
                    error=str(exc),
                ),
                tool_runs=result.tool_runs,
            )
