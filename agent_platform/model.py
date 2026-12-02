from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any, TypeVar

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI

from agent_platform.config import Settings
from agent_platform.execution import emit_trace, inject_fault_once, should_use_live_model

logger = logging.getLogger(__name__)
StructuredT = TypeVar("StructuredT")


@dataclass(frozen=True, slots=True)
class Generation:
    text: str
    source: str
    model: str | None = None
    error: str | None = None
    prompt_key: str | None = None
    prompt_version: str | None = None
    prompt_digest: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "model": self.model,
            "error": self.error,
            "prompt_key": self.prompt_key,
            "prompt_version": self.prompt_version,
            "prompt_digest": self.prompt_digest,
        }


class ModelGateway:
    """Single model boundary with deterministic offline fallbacks."""

    def __init__(self, settings: Settings) -> None:
        self._model_name = settings.openai_model
        self._timeout_seconds = settings.model_timeout_seconds
        self._strict = settings.strict_model
        self._chain = None
        self._fallback_chain = None
        self._light_chain = None
        self._model: ChatOpenAI | None = None
        self._fallback_model: ChatOpenAI | None = None
        self._light_model: ChatOpenAI | None = None
        self._fallback_model_name = settings.fallback_model
        self._light_model_name = settings.light_model
        if settings.use_llm:
            api_key = settings.load_model_api_key()
            if not api_key:
                if self._strict:
                    raise RuntimeError("model is enabled but no API key was found")
                logger.warning("Model is enabled but no API key was found; using fallback")
                return
            try:
                prompt = ChatPromptTemplate.from_messages(
                    [
                        ("system", "{system_prompt}"),
                        ("human", "{user_prompt}"),
                    ]
                )
                self._model = create_chat_model(settings, api_key=api_key)
                self._chain = prompt | self._model | StrOutputParser()
                if settings.fallback_model and settings.fallback_model != settings.openai_model:
                    self._fallback_model = create_chat_model(
                        settings,
                        api_key=api_key,
                        model_name=settings.fallback_model,
                    )
                    self._fallback_chain = prompt | self._fallback_model | StrOutputParser()
                if settings.light_model and settings.light_model != settings.openai_model:
                    self._light_model = create_chat_model(
                        settings,
                        api_key=api_key,
                        model_name=settings.light_model,
                    )
                    self._light_chain = prompt | self._light_model | StrOutputParser()
            except Exception as exc:
                if self._strict:
                    raise
                logger.warning("Model initialization failed, using fallback: %s", exc)

    @property
    def enabled(self) -> bool:
        return self._chain is not None

    @property
    def chat_model(self) -> Runnable[Any, Any] | None:
        if self._model is None:
            return None
        if self._fallback_model is not None:
            return self._model.with_fallbacks([self._fallback_model])
        return self._model

    @property
    def strict(self) -> bool:
        return self._strict

    @property
    def model_name(self) -> str:
        return self._model_name

    def bind_tools(
        self,
        tools: list[BaseTool],
        *,
        model_role: str = "primary",
    ) -> Runnable[Any, Any] | None:
        primary = self._model_for_role(model_role)
        if primary is None or not should_use_live_model():
            return None
        bound = primary.bind_tools(tools)
        if self._fallback_model is not None and primary is not self._fallback_model:
            return bound.with_fallbacks([self._fallback_model.bind_tools(tools)])
        return bound

    def _model_for_role(self, model_role: str) -> ChatOpenAI | None:
        if model_role == "light" and self._light_model is not None:
            return self._light_model
        return self._model

    def offline_generation(self) -> Generation:
        return Generation(text="", source="offline_fallback", model=self._model_name)

    async def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        fallback: str,
        model_role: str = "primary",
        prompt_metadata: dict[str, str] | None = None,
    ) -> Generation:
        prompt_trace = prompt_metadata or {}
        if prompt_trace:
            emit_trace("prompt_selected", **prompt_trace)
        inject_fault_once("model_timeout")
        chain = self._chain_for_role(model_role)
        active_model_name = self._model_name_for_role(model_role)
        if chain is None or not should_use_live_model():
            emit_trace(
                "model_start",
                source="offline_fallback",
                model=self._model_name,
                **prompt_trace,
            )
            emit_trace(
                "model_end",
                source="offline_fallback",
                model=self._model_name,
                duration_ms=0,
                input_chars=len(system_prompt) + len(user_prompt),
                output_chars=len(fallback),
                **prompt_trace,
            )
            return Generation(
                text=fallback,
                source="offline_fallback",
                prompt_key=(prompt_metadata or {}).get("key"),
                prompt_version=(prompt_metadata or {}).get("version"),
                prompt_digest=(prompt_metadata or {}).get("digest"),
            )

        started = time.perf_counter()
        emit_trace(
            "model_start",
            source="langchain_chat_model",
            model=active_model_name,
            **prompt_trace,
        )
        try:
            chunks: list[str] = []
            async with asyncio.timeout(self._timeout_seconds):
                async for chunk in chain.astream(
                    {
                        "system_prompt": system_prompt,
                        "user_prompt": user_prompt,
                    }
                ):
                    text_chunk = str(chunk)
                    chunks.append(text_chunk)
                    if text_chunk:
                        emit_trace("token", text=text_chunk, **prompt_trace)
            cleaned = "".join(chunks).strip()
            if not cleaned:
                raise ValueError("model returned an empty response")
            emit_trace(
                "model_end",
                source="langchain_chat_model",
                model=active_model_name,
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
                input_chars=len(system_prompt) + len(user_prompt),
                output_chars=len(cleaned),
                **prompt_trace,
            )
            return Generation(
                text=cleaned,
                source="langchain_chat_model",
                model=active_model_name,
                prompt_key=(prompt_metadata or {}).get("key"),
                prompt_version=(prompt_metadata or {}).get("version"),
                prompt_digest=(prompt_metadata or {}).get("digest"),
            )
        except Exception as exc:
            emit_trace(
                "model_end",
                source="langchain_chat_model",
                model=active_model_name,
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
                input_chars=len(system_prompt) + len(user_prompt),
                output_chars=0,
                error=str(exc),
                **prompt_trace,
            )
            if self._fallback_chain is not None and chain is not self._fallback_chain:
                fallback_started = time.perf_counter()
                emit_trace(
                    "model_start",
                    source="langchain_chat_model_fallback",
                    model=self._fallback_model_name,
                    **prompt_trace,
                )
                try:
                    chunks = []
                    async with asyncio.timeout(self._timeout_seconds):
                        async for chunk in self._fallback_chain.astream(
                            {
                                "system_prompt": system_prompt,
                                "user_prompt": user_prompt,
                            }
                        ):
                            text_chunk = str(chunk)
                            chunks.append(text_chunk)
                            if text_chunk:
                                emit_trace("token", text=text_chunk, **prompt_trace)
                    cleaned = "".join(chunks).strip()
                    if not cleaned:
                        raise ValueError("fallback model returned an empty response")
                    emit_trace(
                        "model_end",
                        source="langchain_chat_model_fallback",
                        model=self._fallback_model_name,
                        duration_ms=round(
                            (time.perf_counter() - fallback_started) * 1000,
                            2,
                        ),
                        input_chars=len(system_prompt) + len(user_prompt),
                        output_chars=len(cleaned),
                        **prompt_trace,
                    )
                    return Generation(
                        text=cleaned,
                        source="langchain_chat_model_fallback",
                        model=self._fallback_model_name,
                        prompt_key=(prompt_metadata or {}).get("key"),
                        prompt_version=(prompt_metadata or {}).get("version"),
                        prompt_digest=(prompt_metadata or {}).get("digest"),
                    )
                except Exception as fallback_exc:
                    exc = fallback_exc
            if self._strict:
                raise exc
            logger.warning("Model call failed, using offline fallback: %s", exc)
            return Generation(
                text=fallback,
                source="offline_fallback",
                model=self._model_name,
                error=str(exc),
                prompt_key=(prompt_metadata or {}).get("key"),
                prompt_version=(prompt_metadata or {}).get("version"),
                prompt_digest=(prompt_metadata or {}).get("digest"),
            )

    def _chain_for_role(self, model_role: str) -> Runnable[Any, Any] | None:
        if model_role == "light" and self._light_chain is not None:
            return self._light_chain
        return self._chain

    def _model_name_for_role(self, model_role: str) -> str:
        if model_role == "light" and self._light_model_name:
            return self._light_model_name
        return self._model_name

    async def generate_structured(
        self,
        *,
        schema: type[StructuredT],
        system_prompt: str,
        user_prompt: str,
        fallback: StructuredT,
        model_role: str = "primary",
        prompt_metadata: dict[str, str] | None = None,
    ) -> tuple[StructuredT, Generation]:
        prompt_trace = prompt_metadata or {}
        if prompt_trace:
            emit_trace("prompt_selected", **prompt_trace)
        inject_fault_once("model_timeout")
        active_model = self._chat_model_for_role(model_role)
        active_model_name = self._model_name_for_role(model_role)
        if active_model is None or not should_use_live_model():
            emit_trace(
                "model_start",
                source="offline_fallback",
                model=self._model_name,
                **prompt_trace,
            )
            emit_trace(
                "model_end",
                source="offline_fallback",
                model=self._model_name,
                duration_ms=0,
                input_chars=len(system_prompt) + len(user_prompt),
                output_chars=0,
                **prompt_trace,
            )
            return fallback, Generation(
                text="",
                source="offline_fallback",
                prompt_key=(prompt_metadata or {}).get("key"),
                prompt_version=(prompt_metadata or {}).get("version"),
                prompt_digest=(prompt_metadata or {}).get("digest"),
            )

        started = time.perf_counter()
        emit_trace(
            "model_start",
            source="langchain_structured_model",
            model=active_model_name,
            **prompt_trace,
        )
        try:
            structured_model = active_model.with_structured_output(schema)
            async with asyncio.timeout(self._timeout_seconds):
                result = await structured_model.ainvoke(
                    [
                        ("system", system_prompt),
                        ("human", user_prompt),
                    ]
                )
            emit_trace(
                "model_end",
                source="langchain_structured_model",
                model=active_model_name,
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
                input_chars=len(system_prompt) + len(user_prompt),
                output_chars=len(result.model_dump_json())
                if hasattr(result, "model_dump_json")
                else len(str(result)),
                **prompt_trace,
            )
            return result, Generation(
                text=result.model_dump_json()
                if hasattr(result, "model_dump_json")
                else str(result),
                source="langchain_structured_model",
                model=active_model_name,
                prompt_key=(prompt_metadata or {}).get("key"),
                prompt_version=(prompt_metadata or {}).get("version"),
                prompt_digest=(prompt_metadata or {}).get("digest"),
            )
        except Exception as exc:
            emit_trace(
                "model_end",
                source="langchain_structured_model",
                model=active_model_name,
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
                input_chars=len(system_prompt) + len(user_prompt),
                output_chars=0,
                error=str(exc),
                **prompt_trace,
            )
            if self._fallback_model is not None and active_model is not self._fallback_model:
                fallback_started = time.perf_counter()
                emit_trace(
                    "model_start",
                    source="langchain_structured_model_fallback",
                    model=self._fallback_model_name,
                    **prompt_trace,
                )
                try:
                    fallback_model = self._fallback_model.with_structured_output(schema)
                    async with asyncio.timeout(self._timeout_seconds):
                        result = await fallback_model.ainvoke(
                            [
                                ("system", system_prompt),
                                ("human", user_prompt),
                            ]
                        )
                    result_text = (
                        result.model_dump_json()
                        if hasattr(result, "model_dump_json")
                        else str(result)
                    )
                    emit_trace(
                        "model_end",
                        source="langchain_structured_model_fallback",
                        model=self._fallback_model_name,
                        duration_ms=round(
                            (time.perf_counter() - fallback_started) * 1000,
                            2,
                        ),
                        input_chars=len(system_prompt) + len(user_prompt),
                        output_chars=len(result_text),
                        **prompt_trace,
                    )
                    return result, Generation(
                        text=result_text,
                        source="langchain_structured_model_fallback",
                        model=self._fallback_model_name,
                        prompt_key=(prompt_metadata or {}).get("key"),
                        prompt_version=(prompt_metadata or {}).get("version"),
                        prompt_digest=(prompt_metadata or {}).get("digest"),
                    )
                except Exception as fallback_exc:
                    exc = fallback_exc
            if self._strict:
                raise exc
            logger.warning("Structured model failed, using offline fallback: %s", exc)
            return fallback, Generation(
                text="",
                source="offline_fallback",
                model=self._model_name,
                error=str(exc),
                prompt_key=(prompt_metadata or {}).get("key"),
                prompt_version=(prompt_metadata or {}).get("version"),
                prompt_digest=(prompt_metadata or {}).get("digest"),
            )

    def _chat_model_for_role(self, model_role: str) -> ChatOpenAI | None:
        if model_role == "light" and self._light_model is not None:
            return self._light_model
        return self._model


def create_chat_model(
    settings: Settings,
    *,
    api_key: str | None = None,
    model_name: str | None = None,
) -> ChatOpenAI:
    resolved_key = api_key or settings.load_model_api_key()
    if not resolved_key:
        raise RuntimeError("no API key is available for the configured chat model")
    return ChatOpenAI(
        model=model_name or settings.openai_model,
        api_key=resolved_key,
        base_url=settings.model_base_url,
        temperature=0,
        timeout=settings.model_timeout_seconds,
        max_retries=1,
    )
