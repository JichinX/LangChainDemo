from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from agent_platform.config import Settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Generation:
    text: str
    source: str
    model: str | None = None
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "model": self.model,
            "error": self.error,
        }


class ModelGateway:
    """Single model boundary with deterministic offline fallbacks."""

    def __init__(self, settings: Settings) -> None:
        self._model_name = settings.openai_model
        self._timeout_seconds = settings.model_timeout_seconds
        self._strict = settings.strict_model
        self._chain = None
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
                model = create_chat_model(settings, api_key=api_key)
                self._chain = prompt | model | StrOutputParser()
            except Exception as exc:
                if self._strict:
                    raise
                logger.warning("Model initialization failed, using fallback: %s", exc)

    @property
    def enabled(self) -> bool:
        return self._chain is not None

    async def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        fallback: str,
    ) -> Generation:
        if self._chain is None:
            return Generation(text=fallback, source="offline_fallback")

        try:
            async with asyncio.timeout(self._timeout_seconds):
                text = await self._chain.ainvoke(
                    {
                        "system_prompt": system_prompt,
                        "user_prompt": user_prompt,
                    }
                )
            cleaned = str(text).strip()
            if not cleaned:
                raise ValueError("model returned an empty response")
            return Generation(
                text=cleaned,
                source="langchain_chat_model",
                model=self._model_name,
            )
        except Exception as exc:
            if self._strict:
                raise
            logger.warning("Model call failed, using fallback: %s", exc)
            return Generation(
                text=fallback,
                source="offline_fallback",
                model=self._model_name,
                error=str(exc),
            )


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
