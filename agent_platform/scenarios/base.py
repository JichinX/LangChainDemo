from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

from langgraph.graph import StateGraph
from langgraph.types import RetryPolicy

from agent_platform.config import Settings
from agent_platform.domain import AgentState
from agent_platform.memory import LongTermMemory
from agent_platform.model import ModelGateway
from agent_platform.prompts import PromptRegistry
from agent_platform.runtime.nodes import Node, tracked_node


@dataclass(frozen=True, slots=True)
class ScenarioMetadata:
    name: str
    title: str
    description: str
    supports_human_edits: bool = True


@dataclass(frozen=True, slots=True)
class ScenarioDependencies:
    settings: Settings
    model: ModelGateway
    memory: LongTermMemory
    is_cancelled: Callable[[str], bool]

    def node(self, name: str, progress: float) -> Callable[[Node], Node]:
        return tracked_node(
            name=name,
            progress=progress,
            is_cancelled=self.is_cancelled,
        )

    @staticmethod
    def model_retry_policy() -> RetryPolicy:
        return RetryPolicy(
            initial_interval=0.05,
            backoff_factor=1.5,
            max_interval=1.0,
            max_attempts=3,
            jitter=False,
            retry_on=(TimeoutError, ConnectionError),
        )

    @staticmethod
    def tool_retry_policy() -> RetryPolicy:
        return RetryPolicy(
            initial_interval=0.05,
            backoff_factor=1.5,
            max_interval=0.5,
            max_attempts=2,
            jitter=False,
            retry_on=(TimeoutError, ConnectionError, RuntimeError),
        )

    def prompts(self) -> PromptRegistry:
        return PromptRegistry(self.settings.prompt_variant)


class Scenario(ABC):
    metadata: ScenarioMetadata

    @abstractmethod
    def build(self, dependencies: ScenarioDependencies) -> StateGraph[AgentState]:
        """Build an uncompiled graph; the runtime owns checkpointing."""
