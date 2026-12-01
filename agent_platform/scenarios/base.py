from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

from langgraph.graph import StateGraph

from agent_platform.config import Settings
from agent_platform.domain import AgentState
from agent_platform.model import ModelGateway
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
    is_cancelled: Callable[[str], bool]

    def node(self, name: str, progress: float) -> Callable[[Node], Node]:
        return tracked_node(
            name=name,
            progress=progress,
            is_cancelled=self.is_cancelled,
        )


class Scenario(ABC):
    metadata: ScenarioMetadata

    @abstractmethod
    def build(self, dependencies: ScenarioDependencies) -> StateGraph[AgentState]:
        """Build an uncompiled graph; the runtime owns checkpointing."""
