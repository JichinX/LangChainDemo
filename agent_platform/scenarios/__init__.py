from agent_platform.scenarios.approval import ApprovalWorkflowScenario
from agent_platform.scenarios.base import Scenario, ScenarioMetadata
from agent_platform.scenarios.code_repair import CodeRepairScenario
from agent_platform.scenarios.multi_agent import MultiAgentScenario
from agent_platform.scenarios.research import ResearchScenario


def builtin_scenarios() -> tuple[Scenario, ...]:
    return (
        ResearchScenario(),
        CodeRepairScenario(),
        ApprovalWorkflowScenario(),
        MultiAgentScenario(),
    )


__all__ = [
    "ApprovalWorkflowScenario",
    "CodeRepairScenario",
    "MultiAgentScenario",
    "ResearchScenario",
    "Scenario",
    "ScenarioMetadata",
    "builtin_scenarios",
]
