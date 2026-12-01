from __future__ import annotations

import asyncio
from pathlib import Path

from agent_platform.config import Settings
from evals.runner import run_evaluations


def test_agent_ability_eval_suite_passes(tmp_path: Path) -> None:
    settings = Settings(
        checkpoint_path=tmp_path / "checkpoints.sqlite",
        workspace_root=tmp_path / "workspace",
        openai_model="unused",
        use_llm=False,
        default_max_steps=16,
    )

    report = asyncio.run(
        run_evaluations(
            settings=settings,
            artifact_root=tmp_path,
        )
    )

    summary = report["summary"]
    assert summary["cases_passed"] == summary["cases_total"] == 13
    assert summary["evaluations_passed"] == summary["evaluations_total"]
    assert summary["case_pass_rate"] == 1.0
    assert summary["by_dimension"]["trajectory_unordered_match"]["rate"] == 1.0
    assert summary["by_dimension"]["approval_boundary"]["rate"] == 1.0
    assert summary["by_dimension"]["side_effect_contract"]["rate"] == 1.0
