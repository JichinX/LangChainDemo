from __future__ import annotations

import asyncio
from pathlib import Path

from agent_platform.code_tests import run_python_tests


def test_python_test_sandbox_hides_parent_secrets(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "must-not-leak")

    async def scenario() -> None:
        result = await run_python_tests.ainvoke(
            {
                "workspace_root": str(tmp_path),
                "run_id": "secret-sandbox",
                "code": "VALUE = 42\n",
                "tests": (
                    "import os\n"
                    "from solution import VALUE\n\n"
                    "def test_value_and_environment():\n"
                    "    assert VALUE == 42\n"
                    "    assert 'DEEPSEEK_API_KEY' not in os.environ\n"
                ),
            }
        )
        assert result["passed"] is True

    asyncio.run(scenario())
