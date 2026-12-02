from __future__ import annotations

import asyncio
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from langchain_core.tools import tool

from agent_platform.tools import write_text_atomic


@dataclass(frozen=True, slots=True)
class TestRunResult:
    passed: bool
    exit_code: int
    output: str
    duration_ms: float
    sandbox: str

    def as_dict(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "exit_code": self.exit_code,
            "output": self.output,
            "duration_ms": round(self.duration_ms, 2),
            "sandbox": self.sandbox,
        }


def _prepare_sandbox(
    workspace_root: str,
    run_id: str,
    code: str,
    tests: str,
) -> Path:
    root = Path(workspace_root).resolve()
    sandbox = (root / ".test-runs" / run_id).resolve()
    if root not in sandbox.parents:
        raise ValueError("test sandbox escaped the configured workspace")
    sandbox.mkdir(parents=True, exist_ok=True)
    write_text_atomic(sandbox / "solution.py", code)
    write_text_atomic(sandbox / "test_solution.py", tests)
    return sandbox


@tool
async def run_python_tests(
    *,
    workspace_root: str,
    run_id: str,
    code: str,
    tests: str,
    timeout_seconds: int = 20,
) -> dict[str, object]:
    """Run pytest against candidate code in an isolated workspace."""

    sandbox = await asyncio.to_thread(
        _prepare_sandbox,
        workspace_root,
        run_id,
        code,
        tests,
    )

    environment = {
        key: os.environ[key]
        for key in ("PATH", "SYSTEMROOT", "LANG", "LC_ALL")
        if key in os.environ
    }
    environment.update(
        {
            "HOME": str(sandbox),
            "TMPDIR": str(sandbox),
            "PYTHONPATH": str(sandbox),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    started = time.perf_counter()
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        "test_solution.py",
        cwd=sandbox,
        env=environment,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    try:
        stdout, _ = await asyncio.wait_for(
            process.communicate(),
            timeout=max(1, timeout_seconds),
        )
    except TimeoutError:
        process.kill()
        await process.wait()
        result = TestRunResult(
            passed=False,
            exit_code=124,
            output=f"pytest timed out after {timeout_seconds}s",
            duration_ms=(time.perf_counter() - started) * 1000,
            sandbox=str(sandbox),
        )
        return result.as_dict()

    output = stdout.decode("utf-8", errors="replace")[-8_000:]
    result = TestRunResult(
        passed=process.returncode == 0,
        exit_code=int(process.returncode or 0),
        output=output,
        duration_ms=(time.perf_counter() - started) * 1000,
        sandbox=str(sandbox),
    )
    return result.as_dict()
