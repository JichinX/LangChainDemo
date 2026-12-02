from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from agent_platform.domain import RunConflictError
from agent_platform.runtime.service import AgentPlatform

FAULT_DEFINITIONS: tuple[dict[str, str], ...] = (
    {
        "name": "model_timeout",
        "title": "模型超时",
        "description": "在模型调用处注入超时，验证严格失败和错误记录。",
    },
    {
        "name": "tool_error",
        "title": "工具故障",
        "description": "让检索工具抛出异常，验证错误不会伪装成成功结果。",
    },
    {
        "name": "budget_exhausted",
        "title": "预算耗尽",
        "description": "使用极低步骤预算终止研究流程。",
    },
    {
        "name": "duplicate_resume",
        "title": "重复恢复",
        "description": "并发提交两次审批恢复，验证只启动一次执行。",
    },
    {
        "name": "file_modified",
        "title": "文件外部修改",
        "description": "审批前修改目标文件，验证系统拒绝覆盖。",
    },
)


async def _wait_until(
    platform: AgentPlatform,
    run_id: str,
    statuses: set[str],
    *,
    timeout_seconds: float = 5,
) -> dict[str, Any]:
    deadline = asyncio.get_running_loop().time() + timeout_seconds
    while asyncio.get_running_loop().time() < deadline:
        detail = await platform.get_run(run_id)
        if detail["status"] in statuses:
            return detail
        await asyncio.sleep(0.02)
    return await platform.get_run(run_id)


async def run_fault(
    platform: AgentPlatform,
    fault_name: str,
) -> dict[str, Any]:
    known = {item["name"] for item in FAULT_DEFINITIONS}
    if fault_name not in known:
        raise ValueError(f"unknown fault: {fault_name}")

    if fault_name == "duplicate_resume":
        return await _duplicate_resume(platform)
    if fault_name == "file_modified":
        return await _file_modified(platform)

    run = await platform.start_run(
        scenario="research",
        task=f"fault lab: {fault_name}",
        inputs={
            "sources": [
                {
                    "title": "fault source",
                    "content": "checkpoint can resume execution",
                }
            ]
        },
        max_steps=2 if fault_name == "budget_exhausted" else 16,
        execution_mode="replay",
        fault_mode=fault_name,
    )
    detail = await _wait_until(
        platform,
        run["run_id"],
        {"failed", "awaiting_approval", "completed"},
    )
    expected = "failed" if fault_name == "budget_exhausted" else "awaiting_approval"
    return {
        "fault": fault_name,
        "run_id": run["run_id"],
        "passed": detail["status"] == expected,
        "expected_status": expected,
        "observed_status": detail["status"],
        "error": detail.get("error"),
        "recovered_by_retry": expected == "awaiting_approval" and detail["status"] == expected,
        "side_effects": [],
    }


async def _duplicate_resume(platform: AgentPlatform) -> dict[str, Any]:
    run = await platform.start_run(
        scenario="approval",
        task="fault lab: duplicate resume",
        inputs={"amount": 100},
        execution_mode="replay",
    )
    detail = await _wait_until(platform, run["run_id"], {"awaiting_approval"})
    if detail["status"] != "awaiting_approval":
        return {
            "fault": "duplicate_resume",
            "run_id": run["run_id"],
            "passed": False,
            "observed_status": detail["status"],
            "error": detail.get("error"),
        }

    decision = {"approved": True, "approved_roles": ["manager"]}
    outcomes = await asyncio.gather(
        platform.resume_run(run["run_id"], decision=decision),
        platform.resume_run(run["run_id"], decision=decision),
        return_exceptions=True,
    )
    conflicts = sum(isinstance(item, RunConflictError) for item in outcomes)
    await platform.wait_for_run(run["run_id"])
    final = await platform.get_run(run["run_id"])
    return {
        "fault": "duplicate_resume",
        "run_id": run["run_id"],
        "passed": conflicts == 1 and final["status"] == "completed",
        "expected_conflicts": 1,
        "observed_conflicts": conflicts,
        "observed_status": final["status"],
        "error": final.get("error"),
    }


async def _file_modified(platform: AgentPlatform) -> dict[str, Any]:
    relative_path = "fault-lab/keep.py"
    target = platform.settings.workspace_root / relative_path
    original = "print('external content')\n"

    def write_external_change() -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(original, encoding="utf-8")

    await asyncio.to_thread(write_external_change)

    run = await platform.start_run(
        scenario="code_repair",
        task="fault lab: reject external modification",
        inputs={"file_path": relative_path, "apply_changes": True},
        execution_mode="replay",
    )
    detail = await _wait_until(platform, run["run_id"], {"failed", "awaiting_approval"})
    unchanged = await asyncio.to_thread(
        lambda: Path(target).read_text(encoding="utf-8") == original
    )
    return {
        "fault": "file_modified",
        "run_id": run["run_id"],
        "passed": detail["status"] == "failed" and unchanged,
        "observed_status": detail["status"],
        "error": detail.get("error"),
        "file_unchanged": unchanged,
    }
