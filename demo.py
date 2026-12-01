from __future__ import annotations

import argparse
import asyncio
import json
from typing import Any

from agent_platform.config import Settings
from agent_platform.runtime.service import AgentPlatform

DEMO_INPUTS: dict[str, dict[str, Any]] = {
    "research": {
        "questions": ["断点续跑依赖什么机制？", "审批门如何保证副作用可控？"],
        "sources": [
            {
                "title": "LangGraph persistence",
                "content": (
                    "Checkpointer 按 thread id 持久化图状态。断点续跑时使用同一 thread id，"
                    "中断的审批节点通过 Command(resume=value) 恢复。"
                ),
                "url": "https://langchain-ai.github.io/langgraph/",
            },
            {
                "title": "Human-in-the-loop",
                "content": (
                    "interrupt 在受保护副作用前暂停图。人工审批门可以批准或拒绝，"
                    "也可以通过 edits 修改状态后再执行。"
                ),
                "url": "https://langchain-ai.github.io/langgraph/",
            },
        ],
    },
    "code_repair": {
        "file_path": "buggy.py",
        "issue": "修复使用 == None 比较空值的问题",
        "apply_changes": False,
    },
    "approval": {
        "requester": "demo-user",
        "amount": 8800,
        "category": "purchase",
        "risk": "medium",
    },
    "multi_agent": {},
}


async def run_demo(names: list[str]) -> None:
    platform = AgentPlatform(Settings.from_env())
    await platform.start()
    try:
        for name in names:
            run = await platform.start_run(
                scenario=name,
                task=f"请完成 {name} 场景的演示任务",
                inputs=DEMO_INPUTS[name],
            )
            run_id = run["run_id"]
            await platform.wait_for_run(run_id)
            waiting = await platform.get_run(run_id)
            print(
                json.dumps(
                    {
                        "scenario": name,
                        "run_id": run_id,
                        "status": waiting["status"],
                        "pending_approval": waiting["pending_approval"],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            while waiting["status"] == "awaiting_approval":
                payload = (waiting.get("pending_approval") or {}).get("payload", {})
                remaining_roles = payload.get("remaining_roles", [])
                role = remaining_roles[0] if remaining_roles else None
                await platform.resume_run(
                    run_id,
                    decision={
                        "approved": True,
                        "actor": role or "demo-reviewer",
                        "approved_roles": [role] if role else [],
                        "comment": "演示自动审批",
                    },
                )
                await platform.wait_for_run(run_id)
                waiting = await platform.get_run(run_id)
            completed = await platform.get_run(run_id)
            print(
                json.dumps(
                    {
                        "scenario": name,
                        "status": completed["status"],
                        "result": completed["result"],
                        "steps": completed["state"].get("step"),
                        "artifacts": len(completed["state"].get("artifacts", [])),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
    finally:
        await platform.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run deterministic agent scenario demos")
    parser.add_argument(
        "scenarios",
        nargs="*",
        choices=list(DEMO_INPUTS),
        default=None,
    )
    args = parser.parse_args()
    names = args.scenarios or list(DEMO_INPUTS)
    asyncio.run(run_demo(names))


if __name__ == "__main__":
    main()
