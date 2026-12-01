from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent_platform.api import create_app
from agent_platform.config import Settings
from agent_platform.domain import RunConflictError
from agent_platform.model import Generation, ModelGateway
from agent_platform.runtime.service import AgentPlatform


def settings_for(tmp_path: Path) -> Settings:
    return Settings(
        checkpoint_path=tmp_path / "checkpoints.sqlite",
        workspace_root=tmp_path / "workspace",
        openai_model="unused",
        use_llm=False,
        default_max_steps=16,
    )


async def approve_roles(
    platform: AgentPlatform,
    run_id: str,
    roles: tuple[str, ...] = (),
) -> dict:
    for role in roles or (None,):
        await platform.resume_run(
            run_id,
            decision={
                "approved": True,
                "actor": role or "test-reviewer",
                "approved_roles": [role] if role else [],
                "comment": "ok",
            },
        )
        await platform.wait_for_run(run_id)
    return await platform.get_run(run_id)


def test_all_scenarios_pause_then_complete(tmp_path: Path) -> None:
    async def scenario() -> None:
        platform = AgentPlatform(settings_for(tmp_path))
        await platform.start()
        try:
            for name in ("research", "code_repair", "approval", "multi_agent"):
                inputs = {
                    "research": {
                        "sources": [
                            {
                                "title": "checkpoint",
                                "content": "断点续跑依赖持久化 checkpoint。",
                            }
                        ]
                    },
                    "code_repair": {"apply_changes": False},
                    "approval": {"amount": 10_000, "risk": "high"},
                    "multi_agent": {},
                }[name]
                run = await platform.start_run(
                    scenario=name,
                    task=f"verify {name}",
                    inputs=inputs,
                )
                run_id = run["run_id"]
                await platform.wait_for_run(run_id)
                waiting = await platform.get_run(run_id)
                assert waiting["status"] == "awaiting_approval"
                assert waiting["pending_approval"] is not None

                roles = ("manager", "finance", "risk_owner") if name == "approval" else ()
                completed = await approve_roles(platform, run_id, roles)
                assert completed["status"] == "completed"
                assert completed["result"]
                assert completed["state"]["approvals"][-1]["approved"] is True
        finally:
            await platform.stop()

    asyncio.run(scenario())


def test_rejection_has_no_side_effect(tmp_path: Path) -> None:
    async def scenario() -> None:
        platform = AgentPlatform(settings_for(tmp_path))
        await platform.start()
        try:
            run = await platform.start_run(
                scenario="code_repair",
                task="repair without writing",
                inputs={
                    "file_path": "should-not-exist.py",
                    "apply_changes": True,
                },
            )
            await platform.wait_for_run(run["run_id"])
            await platform.resume_run(
                run["run_id"],
                decision={"approved": False, "comment": "needs tests"},
            )
            await platform.wait_for_run(run["run_id"])
            rejected = await platform.get_run(run["run_id"])
            assert rejected["status"] == "rejected"
            assert not (tmp_path / "workspace" / "should-not-exist.py").exists()
        finally:
            await platform.stop()

    asyncio.run(scenario())


def test_restart_recovers_waiting_run(tmp_path: Path) -> None:
    settings = settings_for(tmp_path)

    async def first_process() -> str:
        platform = AgentPlatform(settings)
        await platform.start()
        try:
            run = await platform.start_run(
                scenario="approval",
                task="restart test",
                inputs={"amount": 100},
            )
            await platform.wait_for_run(run["run_id"])
            return run["run_id"]
        finally:
            await platform.stop()

    async def second_process(run_id: str) -> None:
        platform = AgentPlatform(settings)
        await platform.start()
        try:
            recovered = await platform.get_run(run_id)
            assert recovered["status"] == "awaiting_approval"
            await platform.resume_run(
                run_id,
                decision={
                    "approved": True,
                    "approved_roles": ["manager"],
                    "comment": "resumed after restart",
                },
            )
            await platform.wait_for_run(run_id)
            result = await platform.get_run(run_id)
            assert result["status"] == "completed"
        finally:
            await platform.stop()

    run_id = asyncio.run(first_process())
    asyncio.run(second_process(run_id))


def test_restart_recovers_executing_run(tmp_path: Path) -> None:
    settings = settings_for(tmp_path)

    class BlockingModel(ModelGateway):
        def __init__(self) -> None:
            self.started = asyncio.Event()

        async def generate(
            self,
            *,
            system_prompt: str,
            user_prompt: str,
            fallback: str,
        ) -> Generation:
            self.started.set()
            await asyncio.sleep(60)
            return Generation(text=fallback, source="test")

    async def first_process() -> str:
        blocking_model = BlockingModel()
        platform = AgentPlatform(settings, model=blocking_model)
        await platform.start()
        try:
            run = await platform.start_run(
                scenario="research",
                task="interrupt while executing",
                inputs={
                    "sources": [
                        {
                            "title": "checkpoint",
                            "content": "checkpoint can resume interrupted work",
                        }
                    ]
                },
            )
            await asyncio.wait_for(blocking_model.started.wait(), timeout=1)
            return run["run_id"]
        finally:
            await platform.stop()

    async def second_process(run_id: str) -> None:
        platform = AgentPlatform(settings)
        await platform.start()
        try:
            recovered = await platform.get_run(run_id)
            assert recovered["status"] == "interrupted"
            await platform.resume_run(run_id)
            await platform.wait_for_run(run_id)
            waiting = await platform.get_run(run_id)
            assert waiting["status"] == "awaiting_approval"
            await platform.resume_run(run_id, decision={"approved": True})
            await platform.wait_for_run(run_id)
            assert (await platform.get_run(run_id))["status"] == "completed"
        finally:
            await platform.stop()

    run_id = asyncio.run(first_process())
    asyncio.run(second_process(run_id))


def test_cancel_waiting_run(tmp_path: Path) -> None:
    async def scenario() -> None:
        platform = AgentPlatform(settings_for(tmp_path))
        await platform.start()
        try:
            run = await platform.start_run(
                scenario="research",
                task="cancel me",
            )
            await platform.wait_for_run(run["run_id"])
            cancelled = await platform.cancel_run(run["run_id"])
            assert cancelled["status"] == "cancelled"
            with pytest.raises(RunConflictError, match="already cancelled"):
                await platform.resume_run(
                    run["run_id"],
                    decision={"approved": True},
                )
        finally:
            await platform.stop()

    asyncio.run(scenario())


def test_human_edit_changes_approved_result(tmp_path: Path) -> None:
    async def scenario() -> None:
        platform = AgentPlatform(settings_for(tmp_path))
        await platform.start()
        try:
            run = await platform.start_run(
                scenario="research",
                task="edit draft",
                inputs={
                    "sources": [
                        {
                            "title": "source",
                            "content": "checkpoint state can be resumed",
                        }
                    ]
                },
            )
            run_id = run["run_id"]
            await platform.wait_for_run(run_id)
            await platform.resume_run(
                run_id,
                decision={
                    "approved": True,
                    "comment": "use edited text",
                    "edits": {"draft": "reviewed draft"},
                },
            )
            await platform.wait_for_run(run_id)
            completed = await platform.get_run(run_id)
            assert completed["status"] == "completed"
            assert completed["result"] == "reviewed draft"
            assert completed["state"]["artifacts"][0]["content"] == "reviewed draft"
        finally:
            await platform.stop()

    asyncio.run(scenario())


def test_invalid_approval_decision_fails_closed(tmp_path: Path) -> None:
    async def scenario() -> None:
        platform = AgentPlatform(settings_for(tmp_path))
        await platform.start()
        try:
            run = await platform.start_run(
                scenario="approval",
                task="strict decision",
                inputs={"amount": 100},
            )
            run_id = run["run_id"]
            await platform.wait_for_run(run_id)
            with pytest.raises(ValueError, match="must be a boolean"):
                await platform.resume_run(
                    run_id,
                    decision={"approved": "false"},
                )
            waiting = await platform.get_run(run_id)
            assert waiting["status"] == "awaiting_approval"
            assert waiting["state"]["approvals"] == []
        finally:
            await platform.stop()

    asyncio.run(scenario())


def test_concurrent_resume_only_starts_once(tmp_path: Path) -> None:
    async def scenario() -> None:
        platform = AgentPlatform(settings_for(tmp_path))
        await platform.start()
        try:
            run = await platform.start_run(
                scenario="approval",
                task="concurrent resume",
                inputs={"amount": 100},
            )
            run_id = run["run_id"]
            await platform.wait_for_run(run_id)
            results = await asyncio.gather(
                platform.resume_run(
                    run_id,
                    decision={"approved": True, "approved_roles": ["manager"]},
                ),
                platform.resume_run(
                    run_id,
                    decision={"approved": True, "approved_roles": ["manager"]},
                ),
                return_exceptions=True,
            )
            conflicts = [item for item in results if isinstance(item, RunConflictError)]
            successes = [item for item in results if isinstance(item, dict)]
            assert len(conflicts) == 1
            assert len(successes) == 1
            await platform.wait_for_run(run_id)
            assert (await platform.get_run(run_id))["status"] == "completed"
        finally:
            await platform.stop()

    asyncio.run(scenario())


def test_high_value_requires_each_approval_role(tmp_path: Path) -> None:
    async def scenario() -> None:
        platform = AgentPlatform(settings_for(tmp_path))
        await platform.start()
        try:
            run = await platform.start_run(
                scenario="approval",
                task="multi approver",
                inputs={"amount": 12_000, "risk": "high"},
            )
            run_id = run["run_id"]
            await platform.wait_for_run(run_id)

            await platform.resume_run(
                run_id,
                decision={"approved": True, "approved_roles": ["manager"]},
            )
            await platform.wait_for_run(run_id)
            manager_approved = await platform.get_run(run_id)
            assert manager_approved["status"] == "awaiting_approval"
            assert manager_approved["state"]["blackboard"]["authorization"] == {
                "required_roles": ["finance", "manager", "risk_owner"],
                "approved_roles": ["manager"],
                "remaining_roles": ["finance", "risk_owner"],
                "complete": False,
            }

            await platform.resume_run(
                run_id,
                decision={"approved": True, "approved_roles": ["finance"]},
            )
            await platform.wait_for_run(run_id)
            assert (await platform.get_run(run_id))["status"] == "awaiting_approval"

            await platform.resume_run(
                run_id,
                decision={"approved": True, "approved_roles": ["risk_owner"]},
            )
            await platform.wait_for_run(run_id)
            completed = await platform.get_run(run_id)
            assert completed["status"] == "completed"
            assert len(completed["state"]["approvals"]) == 3
            assert completed["state"]["verification"][0]["passed"] is True
        finally:
            await platform.stop()

    asyncio.run(scenario())


def test_code_repair_writes_and_verifies_patch(tmp_path: Path) -> None:
    async def scenario() -> None:
        platform = AgentPlatform(settings_for(tmp_path))
        await platform.start()
        try:
            run = await platform.start_run(
                scenario="code_repair",
                task="write validated patch",
                inputs={"file_path": "nested/buggy.py", "apply_changes": True},
            )
            run_id = run["run_id"]
            await platform.wait_for_run(run_id)
            await platform.resume_run(run_id, decision={"approved": True})
            await platform.wait_for_run(run_id)
            completed = await platform.get_run(run_id)
            target = tmp_path / "workspace" / "nested" / "buggy.py"
            assert completed["status"] == "completed"
            assert "if user is None:" in target.read_text(encoding="utf-8")
            assert completed["state"]["verification"][0]["passed"] is True
        finally:
            await platform.stop()

    asyncio.run(scenario())


def test_code_repair_refuses_to_overwrite_changed_target(tmp_path: Path) -> None:
    async def scenario() -> None:
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        target = workspace / "changed.py"
        target.write_text("print('keep me')\n", encoding="utf-8")
        platform = AgentPlatform(settings_for(tmp_path))
        await platform.start()
        try:
            run = await platform.start_run(
                scenario="code_repair",
                task="avoid overwrite",
                inputs={"file_path": "changed.py", "apply_changes": True},
            )
            await platform.wait_for_run(run["run_id"])
            failed = await platform.get_run(run["run_id"])
            assert failed["status"] == "failed"
            assert "refusing to overwrite" in failed["error"]
            assert target.read_text(encoding="utf-8") == "print('keep me')\n"
        finally:
            await platform.stop()

    asyncio.run(scenario())


def test_code_repair_resume_is_idempotent_after_write(tmp_path: Path) -> None:
    async def scenario() -> None:
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        target = workspace / "already.py"
        target.write_text(
            """def find_user(users, target):
    for user in users:
        if user is None:
            return target
        if user.id == target:
            return user
    return None
""",
            encoding="utf-8",
        )
        platform = AgentPlatform(settings_for(tmp_path))
        await platform.start()
        try:
            run = await platform.start_run(
                scenario="code_repair",
                task="idempotent retry",
                inputs={"file_path": "already.py", "apply_changes": True},
            )
            run_id = run["run_id"]
            await platform.wait_for_run(run_id)
            waiting = await platform.get_run(run_id)
            assert waiting["state"]["blackboard"]["target_state"] == "already_applied"
            await platform.resume_run(run_id, decision={"approved": True})
            await platform.wait_for_run(run_id)
            completed = await platform.get_run(run_id)
            assert completed["status"] == "completed"
            assert completed["state"]["blackboard"]["already_applied"] is True
        finally:
            await platform.stop()

    asyncio.run(scenario())


def test_reviewer_edit_cannot_write_invalid_code(tmp_path: Path) -> None:
    async def scenario() -> None:
        platform = AgentPlatform(settings_for(tmp_path))
        await platform.start()
        try:
            run = await platform.start_run(
                scenario="code_repair",
                task="invalid reviewer edit",
                inputs={"file_path": "edited.py", "apply_changes": True},
            )
            run_id = run["run_id"]
            await platform.wait_for_run(run_id)
            await platform.resume_run(
                run_id,
                decision={
                    "approved": True,
                    "edits": {"revised_code": "def broken(:\n"},
                },
            )
            await platform.wait_for_run(run_id)
            failed = await platform.get_run(run_id)
            assert failed["status"] == "failed"
            assert "not valid Python" in failed["error"]
            assert not (tmp_path / "workspace" / "edited.py").exists()
        finally:
            await platform.stop()

    asyncio.run(scenario())


def test_zero_step_budget_is_rejected(tmp_path: Path) -> None:
    async def scenario() -> None:
        platform = AgentPlatform(settings_for(tmp_path))
        await platform.start()
        try:
            with pytest.raises(ValueError, match="between 2 and 50"):
                await platform.start_run(
                    scenario="research",
                    task="invalid budget",
                    max_steps=0,
                )
        finally:
            await platform.stop()

    asyncio.run(scenario())


def test_step_budget_stops_run(tmp_path: Path) -> None:
    async def scenario() -> None:
        platform = AgentPlatform(settings_for(tmp_path))
        await platform.start()
        try:
            run = await platform.start_run(
                scenario="research",
                task="budget",
                max_steps=2,
            )
            await platform.wait_for_run(run["run_id"])
            failed = await platform.get_run(run["run_id"])
            assert failed["status"] == "failed"
            assert "step budget exhausted" in failed["error"]
        finally:
            await platform.stop()

    asyncio.run(scenario())


def test_api_lifecycle(tmp_path: Path) -> None:
    platform = AgentPlatform(settings_for(tmp_path))
    app = create_app(platform)
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert len(client.get("/scenarios").json()) == 4
        response = client.post(
            "/runs",
            json={
                "scenario": "approval",
                "task": "API approval test",
                "inputs": {"amount": 200},
            },
        )
        assert response.status_code == 202
        run_id = response.json()["run_id"]

        detail = None
        for _ in range(40):
            detail = client.get(f"/runs/{run_id}").json()
            if detail["status"] == "awaiting_approval":
                break
            time.sleep(0.025)

        assert detail is not None
        assert detail["status"] == "awaiting_approval"
        invalid = client.post(
            f"/runs/{run_id}/resume",
            json={"approved": "false"},
        )
        assert invalid.status_code == 422
        assert client.get(f"/runs/{run_id}").json()["status"] == "awaiting_approval"
        resumed = client.post(
            f"/runs/{run_id}/resume",
            json={
                "approved": True,
                "approved_roles": ["manager"],
                "comment": "approved via API",
            },
        )
        assert resumed.status_code == 202

        completed = None
        for _ in range(40):
            completed = client.get(f"/runs/{run_id}").json()
            if completed["status"] == "completed":
                break
            time.sleep(0.025)
        assert completed is not None
        assert completed["status"] == "completed"
        history = client.get(f"/runs/{run_id}/history").json()
        assert history


def test_frontend_and_runtime_info(tmp_path: Path) -> None:
    platform = AgentPlatform(settings_for(tmp_path))
    app = create_app(platform)
    with TestClient(app) as client:
        root = client.get("/")
        assert root.status_code == 200
        assert "Agent Control Room" in root.text

        page = client.get("/ui")
        assert page.status_code == 200
        assert "启动一个智能体任务" in page.text
        assert "/static/app.js" in page.text

        stylesheet = client.get("/static/app.css")
        assert stylesheet.status_code == 200
        assert ".approval-card" in stylesheet.text

        script = client.get("/static/app.js")
        assert script.status_code == 200
        assert "submitApproval" in script.text

        runtime = client.get("/runtime")
        assert runtime.status_code == 200
        body = runtime.json()
        assert body["model"] == "unused"
        assert body["llm_enabled"] is False
        assert "api_key" not in body
