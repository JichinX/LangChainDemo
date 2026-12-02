from __future__ import annotations

import asyncio
import json
import re
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent_platform.api import create_app
from agent_platform.config import Settings
from agent_platform.domain import RunConflictError
from agent_platform.model import Generation, ModelGateway
from agent_platform.runtime.service import AgentPlatform
from agent_platform.scenarios.multi_agent import SupervisorDecision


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


def test_checkpoint_fork_starts_new_thread_from_selected_state(tmp_path: Path) -> None:
    async def scenario() -> None:
        platform = AgentPlatform(settings_for(tmp_path))
        await platform.start()
        try:
            run = await platform.start_run(
                scenario="research",
                task="fork me",
                execution_mode="replay",
                inputs={
                    "sources": [
                        {
                            "title": "source",
                            "content": "checkpoint state can be forked",
                        }
                    ]
                },
            )
            source_id = run["run_id"]
            await platform.wait_for_run(source_id)
            history = await platform.history(source_id)
            checkpoint = next(item for item in history if "approval_gate" in item["next"])

            forked = await platform.fork_run(
                source_id,
                checkpoint_id=checkpoint["checkpoint_id"],
            )
            forked_id = forked["run_id"]
            assert forked_id != source_id
            await platform.wait_for_run(forked_id)
            detail = await platform.get_run(forked_id)
            assert detail["status"] == "awaiting_approval"
            assert detail["metadata"]["forked_from"] == source_id
            assert detail["metadata"]["forked_checkpoint"] == checkpoint["checkpoint_id"]
        finally:
            await platform.stop()

    asyncio.run(scenario())


def test_long_term_memory_persists_across_threads_and_restart(tmp_path: Path) -> None:
    settings = settings_for(tmp_path)

    async def first_process() -> None:
        platform = AgentPlatform(settings)
        await platform.start()
        try:
            run = await platform.start_run(
                scenario="research",
                task="remember this research result",
                inputs={
                    "user_id": "alice",
                    "sources": [
                        {
                            "title": "source",
                            "content": "checkpoint persists state",
                        }
                    ],
                },
            )
            await platform.wait_for_run(run["run_id"])
            await platform.resume_run(run["run_id"], decision={"approved": True})
            await platform.wait_for_run(run["run_id"])
            memories = await platform.get_memory("alice")
            assert any(item["key"] == "last_research" for item in memories)
        finally:
            await platform.stop()

    async def second_process() -> None:
        platform = AgentPlatform(settings)
        await platform.start()
        try:
            memories = await platform.get_memory("alice")
            assert any(item["key"] == "last_research" for item in memories)

            run = await platform.start_run(
                scenario="research",
                task="use remembered context",
                inputs={"user_id": "alice", "sources": []},
            )
            await platform.wait_for_run(run["run_id"])
            waiting = await platform.get_run(run["run_id"])
            keys = {item["key"] for item in waiting["state"]["blackboard"]["memory"]}
            assert "last_research" in keys
        finally:
            await platform.stop()

    asyncio.run(first_process())
    asyncio.run(second_process())


def test_restart_recovers_executing_run(tmp_path: Path) -> None:
    settings = settings_for(tmp_path)

    class BlockingModel(ModelGateway):
        def __init__(self) -> None:
            self.started = asyncio.Event()

        def bind_tools(self, tools):
            return None

        async def generate(
            self,
            *,
            system_prompt: str,
            user_prompt: str,
            fallback: str,
            **kwargs,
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


def test_supervisor_dynamically_adds_specialist_role(tmp_path: Path) -> None:
    class DynamicSupervisorModel(ModelGateway):
        def __init__(self) -> None:
            pass

        def bind_tools(self, tools):
            return None

        async def generate(
            self,
            *,
            system_prompt: str,
            user_prompt: str,
            fallback: str,
            **kwargs,
        ) -> Generation:
            return Generation(text=fallback, source="test_specialist")

        async def generate_structured(
            self,
            *,
            schema,
            system_prompt: str,
            user_prompt: str,
            fallback,
            **kwargs,
        ):
            decision = SupervisorDecision(
                roles=["researcher", "critic", "planner", "security_reviewer"],
                rationale="The migration requires an explicit security review.",
            )
            return decision, Generation(
                text=decision.model_dump_json(),
                source="test_supervisor",
            )

    async def scenario() -> None:
        platform = AgentPlatform(
            settings_for(tmp_path),
            model=DynamicSupervisorModel(),
        )
        await platform.start()
        try:
            run = await platform.start_run(
                scenario="multi_agent",
                task="迁移涉及敏感账号数据",
            )
            run_id = run["run_id"]
            await platform.wait_for_run(run_id)
            waiting = await platform.get_run(run_id)
            assert waiting["status"] == "awaiting_approval"
            assert (
                waiting["state"]["blackboard"]["supervisor"]["generation"]["source"]
                == "test_supervisor"
            )
            roles = {item["role"] for item in waiting["state"]["findings"]}
            assert roles == {
                "researcher",
                "critic",
                "planner",
                "security_reviewer",
            }
        finally:
            await platform.stop()

    asyncio.run(scenario())


def test_model_node_uses_retry_policy(tmp_path: Path) -> None:
    class FlakyModel(ModelGateway):
        def __init__(self) -> None:
            self.calls = 0

        def bind_tools(self, tools):
            return None

        async def generate(
            self,
            *,
            system_prompt: str,
            user_prompt: str,
            fallback: str,
            **kwargs,
        ) -> Generation:
            self.calls += 1
            if self.calls == 1:
                raise TimeoutError("transient model timeout")
            return Generation(text=fallback, source="retry_success")

    async def scenario() -> None:
        model = FlakyModel()
        platform = AgentPlatform(settings_for(tmp_path), model=model)
        await platform.start()
        try:
            run = await platform.start_run(
                scenario="research",
                task="retry model node",
                inputs={
                    "sources": [
                        {
                            "title": "source",
                            "content": "checkpoint can resume",
                        }
                    ]
                },
            )
            await platform.wait_for_run(run["run_id"])
            detail = await platform.get_run(run["run_id"])
            assert detail["status"] == "awaiting_approval"
            assert model.calls >= 2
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


def test_code_repair_retries_after_test_failure(tmp_path: Path) -> None:
    fixed_code = """def find_user(users, target):
    for user in users:
        if user is None:
            continue
        if user.id == target:
            return user
    return None
"""
    broken_but_valid = '"""Temporary invalid repair."""\n' + fixed_code.replace(
        "if user is None:\n            continue",
        "if user is None:\n            return target",
    )

    class RetryModel(ModelGateway):
        def __init__(self) -> None:
            self.calls = 0

        def bind_tools(self, tools):
            return None

        async def generate(
            self,
            *,
            system_prompt: str,
            user_prompt: str,
            fallback: str,
            **kwargs,
        ) -> Generation:
            self.calls += 1
            if "测试失败反馈" in user_prompt:
                return Generation(text=fixed_code, source="test_retry")
            return Generation(text=broken_but_valid, source="test_initial")

    async def scenario() -> None:
        model = RetryModel()
        platform = AgentPlatform(settings_for(tmp_path), model=model)
        await platform.start()
        try:
            run = await platform.start_run(
                scenario="code_repair",
                task="retry after failing tests",
                inputs={
                    "file_path": "retry.py",
                    "apply_changes": False,
                    "tests": """from types import SimpleNamespace
from solution import find_user

def test_skips_none_and_finds_user():
    expected = SimpleNamespace(id="u1")
    assert find_user([None, expected], "u1") is expected
""",
                },
            )
            run_id = run["run_id"]
            await platform.wait_for_run(run_id)
            waiting = await platform.get_run(run_id)
            assert waiting["status"] == "awaiting_approval"
            assert waiting["state"]["blackboard"]["repair_attempts"] == 1
            assert waiting["state"]["blackboard"]["test_result"]["passed"] is True
            assert model.calls >= 2
            await platform.resume_run(run_id, decision={"approved": True})
            await platform.wait_for_run(run_id)
            assert (await platform.get_run(run_id))["status"] == "completed"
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
            continue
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
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "example.py").write_text("VALUE = 42\n", encoding="utf-8")
    platform = AgentPlatform(settings_for(tmp_path))
    app = create_app(platform)
    with TestClient(app) as client:
        root = client.get("/")
        assert root.status_code == 200
        assert "Deep Agent Harness" in root.text

        page = client.get("/ui")
        assert page.status_code == 200
        assert "历史会话" in page.text
        assert 'id="chat-messages"' in page.text
        assert 'id="workspace-sidebar"' in page.text
        assert 'id="load-example"' in page.text
        assert 'id="labs-dialog"' in page.text
        assert 'data-workspace-tab="trace"' in page.text
        assert "/static/assets/" in page.text

        stylesheet_path = re.search(r'href="(/static/assets/[^"]+\.css)"', page.text)
        script_path = re.search(r'src="(/static/assets/[^"]+\.js)"', page.text)
        assert stylesheet_path is not None
        assert script_path is not None

        stylesheet = client.get(stylesheet_path.group(1))
        assert stylesheet.status_code == 200
        assert ".harness-shell" in stylesheet.text
        assert ".workspace-sidebar" in stylesheet.text

        script = client.get(script_path.group(1))
        assert script.status_code == 200
        assert "/runs/" in script.text
        assert "/events" in script.text
        assert "history-collapsed" in script.text

        runtime = client.get("/runtime")
        assert runtime.status_code == 200
        body = runtime.json()
        assert body["model"] == "unused"
        assert body["llm_enabled"] is False
        assert body["long_term_memory"] is True
        assert "api_key" not in body
        assert client.get("/memory/unknown-user").json() == []

        evaluation = client.get("/evals/latest").json()
        assert evaluation["available"] is True
        assert evaluation["summary"]["cases_total"] >= 15

        files = client.get("/workspace/files").json()
        assert files[0]["path"] == "example.py"
        preview = client.get("/workspace/file", params={"path": "example.py"}).json()
        assert preview["content"] == "VALUE = 42\n"
        assert (
            client.get(
                "/workspace/file",
                params={"path": "../secret.txt"},
            ).status_code
            == 422
        )


def test_replay_mode_never_calls_configured_live_model(tmp_path: Path) -> None:
    key_file = tmp_path / "key"
    key_file.write_text("test-key-not-used", encoding="utf-8")
    settings = Settings(
        checkpoint_path=tmp_path / "checkpoints.sqlite",
        workspace_root=tmp_path / "workspace",
        memory_path=tmp_path / "memory.sqlite",
        openai_model="unused-replay-model",
        use_llm=True,
        strict_model=True,
        model_base_url="https://example.invalid",
        model_api_key_file=key_file,
    )

    async def scenario() -> None:
        platform = AgentPlatform(settings)
        await platform.start()
        try:
            run = await platform.start_run(
                scenario="research",
                task="replay mode",
                inputs={
                    "sources": [
                        {
                            "title": "source",
                            "content": "checkpoint can resume execution",
                        }
                    ]
                },
                execution_mode="replay",
            )
            await platform.wait_for_run(run["run_id"])
            waiting = await platform.get_run(run["run_id"])
            assert waiting["status"] == "awaiting_approval"
            assert waiting["state"]["blackboard"]["generation"]["source"] == "offline_fallback"
            assert waiting["state"]["blackboard"]["generation"]["prompt_version"] == "v1"
        finally:
            await platform.stop()

    asyncio.run(scenario())


def test_sse_run_events(tmp_path: Path) -> None:
    platform = AgentPlatform(settings_for(tmp_path))
    app = create_app(platform)
    with TestClient(app) as client:
        response = client.post(
            "/runs",
            json={
                "scenario": "approval",
                "task": "stream approval state",
                "inputs": {"amount": 100},
            },
        )
        run_id = response.json()["run_id"]

        with client.stream("GET", f"/runs/{run_id}/events") as stream:
            assert stream.status_code == 200
            assert stream.headers["content-type"].startswith("text/event-stream")
            payload = None
            for line in stream.iter_lines():
                if not line.startswith("data: "):
                    continue
                candidate = json.loads(line.removeprefix("data: "))
                if candidate.get("kind") != "trace":
                    payload = candidate
                    break
            assert payload is not None
            assert payload["run_id"] == run_id
            assert payload["status"] in {
                "queued",
                "running",
                "awaiting_approval",
                "completed",
            }


def test_sse_replays_recent_trace_events_to_late_subscribers(tmp_path: Path) -> None:
    platform = AgentPlatform(settings_for(tmp_path))
    app = create_app(platform)
    with TestClient(app) as client:
        response = client.post(
            "/runs",
            json={
                "scenario": "research",
                "task": "late trace subscriber",
                "execution_mode": "replay",
                "inputs": {
                    "sources": [
                        {
                            "title": "source",
                            "content": "checkpoint can resume execution",
                        }
                    ]
                },
            },
        )
        run_id = response.json()["run_id"]
        for _ in range(80):
            detail = client.get(f"/runs/{run_id}").json()
            if detail["status"] == "awaiting_approval":
                break
            time.sleep(0.025)

        trace_events: list[str] = []
        with client.stream("GET", f"/runs/{run_id}/events") as stream:
            for line in stream.iter_lines():
                if not line.startswith("data: "):
                    continue
                payload = json.loads(line.removeprefix("data: "))
                if payload.get("kind") == "trace":
                    trace_events.append(payload["event"])

        assert "model_start" in trace_events
        assert "model_end" in trace_events
        assert "tool_start" in trace_events
        assert "tool_end" in trace_events


def test_trace_endpoint_exposes_tools_and_model_calls(tmp_path: Path) -> None:
    platform = AgentPlatform(settings_for(tmp_path))
    app = create_app(platform)
    with TestClient(app) as client:
        response = client.post(
            "/runs",
            json={
                "scenario": "research",
                "task": "trace replay research",
                "execution_mode": "replay",
                "inputs": {
                    "sources": [
                        {
                            "title": "source",
                            "content": "checkpoint can resume execution",
                        }
                    ]
                },
            },
        )
        run_id = response.json()["run_id"]
        for _ in range(60):
            detail = client.get(f"/runs/{run_id}").json()
            if detail["status"] == "awaiting_approval":
                break
            time.sleep(0.025)

        trace = client.get(f"/runs/{run_id}/trace").json()
        assert trace["run_id"] == run_id
        assert trace["counts"]["nodes"] >= 4
        assert trace["counts"]["model_calls"] >= 1
        assert trace["counts"]["tool_calls"] >= 1
        assert trace["tools"][0]["name"] == "search_corpus"
        assert trace["metrics"]["model_calls"] >= 1
        assert trace["metrics"]["tool_calls"] >= 1
        assert trace["events"]
        assert any(event.get("event") == "tool_start" for event in trace["events"])


def test_fault_lab_executes_controlled_failures(tmp_path: Path) -> None:
    platform = AgentPlatform(settings_for(tmp_path))
    app = create_app(platform)
    with TestClient(app) as client:
        faults = client.get("/faults").json()
        assert {item["name"] for item in faults} == {
            "model_timeout",
            "tool_error",
            "budget_exhausted",
            "duplicate_resume",
            "file_modified",
        }

        for name in (
            "model_timeout",
            "tool_error",
            "budget_exhausted",
            "duplicate_resume",
            "file_modified",
        ):
            response = client.post(f"/faults/{name}", json={})
            assert response.status_code == 200
            result = response.json()
            assert result["passed"] is True, (name, result)
