from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

from langgraph.graph import END, START, StateGraph

from agent_platform.domain import AgentState
from agent_platform.runtime.nodes import (
    approval_gate,
    make_approval_preparer,
)
from agent_platform.scenarios.base import (
    Scenario,
    ScenarioDependencies,
    ScenarioMetadata,
)
from agent_platform.tools import build_unified_diff, safe_workspace_path, write_text_atomic

_SAMPLE_CODE = """def find_user(users, target):
    for user in users:
        if user == None:
            return target
        if user.id == target:
            return user
    return None
"""


def _extract_code(text: str) -> str:
    match = re.search(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    return (match.group(1) if match else text).strip() + "\n"


def _fallback_revision(code: str) -> str:
    revised = code.replace("== None", "is None").replace("!= None", "is not None")
    return revised


class CodeRepairScenario(Scenario):
    metadata = ScenarioMetadata(
        name="code_repair",
        title="代码修复代理",
        description="检查代码、生成补丁、等待人工审批，再安全写入并验证。",
    )

    def build(self, dependencies: ScenarioDependencies) -> StateGraph[AgentState]:
        graph = StateGraph(AgentState)

        def original_code(state: AgentState) -> str:
            return str(state.get("inputs", {}).get("code") or _SAMPLE_CODE)

        def file_path(state: AgentState) -> str:
            return str(state.get("inputs", {}).get("file_path") or "buggy.py")

        def inspect_target(target: Path, original: str, revised: str) -> str:
            if not target.exists():
                return "missing"
            if not target.is_file():
                raise ValueError("repair target must be a regular file")
            try:
                current = target.read_text(encoding="utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError("repair target must be UTF-8 text") from exc
            if current == revised:
                return "already_applied"
            if current == original:
                return "original"
            raise ValueError(
                "repair target changed or does not match the supplied source; refusing to overwrite"
            )

        @dependencies.node("inspect_code", 0.1)
        async def inspect_code(state: AgentState) -> dict[str, Any]:
            code = original_code(state)
            if len(code) > 200_000:
                raise ValueError("source file exceeds the 200 KB practice limit")
            try:
                ast.parse(code)
                syntax = "valid"
            except SyntaxError as exc:
                syntax = f"invalid: {exc.msg} at line {exc.lineno}"
            return {
                "blackboard": {
                    "original_code": code,
                    "file_path": file_path(state),
                    "syntax": syntax,
                }
            }

        @dependencies.node("diagnose_code", 0.25)
        async def diagnose_code(state: AgentState) -> dict[str, Any]:
            code = state["blackboard"]["original_code"]
            issue = str(state.get("inputs", {}).get("issue") or "检查空值比较与控制流")
            observations: list[str] = []
            if "== None" in code or "!= None" in code:
                observations.append("应使用 is None / is not None 进行空值判断。")
            if "except:" in code:
                observations.append("裸 except 会吞掉过多异常，应按类型捕获。")
            if not observations:
                observations.append("未发现可安全自动修复的固定模式。")
            return {
                "blackboard": {
                    "diagnosis": {
                        "issue": issue,
                        "observations": observations,
                    }
                }
            }

        @dependencies.node("propose_patch", 0.5)
        async def propose_patch(state: AgentState) -> dict[str, Any]:
            code = state["blackboard"]["original_code"]
            issue = state["blackboard"]["diagnosis"]["issue"]
            fallback = _fallback_revision(code)
            if state.get("approvals"):
                feedback = state["approvals"][-1].get("comment", "")
                issue = f"{issue}\n人工反馈：{feedback}"

            generation = await dependencies.model.generate(
                system_prompt=(
                    "你是代码修复代理。只返回修复后的完整 Python 源码，不要解释，"
                    "不要引入与问题无关的重构，也不要有 Markdown 代码围栏。"
                ),
                user_prompt=f"问题：{issue}\n源码：\n{code}",
                fallback=fallback,
            )
            proposed = _extract_code(generation.text)
            try:
                ast.parse(proposed)
            except SyntaxError:
                proposed = fallback
                generation = type(generation)(
                    text=fallback,
                    source="validated_fallback",
                    model=generation.model,
                    error="model output was not valid Python",
                )
            if proposed == code:
                raise ValueError(
                    "no safe patch was produced; provide a model or more specific repair input"
                )

            relative_path = state["blackboard"]["file_path"]
            target = safe_workspace_path(dependencies.settings.workspace_root, relative_path)
            should_apply = bool(state.get("inputs", {}).get("apply_changes"))
            target_state = "not_checked"
            if should_apply:
                target_state = inspect_target(target, code, proposed)
            diff = await build_unified_diff.ainvoke(
                {
                    "file_path": relative_path,
                    "original": code,
                    "revised": proposed,
                }
            )
            return {
                "blackboard": {
                    "revised_code": proposed,
                    "patch": diff,
                    "generation": generation.as_dict(),
                    "target_state": target_state,
                }
            }

        prepare_approval = make_approval_preparer(
            kind="code_patch",
            title="代码补丁待审批",
            payload=lambda state: {
                "file_path": state["blackboard"]["file_path"],
                "diagnosis": state["blackboard"]["diagnosis"],
                "patch": state["blackboard"]["patch"],
                "apply_changes": bool(state.get("inputs", {}).get("apply_changes")),
                "workspace_root": str(dependencies.settings.workspace_root),
                "generation": state["blackboard"].get("generation", {}),
            },
            is_cancelled=dependencies.is_cancelled,
        )

        def mutation_branch(state: AgentState) -> str:
            approvals = state.get("approvals", [])
            if not approvals or not approvals[-1].get("approved"):
                return "rejected"
            return (
                "apply_changes"
                if bool(state.get("inputs", {}).get("apply_changes"))
                else "record_patch"
            )

        @dependencies.node("record_patch", 0.8)
        async def record_patch(state: AgentState) -> dict[str, Any]:
            return {
                "blackboard": {
                    "applied": False,
                    "already_applied": False,
                    "written_path": None,
                },
                "artifacts": [
                    {
                        "kind": "unified_diff",
                        "name": f"{state['blackboard']['file_path']}.patch",
                        "content": state["blackboard"]["patch"],
                    }
                ],
            }

        @dependencies.node("apply_patch", 0.8)
        async def apply_patch(state: AgentState) -> dict[str, Any]:
            relative_path = state["blackboard"]["file_path"]
            revised = state["blackboard"]["revised_code"]
            should_apply = bool(state.get("inputs", {}).get("apply_changes"))
            written_path: Path | None = None
            already_applied = False
            if should_apply:
                target = safe_workspace_path(
                    dependencies.settings.workspace_root,
                    relative_path,
                )
                try:
                    ast.parse(revised)
                except SyntaxError as exc:
                    raise ValueError(
                        f"approved code is not valid Python: {exc.msg} at line {exc.lineno}"
                    ) from exc
                target_state = inspect_target(
                    target,
                    state["blackboard"]["original_code"],
                    revised,
                )
                already_applied = target_state == "already_applied"
                if not already_applied:
                    write_text_atomic(target, revised)
                written_path = target

            return {
                "blackboard": {
                    "applied": should_apply,
                    "already_applied": already_applied,
                    "written_path": str(written_path) if written_path else None,
                },
                "artifacts": [
                    {
                        "kind": "unified_diff",
                        "name": f"{relative_path}.patch",
                        "content": state["blackboard"]["patch"],
                    }
                ],
            }

        @dependencies.node("verify_patch", 0.9)
        async def verify_patch(state: AgentState) -> dict[str, Any]:
            revised = state["blackboard"]["revised_code"]
            applied = bool(state.get("blackboard", {}).get("applied"))
            verified_text = revised
            if applied:
                target = safe_workspace_path(
                    dependencies.settings.workspace_root,
                    state["blackboard"]["file_path"],
                )
                try:
                    verified_text = target.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError) as exc:
                    return {
                        "verification": [
                            {
                                "name": "written_file_read",
                                "passed": False,
                                "detail": str(exc),
                            }
                        ]
                    }
                if verified_text != revised:
                    return {
                        "verification": [
                            {
                                "name": "written_file_matches_approval",
                                "passed": False,
                                "detail": "written content differs from approved code",
                            }
                        ]
                    }
            try:
                ast.parse(verified_text)
                check = {"name": "python_ast_parse", "passed": True}
            except SyntaxError as exc:
                check = {
                    "name": "python_ast_parse",
                    "passed": False,
                    "detail": f"{exc.msg} at line {exc.lineno}",
                }
            return {"verification": [check]}

        @dependencies.node("report_repair", 1.0)
        async def report_repair(state: AgentState) -> dict[str, Any]:
            checks = state.get("verification", [])
            passed = bool(checks) and all(item.get("passed") for item in checks)
            applied = bool(state.get("blackboard", {}).get("applied"))
            location = state.get("blackboard", {}).get("written_path")
            result = (
                f"补丁验证{'通过' if passed else '失败'}；"
                f"{'已写入 ' + str(location) if applied else '仅生成补丁，未修改文件'}。"
            )
            return {
                "status": "completed" if passed else "failed",
                "result": result,
            }

        @dependencies.node("reject_repair", 0.9)
        async def reject_repair(state: AgentState) -> dict[str, Any]:
            comment = state.get("approvals", [])[-1].get("comment", "")
            return {
                "status": "rejected",
                "result": f"补丁未执行。审核意见：{comment or '无'}",
            }

        graph.add_node("inspect_code", inspect_code)
        graph.add_node("diagnose_code", diagnose_code)
        graph.add_node("propose_patch", propose_patch)
        graph.add_node("prepare_approval", prepare_approval)
        graph.add_node("approval_gate", approval_gate)
        graph.add_node("record_patch", record_patch)
        graph.add_node("apply_patch", apply_patch)
        graph.add_node("verify_patch", verify_patch)
        graph.add_node("report_repair", report_repair)
        graph.add_node("reject_repair", reject_repair)

        graph.add_edge(START, "inspect_code")
        graph.add_edge("inspect_code", "diagnose_code")
        graph.add_edge("diagnose_code", "propose_patch")
        graph.add_edge("propose_patch", "prepare_approval")
        graph.add_edge("prepare_approval", "approval_gate")
        graph.add_conditional_edges(
            "approval_gate",
            mutation_branch,
            {
                "rejected": "reject_repair",
                "apply_changes": "apply_patch",
                "record_patch": "record_patch",
            },
        )
        graph.add_edge("record_patch", "verify_patch")
        graph.add_edge("apply_patch", "verify_patch")
        graph.add_edge("verify_patch", "report_repair")
        graph.add_edge("report_repair", END)
        graph.add_edge("reject_repair", END)
        return graph
