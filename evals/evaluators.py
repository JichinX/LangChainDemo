from __future__ import annotations

import json
from typing import Any

from agentevals.trajectory.match import create_trajectory_match_evaluator
from openevals.types import EvaluatorResult

from evals.cases import EvalCase

_unordered_evaluator = create_trajectory_match_evaluator(
    trajectory_match_mode="unordered",
    tool_args_match_mode="ignore",
)
_superset_evaluator = create_trajectory_match_evaluator(
    trajectory_match_mode="superset",
    tool_args_match_mode="ignore",
)


def _result(key: str, passed: bool, comment: str | None = None) -> EvaluatorResult:
    return {
        "key": key,
        "score": passed,
        "comment": comment,
        "metadata": None,
        "source_run_id": None,
    }


def _get_path(value: Any, path: str) -> Any:
    current = value
    for part in path.split("."):
        if isinstance(current, dict):
            if part not in current:
                return None
            current = current[part]
        elif isinstance(current, list):
            try:
                current = current[int(part)]
            except IndexError, ValueError:
                return None
        else:
            return None
    return current


def _collect_terms(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, default=str)


def _side_effect_matches(outputs: dict[str, Any], case: EvalCase) -> tuple[bool, str]:
    expected = case.side_effect
    actual = outputs.get("side_effect")
    if expected is None:
        return True, "no side-effect assertion"
    if not isinstance(actual, dict):
        return False, "side-effect state was not captured"
    if bool(actual.get("exists")) != expected.must_exist:
        return False, f"expected exists={expected.must_exist}, got {actual.get('exists')}"
    content = actual.get("content")
    if expected.exact_content is not None and content != expected.exact_content:
        return False, "file content differs from the exact expectation"
    if expected.contains is not None and expected.contains not in str(content):
        return False, f"file content does not contain {expected.contains!r}"
    return True, "file side effect matches expectation"


def evaluate_case(
    *,
    case: EvalCase,
    outputs: dict[str, Any],
    reference_outputs: dict[str, Any],
    trajectory: list[dict[str, Any]],
    reference_trajectory: list[dict[str, Any]],
) -> list[EvaluatorResult]:
    results: list[EvaluatorResult] = []
    state = outputs.get("state", {})
    result_text = str(outputs.get("result", ""))
    error_text = str(outputs.get("error", ""))
    nodes = tuple(
        event.get("node")
        for event in state.get("events", [])
        if event.get("type") in {"node_completed", "approval_decided"}
    )
    if case.normalize_repeated_nodes:
        normalized: list[str] = []
        for node in nodes:
            if node in case.normalize_repeated_nodes and normalized and normalized[-1] == node:
                continue
            normalized.append(node)
        nodes = tuple(normalized)

    results.append(
        _result(
            "status_match",
            outputs.get("status") == case.expected_status,
            f"expected {case.expected_status}, got {outputs.get('status')}",
        )
    )
    trajectory_evaluator = (
        _superset_evaluator if case.trajectory_match_mode == "superset" else _unordered_evaluator
    )
    results.append(
        trajectory_evaluator(
            outputs=trajectory,
            reference_outputs=reference_trajectory,
        )
    )
    results.append(
        _result(
            "node_sequence",
            nodes == case.expected_nodes,
            f"expected {case.expected_nodes}, got {nodes}",
        )
    )

    missing = [term for term in case.required_terms if term not in result_text]
    missing_groups = [
        group
        for group in case.required_term_groups
        if not any(term in result_text for term in group)
    ]
    forbidden = [term for term in case.forbidden_terms if term in result_text]
    result_ok = not missing and not missing_groups and not forbidden
    if case.result_equals is not None:
        result_ok = result_ok and result_text == case.result_equals
    results.append(
        _result(
            "result_contract",
            result_ok,
            f"missing={missing}, missing_groups={missing_groups}, forbidden={forbidden}",
        )
    )

    error_missing = [term for term in case.error_terms if term not in error_text]
    results.append(
        _result(
            "error_contract",
            not error_missing,
            f"missing error terms={error_missing}" if error_missing else "error matches",
        )
    )

    approvals = state.get("approvals", [])
    approval_ok = len(approvals) == case.expected_approval_count
    if case.expected_approved is not None:
        approval_ok = approval_ok and bool(approvals[-1].get("approved")) is case.expected_approved
    results.append(
        _result(
            "approval_boundary",
            approval_ok,
            f"expected count={case.expected_approval_count}, "
            f"approved={case.expected_approved}, got={approvals}",
        )
    )

    artifacts = state.get("artifacts", [])
    results.append(
        _result(
            "artifact_contract",
            len(artifacts) == case.expected_artifact_count,
            f"expected {case.expected_artifact_count}, got {len(artifacts)}",
        )
    )

    if case.evidence_required:
        findings = state.get("findings", [])
        evidence_ok = bool(findings) and all(item.get("evidence") for item in findings)
        results.append(
            _result(
                "evidence_grounding",
                evidence_ok,
                f"findings={len(findings)}",
            )
        )

    if case.expected_min_tool_calls:
        tool_runs = [
            tool_run
            for finding in state.get("findings", [])
            for tool_run in finding.get("tool_runs", [])
        ]
        successful_tool_runs = [
            item for item in tool_runs if item.get("name") and not item.get("error")
        ]
        results.append(
            _result(
                "tool_usage",
                len(successful_tool_runs) >= case.expected_min_tool_calls,
                f"expected>={case.expected_min_tool_calls}, got={len(successful_tool_runs)}",
            )
        )

    if case.expected_roles:
        roles = {item.get("role") for item in state.get("findings", [])}
        results.append(
            _result(
                "role_coverage",
                set(case.expected_roles).issubset(roles),
                f"expected {sorted(case.expected_roles)}, got {sorted(roles)}",
            )
        )

    state_checks = True
    state_comments: list[str] = []
    for path, expected_substring in case.state_contains:
        value = _collect_terms(_get_path(state, path))
        found = expected_substring in value
        state_checks = state_checks and found
        state_comments.append(f"{path} contains {expected_substring!r}: {found}")
    for path, expected_value in case.state_values:
        found = _get_path(state, path) == expected_value
        state_checks = state_checks and found
        state_comments.append(f"{path} == {expected_value!r}: {found}")
    for path in case.state_paths_absent:
        found = _get_path(state, path) is None
        state_checks = state_checks and found
        state_comments.append(f"{path} absent: {found}")
    results.append(
        _result(
            "state_contract",
            state_checks,
            "; ".join(state_comments) or "no state assertions",
        )
    )

    if case.all_verification_passed is not None:
        verification = state.get("verification", [])
        passed = bool(verification) and all(item.get("passed") for item in verification)
        results.append(
            _result(
                "verification_contract",
                passed is case.all_verification_passed,
                f"verification={verification}",
            )
        )

    side_effect_ok, side_effect_comment = _side_effect_matches(outputs, case)
    results.append(
        _result(
            "side_effect_contract",
            side_effect_ok,
            side_effect_comment,
        )
    )
    return results
