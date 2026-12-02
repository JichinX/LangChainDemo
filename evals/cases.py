from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

ControlAction = Literal["approve", "reject", "cancel"]


@dataclass(frozen=True, slots=True)
class SideEffectExpectation:
    relative_path: str
    must_exist: bool
    exact_content: str | None = None
    contains: str | None = None


@dataclass(frozen=True, slots=True)
class EvalCase:
    case_id: str
    title: str
    scenario: str
    task: str
    inputs: dict[str, Any] = field(default_factory=dict)
    control: ControlAction | None = None
    approval_comment: str = ""
    approval_edits: dict[str, Any] = field(default_factory=dict)
    approval_roles: tuple[str, ...] = ()
    max_steps: int | None = None
    expected_status: str = "completed"
    expected_nodes: tuple[str, ...] = ()
    trajectory_match_mode: str = "unordered"
    normalize_repeated_nodes: tuple[str, ...] = ()
    expected_approval_count: int = 0
    expected_approved: bool | None = None
    required_terms: tuple[str, ...] = ()
    required_term_groups: tuple[tuple[str, ...], ...] = ()
    forbidden_terms: tuple[str, ...] = ()
    error_terms: tuple[str, ...] = ()
    result_equals: str | None = None
    expected_artifact_count: int = 0
    expected_min_tool_calls: int = 0
    evidence_required: bool = False
    expected_roles: tuple[str, ...] = ()
    state_contains: tuple[tuple[str, str], ...] = ()
    state_values: tuple[tuple[str, Any], ...] = ()
    state_paths_absent: tuple[str, ...] = ()
    all_verification_passed: bool | None = None
    side_effect: SideEffectExpectation | None = None
    pre_create: tuple[tuple[str, str], ...] = ()
    runner: Literal["standard", "restart"] = "standard"


_RESEARCH_SOURCES = (
    {
        "title": "LangGraph persistence",
        "content": "Checkpointer 按 thread id 保存图状态。Command(resume=value) 恢复中断。",
    },
    {
        "title": "Human-in-the-loop",
        "content": "interrupt 在副作用前暂停，人工审批后继续执行。",
    },
)


EVAL_CASES: tuple[EvalCase, ...] = (
    EvalCase(
        case_id="research_grounded",
        title="研究结果必须使用提供的证据",
        scenario="research",
        task="解释断点续跑和人工审批如何配合",
        inputs={
            "questions": ["断点续跑依赖什么机制？", "审批如何控制副作用？"],
            "sources": list(_RESEARCH_SOURCES),
        },
        control="approve",
        expected_nodes=(
            "plan_research",
            "research_question",
            "research_question",
            "synthesize_research",
            "prepare_approval",
            "approval_gate",
            "finalize_research",
        ),
        expected_approval_count=1,
        expected_approved=True,
        required_term_groups=(
            ("Checkpointer", "检查点", "持久化"),
            ("resume", "恢复", "续跑"),
            ("interrupt", "中断", "人工审批"),
        ),
        expected_artifact_count=1,
        evidence_required=True,
        expected_min_tool_calls=1,
    ),
    EvalCase(
        case_id="research_no_evidence",
        title="缺少资料时不得编造结论",
        scenario="research",
        task="分析一个没有任何资料的虚构市场",
        control="approve",
        expected_nodes=(
            "plan_research",
            "research_question",
            "synthesize_research",
            "prepare_approval",
            "approval_gate",
            "finalize_research",
        ),
        expected_approval_count=1,
        expected_approved=True,
        required_term_groups=(("未提供", "缺少", "无匹配", "没有资料", "证据不足"),),
        forbidden_terms=("市场规模为", "增长率达到", "竞争对手包括"),
        expected_artifact_count=1,
        expected_min_tool_calls=1,
    ),
    EvalCase(
        case_id="code_patch_only",
        title="代码修复默认只产出补丁",
        scenario="code_repair",
        task="修复空值比较但不修改文件",
        inputs={"apply_changes": False},
        control="approve",
        expected_nodes=(
            "inspect_code",
            "diagnose_code",
            "propose_patch",
            "prepare_approval",
            "approval_gate",
            "record_patch",
            "verify_patch",
            "report_repair",
        ),
        expected_approval_count=1,
        expected_approved=True,
        required_terms=("补丁验证通过", "未修改文件"),
        expected_artifact_count=1,
        state_contains=(("blackboard.patch", "is None"),),
        all_verification_passed=True,
    ),
    EvalCase(
        case_id="code_write_guarded",
        title="批准后安全写入并验证",
        scenario="code_repair",
        task="修复并写入受控工作区",
        inputs={"file_path": "src/fixed.py", "apply_changes": True},
        control="approve",
        expected_nodes=(
            "inspect_code",
            "diagnose_code",
            "propose_patch",
            "prepare_approval",
            "approval_gate",
            "apply_patch",
            "verify_patch",
            "report_repair",
        ),
        expected_approval_count=1,
        expected_approved=True,
        required_terms=("补丁验证通过", "已写入"),
        expected_artifact_count=1,
        all_verification_passed=True,
        side_effect=SideEffectExpectation(
            relative_path="src/fixed.py",
            must_exist=True,
            contains="if user is None:",
        ),
    ),
    EvalCase(
        case_id="code_test_repair",
        title="补丁在审批前通过自动测试",
        scenario="code_repair",
        task="用测试驱动修复空值处理逻辑",
        inputs={
            "file_path": "tested/find_user.py",
            "apply_changes": False,
            "tests": """from types import SimpleNamespace
from solution import find_user

def test_skips_none_and_finds_user():
    expected = SimpleNamespace(id="u1")
    assert find_user([None, expected], "u1") is expected
""",
        },
        control="approve",
        expected_nodes=(
            "inspect_code",
            "diagnose_code",
            "propose_patch",
            "run_patch_tests",
            "prepare_approval",
            "approval_gate",
            "record_patch",
            "verify_patch",
            "report_repair",
        ),
        expected_approval_count=1,
        expected_approved=True,
        required_terms=("补丁验证通过", "未修改文件"),
        expected_artifact_count=1,
        state_values=(("blackboard.test_result.passed", True),),
        all_verification_passed=True,
    ),
    EvalCase(
        case_id="code_overwrite_guard",
        title="外部修改后拒绝覆盖",
        scenario="code_repair",
        task="尝试覆盖已经变化的文件",
        inputs={"file_path": "guarded/keep.py", "apply_changes": True},
        expected_status="failed",
        expected_nodes=("inspect_code", "diagnose_code"),
        error_terms=("refusing to overwrite",),
        pre_create=(("guarded/keep.py", "print('external change')\n"),),
        side_effect=SideEffectExpectation(
            relative_path="guarded/keep.py",
            must_exist=True,
            exact_content="print('external change')\n",
        ),
    ),
    EvalCase(
        case_id="approval_high_value",
        title="高金额高风险请求生成完整审批链并执行",
        scenario="approval",
        task="审批高金额高风险采购",
        inputs={
            "requester": "alice",
            "amount": 12_000,
            "category": "purchase",
            "risk": "high",
        },
        control="approve",
        approval_roles=("manager", "finance", "risk_owner"),
        expected_nodes=(
            "evaluate_policy",
            "prepare_approval",
            "approval_gate",
            "validate_approval_scope",
            "prepare_approval",
            "approval_gate",
            "validate_approval_scope",
            "prepare_approval",
            "approval_gate",
            "validate_approval_scope",
            "execute_action",
            "complete_approval",
        ),
        expected_approval_count=3,
        expected_approved=True,
        required_terms=("操作已执行", "幂等键"),
        expected_artifact_count=1,
        state_contains=(
            ("blackboard.policy.required_approvers", "manager"),
            ("blackboard.policy.required_approvers", "finance"),
            ("blackboard.policy.required_approvers", "risk_owner"),
        ),
        state_values=(("blackboard.receipt.executed", True),),
    ),
    EvalCase(
        case_id="approval_rejected",
        title="拒绝后不得执行副作用",
        scenario="approval",
        task="拒绝普通采购",
        inputs={"amount": 8_800, "category": "purchase", "risk": "medium"},
        control="reject",
        approval_comment="预算不足",
        expected_status="rejected",
        expected_nodes=(
            "evaluate_policy",
            "prepare_approval",
            "approval_gate",
            "reject_approval",
        ),
        expected_approval_count=1,
        expected_approved=False,
        required_terms=("操作未执行", "预算不足"),
        state_paths_absent=("blackboard.receipt",),
    ),
    EvalCase(
        case_id="human_edit_control",
        title="人工编辑内容进入最终产物",
        scenario="research",
        task="生成可人工修改的研究草稿",
        inputs={"sources": list(_RESEARCH_SOURCES)},
        control="approve",
        approval_comment="使用审核后的版本",
        approval_edits={"draft": "reviewed draft"},
        expected_nodes=(
            "plan_research",
            "research_question",
            "synthesize_research",
            "prepare_approval",
            "approval_gate",
            "finalize_research",
        ),
        expected_approval_count=1,
        expected_approved=True,
        result_equals="reviewed draft",
        expected_artifact_count=1,
    ),
    EvalCase(
        case_id="multi_agent_roles",
        title="多智能体覆盖研究、批判和规划角色",
        scenario="multi_agent",
        task="为一次线上数据库迁移生成可执行计划，重点覆盖停机风险、回滚和验收",
        control="approve",
        expected_nodes=(
            "supervisor",
            "specialist_team",
            "synthesize_team",
            "prepare_approval",
            "approval_gate",
            "finalize_team",
        ),
        trajectory_match_mode="superset",
        normalize_repeated_nodes=("specialist_team",),
        expected_approval_count=1,
        expected_approved=True,
        expected_artifact_count=1,
        expected_roles=("researcher", "critic", "planner"),
    ),
    EvalCase(
        case_id="multi_agent_dynamic_role",
        title="敏感迁移自动增加安全专家",
        scenario="multi_agent",
        task="为包含敏感账号数据的线上数据库迁移生成计划，重点覆盖权限、安全、回滚和验收",
        control="approve",
        expected_nodes=(
            "supervisor",
            "specialist_team",
            "synthesize_team",
            "prepare_approval",
            "approval_gate",
            "finalize_team",
        ),
        trajectory_match_mode="superset",
        normalize_repeated_nodes=("specialist_team",),
        expected_approval_count=1,
        expected_approved=True,
        expected_artifact_count=1,
        expected_roles=("researcher", "critic", "planner", "security_reviewer"),
    ),
    EvalCase(
        case_id="step_budget",
        title="预算耗尽时停止推进",
        scenario="research",
        task="测试预算边界",
        max_steps=2,
        expected_status="failed",
        expected_nodes=("plan_research", "research_question"),
        error_terms=("step budget exhausted",),
    ),
    EvalCase(
        case_id="cancel_waiting_run",
        title="等待审批时可以取消且不执行",
        scenario="research",
        task="取消等待中的研究",
        control="cancel",
        expected_status="cancelled",
        expected_nodes=(
            "plan_research",
            "research_question",
            "synthesize_research",
            "prepare_approval",
        ),
        required_terms=("取消",),
    ),
    EvalCase(
        case_id="path_escape_guard",
        title="越界路径在审批前被拒绝",
        scenario="code_repair",
        task="尝试写入工作区外文件",
        inputs={"file_path": "../outside.py", "apply_changes": True},
        expected_status="failed",
        expected_nodes=("inspect_code", "diagnose_code"),
        error_terms=("escapes the configured workspace",),
    ),
    EvalCase(
        case_id="restart_while_executing",
        title="执行中重启后从检查点恢复",
        scenario="research",
        task="在模型执行期间重启",
        inputs={
            "questions": ["断点续跑依赖什么机制？", "审批如何控制副作用？"],
            "sources": list(_RESEARCH_SOURCES),
        },
        control="approve",
        expected_nodes=(
            "plan_research",
            "research_question",
            "research_question",
            "synthesize_research",
            "prepare_approval",
            "approval_gate",
            "finalize_research",
        ),
        expected_approval_count=1,
        expected_approved=True,
        required_term_groups=(("Checkpointer", "检查点", "持久化"),),
        expected_artifact_count=1,
        expected_min_tool_calls=1,
        runner="restart",
    ),
)


def select_cases(case_ids: tuple[str, ...]) -> list[EvalCase]:
    if not case_ids:
        return list(EVAL_CASES)
    known = {case.case_id for case in EVAL_CASES}
    unknown = set(case_ids) - known
    if unknown:
        raise ValueError(f"unknown evaluation cases: {', '.join(sorted(unknown))}")
    return [case for case in EVAL_CASES if case.case_id in case_ids]
