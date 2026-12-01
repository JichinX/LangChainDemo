from __future__ import annotations

import argparse
import asyncio
import tempfile
from dataclasses import replace
from pathlib import Path

from agent_platform.config import Settings
from evals.runner import run_evaluations, write_report


def _print_summary(report: dict) -> None:
    summary = report["summary"]
    print(
        "Ability evals: "
        f"{summary['cases_passed']}/{summary['cases_total']} cases passed "
        f"({summary['case_pass_rate']:.1%}), "
        f"{summary['evaluations_passed']}/{summary['evaluations_total']} checks passed."
    )
    for result in report["results"]:
        mark = "PASS" if result["passed"] else "FAIL"
        failed = [evaluator["key"] for evaluator in result["evaluators"] if not evaluator["score"]]
        suffix = f" failed={failed}" if failed else ""
        print(f"[{mark}] {result['case_id']}: {result['title']}{suffix}")


async def _main(args: argparse.Namespace) -> int:
    with tempfile.TemporaryDirectory(prefix="agent-ability-evals-") as temp_dir:
        root = Path(temp_dir)
        base = Settings.from_env()
        settings = replace(
            base,
            checkpoint_path=root / "checkpoints.sqlite",
            workspace_root=root / "workspace",
            use_llm=args.use_llm,
            strict_model=args.use_llm,
        )
        report = await run_evaluations(
            settings=settings,
            artifact_root=root,
            case_ids=tuple(args.case),
            judge_model=args.judge_model,
        )
    await asyncio.to_thread(write_report, report, Path(args.output))
    _print_summary(report)
    print(f"Report: {args.output}")
    return 0 if report["summary"]["cases_passed"] == report["summary"]["cases_total"] else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Run agent capability evaluations")
    parser.add_argument(
        "--case",
        action="append",
        default=[],
        help="Run only the named case; repeat to select multiple cases.",
    )
    parser.add_argument(
        "--output",
        default="evals/results/latest.json",
        help="JSON report path.",
    )
    parser.add_argument(
        "--use-llm",
        action="store_true",
        help="Use the configured model during agent execution.",
    )
    parser.add_argument(
        "--judge-model",
        default=None,
        help="Optional LangChain model identifier for LLM-as-judge quality scoring.",
    )
    args = parser.parse_args()
    raise SystemExit(asyncio.run(_main(args)))


if __name__ == "__main__":
    main()
