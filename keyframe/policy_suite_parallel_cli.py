"""CLI for deterministic complete-video parallel frozen policy suites."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .policy_suite import load_suite_config
from .policy_suite_parallel import inspect_parallel_suite_resume_plan, run_parallel_suite


def positive_finite_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be finite and positive") from exc
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return parsed


def non_negative_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a non-negative integer") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return parsed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a frozen keyframe policy suite with complete-video parallel workers")
    parser.add_argument("--config", type=Path, required=True, help="frozen parallel suite JSON config")
    parser.add_argument("--output-dir", type=Path, help="optional empty output directory override")
    parser.add_argument(
        "--workers",
        type=int,
        help="must match the frozen target config normally; resume workers may differ from target config and source shard count",
    )
    parser.add_argument("--runtime-image-root", type=Path, help="optional physical image root used only for decoding")
    parser.add_argument("--resume-source-staging-dir", type=Path, help="optional source parallel staging directory")
    parser.add_argument("--resume-source-config", type=Path, help="optional source suite config")
    parser.add_argument("--resume-source-git-commit", help="optional source Git commit")
    parser.add_argument(
        "--inspect-resume-plan",
        action="store_true",
        help="validate and print the resume plan without decoding images or creating outputs",
    )
    parser.add_argument(
        "--expected-resume-videos",
        type=non_negative_int,
        help="optional exact reused-video assertion for resume-plan inspection",
    )
    parser.add_argument(
        "--expected-resume-rows",
        type=non_negative_int,
        help="optional exact reused-row assertion for resume-plan inspection",
    )
    parser.add_argument(
        "--progress-log-seconds",
        type=positive_finite_float,
        default=30.0,
        help="positive finite completed-video progress log interval in seconds",
    )
    args = parser.parse_args(argv)
    expected_totals = (args.expected_resume_videos is not None, args.expected_resume_rows is not None)
    if any(expected_totals) and not all(expected_totals):
        parser.error("--expected-resume-videos and --expected-resume-rows must be provided together")
    if any(expected_totals) and not args.inspect_resume_plan:
        parser.error("expected resume totals require --inspect-resume-plan")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = load_suite_config(args.config)
    if args.inspect_resume_plan:
        plan = inspect_parallel_suite_resume_plan(
            config,
            worker_count=args.workers,
            resume_source_staging_dir=args.resume_source_staging_dir,
            resume_source_config=args.resume_source_config,
            resume_source_git_commit=args.resume_source_git_commit,
        )
        actual_videos = plan["total_reused_video_count"]
        actual_rows = plan["total_reused_row_count"]
        if args.expected_resume_videos is not None and (
            actual_videos != args.expected_resume_videos or actual_rows != args.expected_resume_rows
        ):
            raise SystemExit(
                "resume plan totals mismatch: "
                f"expected videos={args.expected_resume_videos} rows={args.expected_resume_rows}, "
                f"found videos={actual_videos} rows={actual_rows}"
            )
        print(json.dumps(plan, sort_keys=True, separators=(",", ":")))
        return
    output_dir = run_parallel_suite(
        config,
        output_dir=args.output_dir,
        worker_count=args.workers,
        progress_log_seconds=args.progress_log_seconds,
        runtime_image_root=args.runtime_image_root,
        resume_source_staging_dir=args.resume_source_staging_dir,
        resume_source_config=args.resume_source_config,
        resume_source_git_commit=args.resume_source_git_commit,
    )
    print(output_dir)


if __name__ == "__main__":
    main()
