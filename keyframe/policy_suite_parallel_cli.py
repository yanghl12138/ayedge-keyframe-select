"""CLI for deterministic complete-video parallel frozen policy suites."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from .policy_suite import load_suite_config
from .policy_suite_parallel import run_parallel_suite


def positive_finite_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be finite and positive") from exc
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return parsed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a frozen keyframe policy suite with complete-video parallel workers")
    parser.add_argument("--config", type=Path, required=True, help="frozen parallel suite JSON config")
    parser.add_argument("--output-dir", type=Path, help="optional empty output directory override")
    parser.add_argument("--workers", type=int, help="must match parallel_workers in the frozen config")
    parser.add_argument("--runtime-image-root", type=Path, help="optional physical image root used only for decoding")
    parser.add_argument("--resume-source-staging-dir", type=Path, help="optional source parallel staging directory")
    parser.add_argument("--resume-source-config", type=Path, help="optional source suite config")
    parser.add_argument("--resume-source-git-commit", help="optional source Git commit")
    parser.add_argument(
        "--progress-log-seconds",
        type=positive_finite_float,
        default=30.0,
        help="positive finite completed-video progress log interval in seconds",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = load_suite_config(args.config)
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
