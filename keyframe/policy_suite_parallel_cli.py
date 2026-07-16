"""CLI for deterministic complete-video parallel frozen policy suites."""

from __future__ import annotations

import argparse
from pathlib import Path

from .policy_suite import load_suite_config
from .policy_suite_parallel import run_parallel_suite


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a frozen keyframe policy suite with complete-video parallel workers")
    parser.add_argument("--config", type=Path, required=True, help="frozen parallel suite JSON config")
    parser.add_argument("--output-dir", type=Path, help="optional empty output directory override")
    parser.add_argument("--workers", type=int, help="must match parallel_workers in the frozen config")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = load_suite_config(args.config)
    output_dir = run_parallel_suite(config, output_dir=args.output_dir, worker_count=args.workers)
    print(output_dir)


if __name__ == "__main__":
    main()
