"""CLI for one-pass frozen keyframe policy suite generation."""

from __future__ import annotations

import argparse
from pathlib import Path

from .policy_suite import load_suite_config, run_suite


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the frozen UA-DETRAC causal keyframe policy suite in one decode pass")
    parser.add_argument("--config", type=Path, required=True, help="frozen suite JSON config")
    parser.add_argument("--output-dir", type=Path, help="optional empty output directory override")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = load_suite_config(args.config)
    output_dir = run_suite(config, output_dir=args.output_dir)
    print(output_dir)


if __name__ == "__main__":
    main()
