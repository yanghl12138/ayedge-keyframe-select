from __future__ import annotations

import argparse
from pathlib import Path

from .input_adapter import ManifestAdapter
from .policy_runner import PolicySpec, iter_policy_rows, write_jsonl


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate aye-edge-video-v1 keyframe decisions")
    parser.add_argument("--manifest", type=Path, required=True, help="source frame manifest JSONL")
    parser.add_argument("--image-root", type=Path, required=True, help="root resolving manifest file_name paths")
    parser.add_argument("--dataset", choices=("imagenet_vid", "ua_detrac"), help="required for converter manifests")
    parser.add_argument("--split", help="required for converter manifests")
    parser.add_argument("--output", type=Path, required=True, help="decision JSONL output")
    parser.add_argument(
        "--policy",
        required=True,
        choices=("all_frames", "fixed_interval", "ssim", "ssim_frame2frame", "reducto_diffpeak"),
    )
    parser.add_argument("--value", type=float, help="interval or threshold; omitted only for all_frames")
    parser.add_argument("--run-id", help="stable experiment run identifier; deterministic default when omitted")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    spec = PolicySpec(family=args.policy, value=args.value)
    adapter = ManifestAdapter(args.manifest, args.image_root, dataset=args.dataset, split=args.split)
    write_jsonl(iter_policy_rows(adapter.iter_packets(), spec, run_id=args.run_id, seed=args.seed), args.output)


if __name__ == "__main__":
    main()
