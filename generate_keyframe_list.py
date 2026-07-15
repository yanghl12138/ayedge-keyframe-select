"""Convert legacy selected-frame parquet outputs into detector filename lists."""

from __future__ import annotations

import argparse
from pathlib import Path

import orjson
import polars as pl


def _frame_id_column(frame: pl.LazyFrame) -> str:
    columns = frame.collect_schema().names()
    for candidate in ("frame_id", "frame", "idx"):
        if candidate in columns:
            return candidate
    raise ValueError("keyframe table must contain frame_id, frame, or idx")


def write_selected_frame_lists(
    source_path: Path,
    output_dir: Path,
    thresholds: list[float],
) -> dict[float, int]:
    frame = pl.scan_parquet(source_path).filter(pl.col("keyframe") == True)
    frame_id = _frame_id_column(frame)
    output_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[float, int] = {}
    for threshold in thresholds:
        selected = frame.filter(pl.col("threshold") == threshold).select(frame_id, "video").collect()
        filenames = [f"{video}_{int(index):04}.jpg" for index, video in selected.iter_rows()]
        (output_dir / f"threshold_{threshold:.2f}.json").write_bytes(orjson.dumps(filenames))
        counts[threshold] = len(filenames)
    return counts


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate legacy selected-frame filename lists")
    parser.add_argument("--ssim", type=Path, default=Path("results_200/ssimthreshold/ssimthreshold.parquet"))
    parser.add_argument("--diffpeak", type=Path, default=Path("results_200/diffpeak/diffpeak.parquet"))
    parser.add_argument("--output-root", type=Path, default=Path("keyframe_list_200"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    ssim_counts = write_selected_frame_lists(args.ssim, args.output_root / "ssim", [0.5, 0.6, 0.7])
    diffpeak_counts = write_selected_frame_lists(args.diffpeak, args.output_root / "dp", [0.3, 0.5, 0.7])
    for name, counts in (("ssim", ssim_counts), ("diffpeak", diffpeak_counts)):
        for threshold, count in counts.items():
            print(f"{name} threshold={threshold:.2f} selected={count}")


if __name__ == "__main__":
    main()
