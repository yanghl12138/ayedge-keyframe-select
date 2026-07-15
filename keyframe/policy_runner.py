"""Deterministic causal keyframe policies for `aye-edge-video-v1` manifests."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Literal

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from .input_adapter import FramePacket
from .keyframe_diff_peak import diffpeak_score


SCHEMA_VERSION = "aye-edge-video-v1"
SEED = 42
PolicyFamily = Literal["all_frames", "fixed_interval", "ssim", "reducto_diffpeak"]
FROZEN_INTERVALS = frozenset((2, 4, 8))
FROZEN_SIMILARITY_THRESHOLDS = frozenset((0.5, 0.6, 0.7))
FROZEN_DIFFPEAK_THRESHOLDS = frozenset((0.3, 0.5, 0.7))


@dataclass(frozen=True)
class PolicySpec:
    family: PolicyFamily
    value: float | None = None

    def __post_init__(self) -> None:
        if self.family == "all_frames":
            if self.value is not None:
                raise ValueError("all_frames does not accept a policy value")
            return
        if self.value is None:
            raise ValueError(f"{self.family} requires a policy value")
        if self.family == "fixed_interval":
            if not float(self.value).is_integer() or self.value < 1:
                raise ValueError("fixed_interval value must be a positive integer")
            if int(self.value) not in FROZEN_INTERVALS:
                raise ValueError(f"fixed_interval value must be one of {sorted(FROZEN_INTERVALS)}")
        elif self.family == "ssim" and self.value not in FROZEN_SIMILARITY_THRESHOLDS:
            raise ValueError(f"ssim threshold must be one of {sorted(FROZEN_SIMILARITY_THRESHOLDS)}")
        elif self.family == "reducto_diffpeak" and self.value not in FROZEN_DIFFPEAK_THRESHOLDS:
            raise ValueError(f"reducto_diffpeak threshold must be one of {sorted(FROZEN_DIFFPEAK_THRESHOLDS)}")

    @property
    def policy_id(self) -> str:
        if self.family == "all_frames":
            return "all_frames"
        if self.family == "fixed_interval":
            return f"fixed_interval_{int(self.value)}"
        return f"{self.family}_{self.value:g}"


def _canonical_sha256(value: dict[str, Any]) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_config_sha256(spec: PolicySpec, seed: int = SEED) -> str:
    return _canonical_sha256(
        {
            "schema_version": SCHEMA_VERSION,
            "policy_id": spec.policy_id,
            "policy_family": spec.family,
            "policy_value": spec.value,
            "seed": seed,
            "comparison_reference": "most_recently_selected",
            "diffpeak_score": "mean_absolute_grayscale_difference_divided_by_255",
        }
    )


def _ssim_score(reference_frame: np.ndarray, current_frame: np.ndarray) -> float:
    reference_gray = cv2.cvtColor(reference_frame, cv2.COLOR_BGR2GRAY)
    current_gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
    score = float(structural_similarity(reference_gray, current_gray, data_range=255))
    if not math.isfinite(score):
        raise ValueError("SSIM produced a non-finite score")
    return score


def _source_order(packet: FramePacket) -> tuple[str, str, str, int]:
    metadata = packet.metadata
    return (metadata.dataset, metadata.split, metadata.video_id, metadata.frame_index)


def _validate_packet(packet: FramePacket) -> None:
    metadata = packet.metadata
    if metadata.frame_index < 0:
        raise ValueError(f"negative frame_index for {metadata.video_id}")
    if not math.isfinite(metadata.timestamp_ms) or not math.isfinite(metadata.fps) or metadata.fps <= 0:
        raise ValueError(f"invalid timestamp/fps for {metadata.video_id}:{metadata.frame_id}")
    if packet.frame is None or packet.frame.size == 0:
        raise ValueError(f"empty decoded frame for {metadata.video_id}:{metadata.frame_id}")


def run_policy(
    packets: Iterable[FramePacket],
    spec: PolicySpec,
    *,
    run_id: str | None = None,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """Run a policy causally, emitting one normalized row for each source frame.

    An empty iterable represents an empty video collection and intentionally
    produces no decision rows. A video with frames must begin at index zero and
    remain contiguous, so an accidental partial manifest cannot change policy
    reference state silently.
    """
    config_sha256 = build_config_sha256(spec, seed)
    rows: list[dict[str, Any]] = []
    last_order: tuple[str, str, str, int] | None = None
    expected_frame_index: dict[tuple[str, str, str], int] = {}
    references: dict[tuple[str, str, str], np.ndarray] = {}
    manifest_sha256: str | None = None

    for packet in packets:
        _validate_packet(packet)
        metadata = packet.metadata
        order = _source_order(packet)
        video_key = order[:3]
        if last_order is not None and order <= last_order:
            raise ValueError("frame packets must be strictly ordered by dataset, split, video_id, frame_index")
        last_order = order
        expected = expected_frame_index.setdefault(video_key, 0)
        if metadata.frame_index != expected:
            raise ValueError(
                f"{video_key} must start at frame_index 0 and be contiguous; expected {expected}, "
                f"received {metadata.frame_index}"
            )
        expected_frame_index[video_key] = expected + 1
        if manifest_sha256 is None:
            manifest_sha256 = metadata.manifest_sha256
        elif metadata.manifest_sha256 != manifest_sha256:
            raise ValueError("all frame packets in one policy run must share manifest_sha256")

        score: float | None = None
        if metadata.frame_index == 0:
            selected = True
            reason = "first_frame"
            references[video_key] = packet.frame
        elif spec.family == "all_frames":
            selected = True
            reason = "all_frames"
        elif spec.family == "fixed_interval":
            interval = int(spec.value)
            selected = metadata.frame_index % interval == 0
            reason = "interval" if selected else "interval_skip"
        else:
            reference = references[video_key]
            score = _ssim_score(reference, packet.frame) if spec.family == "ssim" else diffpeak_score(reference, packet.frame)
            if spec.family == "ssim":
                selected = score < float(spec.value)
                reason = "similarity_below_threshold" if selected else "similarity_at_or_above_threshold"
            else:
                selected = score >= float(spec.value)
                reason = "difference_at_or_above_threshold" if selected else "difference_below_threshold"
            if selected:
                references[video_key] = packet.frame

        resolved_run_id = run_id or f"{spec.policy_id}-{metadata.manifest_sha256[:12]}-{config_sha256[:12]}"
        rows.append(
            {
                "schema_version": SCHEMA_VERSION,
                "run_id": resolved_run_id,
                "dataset": metadata.dataset,
                "split": metadata.split,
                "video_id": metadata.video_id,
                "frame_id": metadata.frame_id,
                "image_id": metadata.image_id,
                "frame_index": metadata.frame_index,
                "timestamp_ms": metadata.timestamp_ms,
                "policy_id": spec.policy_id,
                "policy_family": spec.family,
                "policy_value": spec.value,
                "score": score,
                "selected": selected,
                "reason": reason,
                "manifest_sha256": metadata.manifest_sha256,
                "config_sha256": config_sha256,
                "seed": seed,
                "input_file_name": metadata.file_name,
                "input_source_path": metadata.source_path,
                "input_fps": metadata.fps,
            }
        )
    return rows


def write_jsonl(rows: Iterable[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, allow_nan=False, separators=(",", ":")))
            handle.write("\n")
    temporary_path.replace(output_path)
