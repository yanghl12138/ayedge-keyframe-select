"""Deterministic causal keyframe policies for `aye-edge-video-v1` manifests."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Iterator, Literal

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


def _validate_packet(packet: FramePacket) -> None:
    metadata = packet.metadata
    if metadata.frame_index < 0:
        raise ValueError(f"negative frame_index for {metadata.video_id}")
    if not math.isfinite(metadata.timestamp_ms) or not math.isfinite(metadata.fps) or metadata.fps <= 0:
        raise ValueError(f"invalid timestamp/fps for {metadata.video_id}:{metadata.frame_id}")
    if packet.frame is None or packet.frame.size == 0:
        raise ValueError(f"empty decoded frame for {metadata.video_id}:{metadata.frame_id}")


class PacketStreamValidator:
    """Validate a streaming manifest without retaining decoded source frames."""

    def __init__(self) -> None:
        self._current_video_key: tuple[str, str, str] | None = None
        self._expected_frame_index = 0
        self._closed_video_keys: set[tuple[str, str, str]] = set()
        self._seen_image_ids: set[int] = set()
        self._manifest_sha256: str | None = None

    def validate(self, packet: FramePacket) -> bool:
        """Validate a packet and return whether it starts a new video."""
        _validate_packet(packet)
        metadata = packet.metadata
        video_key = (metadata.dataset, metadata.split, metadata.video_id)
        if not isinstance(metadata.image_id, int) or isinstance(metadata.image_id, bool):
            raise ValueError(f"image_id must be an integer for {metadata.video_id}:{metadata.frame_id}")
        if metadata.image_id in self._seen_image_ids:
            raise ValueError(f"duplicate image_id {metadata.image_id}")
        self._seen_image_ids.add(metadata.image_id)

        is_new_video = video_key != self._current_video_key
        if is_new_video:
            if video_key in self._closed_video_keys:
                raise ValueError(f"video_id {metadata.video_id!r} is not one contiguous block")
            if self._current_video_key is not None:
                self._closed_video_keys.add(self._current_video_key)
            self._current_video_key = video_key
            self._expected_frame_index = 0
        if metadata.frame_index != self._expected_frame_index:
            raise ValueError(
                f"{video_key} must start at frame_index 0 and be contiguous; expected {self._expected_frame_index}, "
                f"received {metadata.frame_index}"
            )
        self._expected_frame_index += 1

        if self._manifest_sha256 is None:
            self._manifest_sha256 = metadata.manifest_sha256
        elif metadata.manifest_sha256 != self._manifest_sha256:
            raise ValueError("all frame packets in one policy run must share manifest_sha256")
        return is_new_video


class PolicyDecisionState:
    """Independent causal state for one policy in a decoded frame stream."""

    def __init__(self, spec: PolicySpec, *, seed: int) -> None:
        self.spec = spec
        self.seed = seed
        self.config_sha256 = build_config_sha256(spec, seed)
        self.selected_reference: np.ndarray | None = None

    @property
    def retains_image_reference(self) -> bool:
        return self.spec.family in ("ssim", "reducto_diffpeak")

    def begin_video(self) -> None:
        self.selected_reference = None

    def decide(self, packet: FramePacket) -> tuple[bool, str, float | None]:
        metadata = packet.metadata
        score: float | None = None
        if metadata.frame_index == 0:
            selected = True
            reason = "first_frame"
        elif self.spec.family == "all_frames":
            selected = True
            reason = "all_frames"
        elif self.spec.family == "fixed_interval":
            interval = int(self.spec.value)
            selected = metadata.frame_index % interval == 0
            reason = "interval" if selected else "interval_skip"
        else:
            if self.selected_reference is None:
                raise AssertionError("contiguous video validation must establish a selected reference")
            if self.spec.family == "ssim":
                score = _ssim_score(self.selected_reference, packet.frame)
                selected = score < float(self.spec.value)
                reason = "similarity_below_threshold" if selected else "similarity_at_or_above_threshold"
            else:
                score = diffpeak_score(self.selected_reference, packet.frame)
                selected = score >= float(self.spec.value)
                reason = "difference_at_or_above_threshold" if selected else "difference_below_threshold"

        if self.retains_image_reference and selected:
            self.selected_reference = packet.frame
        return selected, reason, score

    def row(self, packet: FramePacket, selected: bool, reason: str, score: float | None, *, run_id: str | None) -> dict[str, Any]:
        metadata = packet.metadata
        resolved_run_id = run_id or f"{self.spec.policy_id}-{metadata.manifest_sha256[:12]}-{self.config_sha256[:12]}"
        return {
            "schema_version": SCHEMA_VERSION,
            "run_id": resolved_run_id,
            "dataset": metadata.dataset,
            "split": metadata.split,
            "video_id": metadata.video_id,
            "frame_id": metadata.frame_id,
            "image_id": metadata.image_id,
            "frame_index": metadata.frame_index,
            "timestamp_ms": metadata.timestamp_ms,
            "policy_id": self.spec.policy_id,
            "policy_family": self.spec.family,
            "policy_value": self.spec.value,
            "score": score,
            "selected": selected,
            "reason": reason,
            "manifest_sha256": metadata.manifest_sha256,
            "config_sha256": self.config_sha256,
            "seed": self.seed,
            "input_file_name": metadata.file_name,
            "input_source_path": metadata.source_path,
            "input_fps": metadata.fps,
        }


def iter_policy_rows(
    packets: Iterable[FramePacket],
    spec: PolicySpec,
    *,
    run_id: str | None = None,
    seed: int = SEED,
) -> Iterator[dict[str, Any]]:
    """Run a policy causally, emitting one normalized row for each source frame.

    An empty iterable represents an empty video collection and intentionally
    produces no decision rows. A video with frames must begin at index zero and
    remain contiguous, so an accidental partial manifest cannot change policy
    reference state silently.
    """
    validator = PacketStreamValidator()
    state = PolicyDecisionState(spec, seed=seed)

    for packet in packets:
        if validator.validate(packet):
            state.begin_video()
        selected, reason, score = state.decide(packet)
        yield state.row(packet, selected, reason, score, run_id=run_id)


def run_policy(
    packets: Iterable[FramePacket],
    spec: PolicySpec,
    *,
    run_id: str | None = None,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """Materialize policy rows for small tests and legacy callers."""
    return list(iter_policy_rows(packets, spec, run_id=run_id, seed=seed))


def write_jsonl(rows: Iterable[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, allow_nan=False, separators=(",", ":")))
            handle.write("\n")
    temporary_path.replace(output_path)
