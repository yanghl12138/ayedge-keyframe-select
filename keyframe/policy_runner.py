"""Deterministic keyframe policies for `aye-edge-video-v1` manifests."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Iterator, Literal, Sequence

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from .input_adapter import FramePacket
from .keyframe_diff_peak import legacy_diffpeak_keyframe_mask


SCHEMA_VERSION = "aye-edge-video-v1"
SEED = 42
PolicyFamily = Literal["all_frames", "fixed_interval", "ssim", "ssim_frame2frame", "reducto_diffpeak"]
FROZEN_INTERVALS = frozenset((2, 4, 8))
FROZEN_SIMILARITY_THRESHOLDS = frozenset((0.5, 0.6, 0.7))
FROZEN_DIFFPEAK_THRESHOLDS = frozenset((0.3, 0.5, 0.7))
WHOLE_VIDEO_POLICY_FAMILIES = frozenset(("reducto_diffpeak",))
SSIM_FRAME2FRAME_POLICY_SCHEMA_VERSION = "aye-edge-ssim-frame2frame-policy-v1"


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
        elif self.family in ("ssim", "ssim_frame2frame") and self.value not in FROZEN_SIMILARITY_THRESHOLDS:
            raise ValueError(
                f"{self.family} threshold must be one of {sorted(FROZEN_SIMILARITY_THRESHOLDS)}"
            )
        elif self.family == "reducto_diffpeak" and self.value not in FROZEN_DIFFPEAK_THRESHOLDS:
            raise ValueError(f"reducto_diffpeak threshold must be one of {sorted(FROZEN_DIFFPEAK_THRESHOLDS)}")
        elif self.family not in ("fixed_interval", "ssim", "ssim_frame2frame", "reducto_diffpeak"):
            raise ValueError(f"unknown policy family: {self.family}")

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
    config = {
        "schema_version": SCHEMA_VERSION,
        "policy_id": spec.policy_id,
        "policy_family": spec.family,
        "policy_value": spec.value,
        "seed": seed,
        "comparison_reference": "most_recently_selected",
        "diffpeak_score": "mean_absolute_grayscale_difference_divided_by_255",
    }
    if spec.family == "reducto_diffpeak":
        config.update(
            {
                "comparison_reference": "fixed_first_frame_per_video",
                "diffpeak_score": "cv2.countNonZero(cv2.subtract(current_blurred_gray, first_blurred_gray))",
                "grayscale": "cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)",
                "blur": "cv2.GaussianBlur(gray, (9, 9), 0.0)",
                "baseline": "peakutils.baseline(y, 2)",
                "peak_detector": "peakutils.indexes(y - base, threshold, min_dist=1, thres_abs=False)",
                "first_frame_selected": True,
                "execution": "offline_complete_video",
            }
        )
    elif spec.family == "ssim_frame2frame":
        config.update(
            {
                "policy_semantics_schema_version": SSIM_FRAME2FRAME_POLICY_SCHEMA_VERSION,
                "comparison_reference": "previous_source_frame",
                "reference_update": "every_source_frame",
            }
        )
    return _canonical_sha256(config)


def policy_algorithm_metadata(spec: PolicySpec) -> dict[str, Any]:
    if spec.family == "all_frames":
        return {
            "selection_scope": "per_frame",
            "algorithm": "select every source frame",
            "first_frame_selected": True,
        }
    if spec.family == "fixed_interval":
        return {
            "selection_scope": "per_frame",
            "algorithm": "select frame_index divisible by fixed interval",
            "first_frame_selected": True,
        }
    if spec.family == "ssim":
        return {
            "selection_scope": "streaming_causal",
            "reference": "most_recently_selected_keyframe",
            "algorithm": "cv2 grayscale SSIM below threshold",
            "first_frame_selected": True,
        }
    if spec.family == "ssim_frame2frame":
        return {
            "policy_semantics_schema_version": SSIM_FRAME2FRAME_POLICY_SCHEMA_VERSION,
            "selection_scope": "streaming_causal",
            "reference": "previous_source_frame",
            "reference_update": "every_source_frame",
            "algorithm": "cv2 grayscale SSIM below threshold",
            "first_frame_selected": True,
        }
    if spec.family == "reducto_diffpeak":
        return {
            "selection_scope": "whole_video",
            "reference": "fixed_first_frame_per_video",
            "grayscale": "cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)",
            "blur": "cv2.GaussianBlur(gray, (9, 9), 0.0)",
            "difference_curve": "cv2.countNonZero(cv2.subtract(current_blurred_gray, first_blurred_gray))",
            "baseline": "peakutils.baseline(y, 2)",
            "peak_detector": "peakutils.indexes(y - base, threshold, min_dist=1, thres_abs=False)",
            "threshold_semantics": "PeakUtils relative normalized threshold",
            "first_frame_selected": True,
        }
    raise ValueError(f"unknown policy family: {spec.family}")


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
    """Independent streaming state for policies that do not need whole-video context."""

    def __init__(self, spec: PolicySpec, *, seed: int) -> None:
        self.spec = spec
        self.seed = seed
        self.config_sha256 = build_config_sha256(spec, seed)
        self.selected_reference: np.ndarray | None = None
        self.previous_source_reference: np.ndarray | None = None

    @property
    def retains_image_reference(self) -> bool:
        return self.spec.family in ("ssim", "ssim_frame2frame")

    @property
    def image_reference(self) -> np.ndarray | None:
        if self.spec.family == "ssim_frame2frame":
            return self.previous_source_reference
        return self.selected_reference

    def begin_video(self) -> None:
        self.selected_reference = None
        self.previous_source_reference = None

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
        elif self.spec.family == "reducto_diffpeak":
            raise RuntimeError("reducto_diffpeak requires complete-video processing")
        elif self.spec.family == "ssim":
            if self.selected_reference is None:
                raise AssertionError("contiguous video validation must establish a selected reference")
            score = _ssim_score(self.selected_reference, packet.frame)
            selected = score < float(self.spec.value)
            reason = "similarity_below_threshold" if selected else "similarity_at_or_above_threshold"
        elif self.spec.family == "ssim_frame2frame":
            if self.previous_source_reference is None:
                raise AssertionError("contiguous video validation must establish a previous source-frame reference")
            score = _ssim_score(self.previous_source_reference, packet.frame)
            selected = score < float(self.spec.value)
            reason = "similarity_below_threshold" if selected else "similarity_at_or_above_threshold"
        else:
            raise AssertionError(f"unsupported streaming policy family: {self.spec.family}")

        if self.spec.family == "ssim" and selected:
            self.selected_reference = packet.frame
        elif self.spec.family == "ssim_frame2frame":
            self.previous_source_reference = packet.frame
        return selected, reason, score

    def row(self, packet: FramePacket, selected: bool, reason: str, score: float | None, *, run_id: str | None) -> dict[str, Any]:
        metadata = packet.metadata
        resolved_run_id = run_id or f"{self.spec.policy_id}-{metadata.manifest_sha256[:12]}-{self.config_sha256[:12]}"
        row = {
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
        if self.spec.family == "ssim_frame2frame":
            row.update(
                {
                    "policy_semantics_schema_version": SSIM_FRAME2FRAME_POLICY_SCHEMA_VERSION,
                    "comparison_reference": "previous_source_frame",
                    "reference_update": "every_source_frame",
                }
            )
        return row


def iter_complete_video_policy_rows(
    video_packets: Sequence[FramePacket],
    spec: PolicySpec,
    *,
    run_id: str | None = None,
    seed: int = SEED,
) -> Iterator[dict[str, Any]]:
    """Emit one policy's rows for a single already-validated complete video."""
    state = PolicyDecisionState(spec, seed=seed)
    if spec.family == "reducto_diffpeak":
        scores, selected_mask = legacy_diffpeak_keyframe_mask((packet.frame for packet in video_packets), float(spec.value))
        for frame_offset, (packet, score, selected) in enumerate(zip(video_packets, scores, selected_mask, strict=True)):
            if frame_offset == 0:
                reason = "first_frame"
            elif selected:
                reason = "whole_video_peakutils_peak"
            else:
                reason = "whole_video_peakutils_non_peak"
            yield state.row(packet, bool(selected), reason, float(score), run_id=run_id)
        return

    state.begin_video()
    for packet in video_packets:
        selected, reason, score = state.decide(packet)
        yield state.row(packet, selected, reason, score, run_id=run_id)


def iter_policy_row_batches_by_video(
    packets: Iterable[FramePacket],
    specs: Sequence[PolicySpec],
    *,
    seed: int = SEED,
) -> Iterator[tuple[dict[str, Any], ...]]:
    """Validate packets, batch each complete video, then emit rows in source order."""
    validator = PacketStreamValidator()
    video_packets: list[FramePacket] = []

    def flush_video() -> Iterator[tuple[dict[str, Any], ...]]:
        per_policy_rows = [
            list(iter_complete_video_policy_rows(video_packets, spec, run_id=None, seed=seed))
            for spec in specs
        ]
        for row_batch in zip(*per_policy_rows, strict=True):
            yield row_batch

    for packet in packets:
        starts_new_video = validator.validate(packet)
        if starts_new_video and video_packets:
            yield from flush_video()
            video_packets = []
        video_packets.append(packet)

    if video_packets:
        yield from flush_video()


def iter_policy_rows(
    packets: Iterable[FramePacket],
    spec: PolicySpec,
    *,
    run_id: str | None = None,
    seed: int = SEED,
) -> Iterator[dict[str, Any]]:
    """Run a policy, emitting one normalized row for each source frame.

    An empty iterable represents an empty video collection and intentionally
    produces no decision rows. A video with frames must begin at index zero and
    remain contiguous. Whole-video policies, currently DiffPeak, are finalized
    only after the complete video has been collected.
    """
    if run_id is None:
        for row_batch in iter_policy_row_batches_by_video(packets, (spec,), seed=seed):
            yield row_batch[0]
        return

    validator = PacketStreamValidator()
    video_packets: list[FramePacket] = []
    for packet in packets:
        starts_new_video = validator.validate(packet)
        if starts_new_video and video_packets:
            yield from iter_complete_video_policy_rows(video_packets, spec, run_id=run_id, seed=seed)
            video_packets = []
        video_packets.append(packet)
    if video_packets:
        yield from iter_complete_video_policy_rows(video_packets, spec, run_id=run_id, seed=seed)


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
