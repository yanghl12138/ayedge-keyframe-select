"""Deterministic complete-video parallel runner for frozen policy suites."""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
import ctypes
import errno
import hashlib
import json
import logging
import math
import multiprocessing
import os
from pathlib import Path
import re
import shutil
import string
import sys
import time
from typing import Any, Iterable, Iterator
from uuid import uuid4

import cv2

from .input_adapter import FrameMetadata, FramePacket, ManifestAdapter, sha256_file
from .policy_runner import SCHEMA_VERSION, PolicyDecisionState, PolicySpec, iter_complete_video_policy_rows
from .policy_suite import (
    SUITE_SCHEMA_VERSION,
    PolicyOutputStats,
    SuiteConfig,
    _flush_and_close,
    _summary,
    _write_json_line,
    capture_launch_git_provenance,
    load_suite_config,
)


LOGGER = logging.getLogger(__name__)
_PROGRESS_HANDLER_MARKER = "_aye_edge_policy_suite_progress_handler"
_PROGRESS_LOG_FORMAT = "%(asctime)s - %(message)s"
_PROGRESS_DATE_FORMAT = "%Y-%m-%d %H:%M:%S%z"
RESUME_PLAN_SCHEMA_VERSION = "aye-edge-parallel-resume-plan-v1"


@dataclass(frozen=True)
class VideoSpan:
    """One complete, contiguous video block in zero-based manifest-line space."""

    dataset: str
    split: str
    video_id: str
    start_line: int
    stop_line: int

    @property
    def frame_count(self) -> int:
        return self.stop_line - self.start_line


@dataclass(frozen=True)
class VideoShard:
    index: int
    spans: tuple[VideoSpan, ...]

    @property
    def start_line(self) -> int:
        return self.spans[0].start_line

    @property
    def stop_line(self) -> int:
        return self.spans[-1].stop_line

    @property
    def frame_count(self) -> int:
        return sum(span.frame_count for span in self.spans)


@dataclass(frozen=True)
class ResumeSource:
    staging_dir: Path
    config: SuiteConfig
    git_commit: str


@dataclass(frozen=True)
class ShardTask:
    config: SuiteConfig
    shard: VideoShard
    shard_root: Path
    launch_git_commit: str
    runtime_image_root: Path
    completed_video_counter: Any | None = None
    resume: "_ShardResumePlan | None" = None
    resume_source: ResumeSource | None = None


@dataclass(frozen=True)
class ShardResult:
    index: int
    output_dir: Path


@dataclass(frozen=True)
class _SourcePolicyValidation:
    spec: PolicySpec
    source_file: Path
    source_file_size: int
    source_file_sha256: str
    valid_row_count: int
    complete_video_count: int
    boundary_byte_offsets: tuple[int, ...]
    boundary_selected_counts: tuple[int, ...]
    boundary_run_ids: tuple[str | None, ...]


@dataclass(frozen=True)
class _PolicyResumePrefix:
    policy_id: str
    source_file: Path
    source_file_size: int
    source_file_sha256: str
    source_valid_row_count: int
    source_complete_video_count: int
    copied_prefix_bytes: int
    copied_prefix_sha256: str
    row_count: int
    selected_count: int
    run_id: str | None


@dataclass(frozen=True)
class _ShardResumePlan:
    shard_index: int
    source_directory_kind: str
    source_directory: Path | None
    reused_video_count: int
    reused_row_count: int
    boundary_source_line: int
    boundary_video_id: str | None
    policies: tuple[_PolicyResumePrefix, ...]


@dataclass(frozen=True)
class _ResumePlan:
    source: ResumeSource
    shards: tuple[_ShardResumePlan, ...]


@dataclass(frozen=True)
class _PreparedParallelSuite:
    adapter: ManifestAdapter
    source_row_count: int
    source_video_count: int
    shards: tuple[VideoShard, ...]
    resume_plan: _ResumePlan | None


def _validate_manifest_layout(adapter: ManifestAdapter) -> tuple[VideoSpan, ...]:
    """Validate complete-video layout without decoding source images."""
    spans: list[VideoSpan] = []
    current_key: tuple[str, str, str] | None = None
    current_start_line = 0
    expected_frame_index = 0
    closed_keys: set[tuple[str, str, str]] = set()
    seen_image_ids: set[int] = set()
    row_count = 0

    for line_index, metadata in enumerate(adapter.iter_metadata()):
        row_count += 1
        key = (metadata.dataset, metadata.split, metadata.video_id)
        if metadata.image_id in seen_image_ids:
            raise ValueError(f"duplicate image_id {metadata.image_id}")
        seen_image_ids.add(metadata.image_id)
        if key != current_key:
            if current_key is not None:
                closed_keys.add(current_key)
                spans.append(
                    VideoSpan(
                        dataset=current_key[0],
                        split=current_key[1],
                        video_id=current_key[2],
                        start_line=current_start_line,
                        stop_line=line_index,
                    )
                )
            if key in closed_keys:
                raise ValueError(f"video_id {metadata.video_id!r} is not one contiguous block")
            current_key = key
            current_start_line = line_index
            expected_frame_index = 0
        if metadata.frame_index != expected_frame_index:
            raise ValueError(
                f"{key} must start at frame_index 0 and be contiguous; expected {expected_frame_index}, "
                f"received {metadata.frame_index}"
            )
        expected_frame_index += 1

    if current_key is not None:
        spans.append(
            VideoSpan(
                dataset=current_key[0],
                split=current_key[1],
                video_id=current_key[2],
                start_line=current_start_line,
                stop_line=row_count,
            )
        )
    return tuple(spans)


def partition_video_spans(spans: Iterable[VideoSpan], worker_count: int) -> tuple[VideoShard, ...]:
    """Split contiguous videos at deterministic nearest cumulative-frame targets."""
    ordered = tuple(spans)
    if worker_count < 1:
        raise ValueError("worker_count must be positive")
    if len(ordered) < worker_count:
        raise ValueError(f"cannot create {worker_count} non-empty video shards from {len(ordered)} videos")
    if not ordered:
        raise ValueError("cannot partition an empty manifest")
    for prior, current in zip(ordered, ordered[1:], strict=False):
        if prior.stop_line != current.start_line:
            raise ValueError("video spans must provide exact contiguous source coverage")
    cumulative = [0]
    for span in ordered:
        cumulative.append(cumulative[-1] + span.frame_count)
    total_frames = cumulative[-1]
    shards: list[VideoShard] = []
    start = 0
    for shard_index in range(worker_count):
        remaining_shards = worker_count - shard_index - 1
        if remaining_shards == 0:
            stop = len(ordered)
        else:
            max_stop = len(ordered) - remaining_shards
            target = total_frames * (shard_index + 1) / worker_count
            stop = start + 1
            while stop < max_stop:
                current_distance = abs(cumulative[stop] - target)
                next_distance = abs(cumulative[stop + 1] - target)
                if next_distance > current_distance:
                    break
                stop += 1
        shards.append(VideoShard(index=shard_index, spans=ordered[start:stop]))
        start = stop
    if start != len(ordered):
        raise AssertionError("frame-balanced partition did not consume every video")
    return tuple(shards)


def _cap_worker_threads() -> None:
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)


def _write_json(path: Path, value: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, sort_keys=True, allow_nan=False, separators=(",", ":"))
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _sha256_file_prefix(path: Path, byte_count: int) -> str:
    if byte_count < 0:
        raise ValueError("prefix byte count must be non-negative")
    digest = hashlib.sha256()
    remaining = byte_count
    with path.open("rb") as handle:
        while remaining:
            chunk = handle.read(min(1024 * 1024, remaining))
            if not chunk:
                raise ValueError(f"source prefix is shorter than declared: {path}")
            digest.update(chunk)
            remaining -= len(chunk)
    return digest.hexdigest()


def _copy_file_prefix(source: Path, target: Path, byte_count: int) -> str:
    if byte_count < 0:
        raise ValueError("prefix byte count must be non-negative")
    digest = hashlib.sha256()
    remaining = byte_count
    with source.open("rb") as source_handle, target.open("wb") as target_handle:
        while remaining:
            chunk = source_handle.read(min(1024 * 1024, remaining))
            if not chunk:
                raise ValueError(f"source prefix is shorter than declared: {source}")
            target_handle.write(chunk)
            digest.update(chunk)
            remaining -= len(chunk)
        target_handle.flush()
        os.fsync(target_handle.fileno())
    return digest.hexdigest()


def _validate_resume_git_commit(git_commit: str) -> str:
    if (
        not isinstance(git_commit, str)
        or len(git_commit) != 40
        or any(character not in string.hexdigits for character in git_commit)
        or git_commit != git_commit.lower()
    ):
        raise ValueError("resume source Git commit must be a lowercase 40-character commit")
    return git_commit


def _resume_execution_identity(config: SuiteConfig) -> dict[str, Any]:
    return {
        "dataset": config.dataset,
        "split": config.split,
        "seed": config.seed,
        "policies": tuple((spec.family, spec.value) for spec in config.policies),
        "expected_manifest_sha256": config.expected_manifest_sha256,
        "expected_row_count": config.expected_row_count,
        "expected_video_count": config.expected_video_count,
    }


def _resolve_resume_source(
    resume_source_staging_dir: Path | None,
    resume_source_config: Path | None,
    resume_source_git_commit: str | None,
) -> ResumeSource | None:
    provided = (
        resume_source_staging_dir is not None,
        resume_source_config is not None,
        resume_source_git_commit is not None,
    )
    if any(provided) and not all(provided):
        raise ValueError("resume source staging dir, config, and Git commit must be provided together")
    if not any(provided):
        return None
    assert resume_source_staging_dir is not None
    assert resume_source_config is not None
    assert resume_source_git_commit is not None
    return ResumeSource(
        staging_dir=resume_source_staging_dir.resolve(),
        config=load_suite_config(resume_source_config),
        git_commit=_validate_resume_git_commit(resume_source_git_commit),
    )


def _validate_resume_config_identity(target: SuiteConfig, source: ResumeSource) -> None:
    target_identity = _resume_execution_identity(target)
    source_identity = _resume_execution_identity(source.config)
    for name, target_value in target_identity.items():
        source_value = source_identity[name]
        if source_value != target_value:
            raise ValueError(
                "resume source config identity mismatch for "
                f"{name}: expected {target_value!r}, received {source_value!r}"
            )


_COMPLETE_SHARD_RE = re.compile(r"^shard-(\d{2})$")
_PARTIAL_SHARD_RE = re.compile(r"^\.shard-(\d{2})\.staging-[0-9A-Za-z]+$")


def _discover_resume_source_shards(
    source: ResumeSource,
    shards: tuple[VideoShard, ...],
) -> dict[int, tuple[str, Path | None]]:
    if not source.staging_dir.is_dir():
        raise ValueError(f"resume source staging dir is not a directory: {source.staging_dir}")
    root_entries = {path.name for path in source.staging_dir.iterdir()}
    if root_entries != {"shards"}:
        raise ValueError(f"resume source staging dir has foreign artifacts: {sorted(root_entries)}")
    source_shard_root = source.staging_dir / "shards"
    if not source_shard_root.is_dir():
        raise ValueError(f"resume source shard root is not a directory: {source_shard_root}")

    expected_indices = set(range(len(shards)))
    complete_dirs: dict[int, Path] = {}
    partial_dirs: dict[int, list[Path]] = {index: [] for index in expected_indices}
    for path in source_shard_root.iterdir():
        if not path.is_dir():
            raise ValueError(f"resume source shard root has foreign file: {path}")
        complete_match = _COMPLETE_SHARD_RE.fullmatch(path.name)
        partial_match = _PARTIAL_SHARD_RE.fullmatch(path.name)
        if complete_match is not None:
            index = int(complete_match.group(1))
            if index not in expected_indices:
                raise ValueError(f"resume source contains out-of-range shard: {path}")
            if index in complete_dirs:
                raise ValueError(f"resume source contains duplicate complete shard {index}")
            complete_dirs[index] = path
            continue
        if partial_match is not None:
            index = int(partial_match.group(1))
            if index not in expected_indices:
                raise ValueError(f"resume source contains out-of-range shard: {path}")
            partial_dirs[index].append(path)
            continue
        raise ValueError(f"resume source shard root has foreign artifact: {path}")

    discovered: dict[int, tuple[str, Path | None]] = {}
    for index in sorted(expected_indices):
        has_complete = index in complete_dirs
        partial_count = len(partial_dirs[index])
        if has_complete and partial_count:
            raise ValueError(f"resume source shard {index} has both complete and partial artifacts")
        if partial_count > 1:
            raise ValueError(f"resume source shard {index} has ambiguous partial artifacts")
        if has_complete:
            discovered[index] = ("complete_shard", complete_dirs[index])
        elif partial_count == 1:
            discovered[index] = ("partial_hidden_shard", partial_dirs[index][0])
        else:
            discovered[index] = ("absent_shard", None)
    return discovered


def _progress_logger() -> logging.Logger:
    LOGGER.setLevel(logging.INFO)
    LOGGER.propagate = False
    formatter = logging.Formatter(_PROGRESS_LOG_FORMAT, datefmt=_PROGRESS_DATE_FORMAT)
    for handler in LOGGER.handlers:
        if getattr(handler, _PROGRESS_HANDLER_MARKER, False):
            handler.setFormatter(formatter)
            if isinstance(handler, logging.StreamHandler):
                handler.setStream(sys.stdout)
            return LOGGER
    handler = logging.StreamHandler(sys.stdout)
    setattr(handler, _PROGRESS_HANDLER_MARKER, True)
    handler.setFormatter(formatter)
    LOGGER.addHandler(handler)
    return LOGGER


def _validate_progress_log_seconds(progress_log_seconds: float) -> float:
    try:
        value = float(progress_log_seconds)
    except (TypeError, ValueError) as exc:
        raise ValueError("progress_log_seconds must be finite and positive") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError("progress_log_seconds must be finite and positive")
    return value


def _mark_completed_video(counter: Any | None, shard_index: int) -> bool:
    if counter is None:
        return False
    try:
        counter.value = int(counter.value) + 1
    except Exception as exc:
        _progress_logger().warning(
            "worker progress telemetry disabled for shard %d after counter update failure: %s",
            shard_index,
            exc,
        )
        return False
    return True


@dataclass
class _CompletedVideoTelemetry:
    counters: tuple[Any, ...]
    source_video_count: int
    last_known_total: int = 0
    base_completed_video_count: int = 0
    read_disabled: bool = False
    warning_emitted: bool = False

    def total(self, logger: logging.Logger) -> int:
        if self.read_disabled:
            return self.last_known_total
        try:
            observed_total = self.base_completed_video_count + sum(int(counter.value) for counter in self.counters)
        except Exception as exc:
            self.read_disabled = True
            if not self.warning_emitted:
                logger.warning(
                    "main progress telemetry disabled after counter read failure; retaining %d/%d: %s",
                    self.last_known_total,
                    self.source_video_count,
                    exc,
                )
                self.warning_emitted = True
            return self.last_known_total
        self.last_known_total = max(
            self.last_known_total,
            min(self.source_video_count, observed_total),
        )
        return self.last_known_total


def _shutdown_progress_manager(manager: Any | None, logger: logging.Logger) -> None:
    if manager is None:
        return
    try:
        manager.shutdown()
    except Exception as exc:
        logger.warning("progress telemetry Manager shutdown failed; continuing: %s", exc)


def _log_completed_videos(logger: logging.Logger, completed: int, source_video_count: int) -> None:
    logger.info("%d/%d", completed, source_video_count)


def _shard_video_digest(shard: VideoShard) -> str:
    digest = hashlib.sha256()
    for span in shard.spans:
        digest.update(
            json.dumps(
                {
                    "dataset": span.dataset,
                    "split": span.split,
                    "video_id": span.video_id,
                    "start_line": span.start_line,
                    "stop_line": span.stop_line,
                },
                sort_keys=True,
                allow_nan=False,
                separators=(",", ":"),
            ).encode("utf-8")
        )
        digest.update(b"\n")
    return digest.hexdigest()


def _shard_summary(shard: VideoShard) -> dict[str, Any]:
    return {
        "index": shard.index,
        "source_line_range": [shard.start_line, shard.stop_line],
        "source_row_count": shard.frame_count,
        "source_video_count": len(shard.spans),
        "first_video_id": shard.spans[0].video_id,
        "last_video_id": shard.spans[-1].video_id,
        "video_span_sha256": _shard_video_digest(shard),
    }


def _worker_policy_summary(stats: PolicyOutputStats, directory: Path, seed: int) -> dict[str, Any]:
    output_name = f"{stats.spec.policy_id}.jsonl"
    return {
        "policy_id": stats.spec.policy_id,
        "policy_family": stats.spec.family,
        "policy_value": stats.spec.value,
        "run_id": stats.run_id,
        "config_sha256": PolicyDecisionState(stats.spec, seed=seed).config_sha256,
        "output_file": output_name,
        "output_sha256": sha256_file(directory / output_name),
        "row_count": stats.row_count,
        "selected_count": stats.selected_count,
    }


def _resume_prefix_summary(prefix: _PolicyResumePrefix) -> dict[str, Any]:
    return {
        "policy_id": prefix.policy_id,
        "source_file": str(prefix.source_file),
        "source_file_size_bytes": prefix.source_file_size,
        "source_file_sha256": prefix.source_file_sha256,
        "source_valid_row_count": prefix.source_valid_row_count,
        "source_complete_video_count": prefix.source_complete_video_count,
        "copied_prefix_bytes": prefix.copied_prefix_bytes,
        "copied_prefix_sha256": prefix.copied_prefix_sha256,
        "row_count": prefix.row_count,
        "selected_count": prefix.selected_count,
        "run_id": prefix.run_id,
    }


def _shard_resume_summary(
    plan: _ShardResumePlan,
    source: ResumeSource,
    target_logical_image_root: Path,
    target_runtime_image_root: Path,
) -> dict[str, Any]:
    return {
        "enabled": True,
        "source_staging_dir": str(source.staging_dir),
        "source_config": str(source.config.source_config_path),
        "source_config_sha256": source.config.source_config_sha256,
        "source_git_commit": source.git_commit,
        "source_logical_image_root": str(source.config.image_root),
        "target_logical_image_root": str(target_logical_image_root),
        "target_runtime_image_root": str(target_runtime_image_root),
        "source_directory_kind": plan.source_directory_kind,
        "source_directory": str(plan.source_directory) if plan.source_directory is not None else None,
        "reused_video_count": plan.reused_video_count,
        "reused_row_count": plan.reused_row_count,
        "boundary_source_line": plan.boundary_source_line,
        "boundary_video_id": plan.boundary_video_id,
        "policies": [_resume_prefix_summary(prefix) for prefix in plan.policies],
    }


def _resume_plan_summary(
    plan: _ResumePlan,
    target_logical_image_root: Path,
    target_runtime_image_root: Path,
) -> dict[str, Any]:
    return {
        "enabled": True,
        "source_staging_dir": str(plan.source.staging_dir),
        "source_config": str(plan.source.config.source_config_path),
        "source_config_sha256": plan.source.config.source_config_sha256,
        "source_git_commit": plan.source.git_commit,
        "source_logical_image_root": str(plan.source.config.image_root),
        "target_logical_image_root": str(target_logical_image_root),
        "target_runtime_image_root": str(target_runtime_image_root),
        "total_reused_video_count": sum(shard.reused_video_count for shard in plan.shards),
        "total_reused_row_count": sum(shard.reused_row_count for shard in plan.shards),
        "shards": [
            _shard_resume_summary(shard, plan.source, target_logical_image_root, target_runtime_image_root)
            for shard in plan.shards
        ],
    }


def _copy_resume_prefixes(
    config: SuiteConfig,
    stage_dir: Path,
    plan: _ShardResumePlan | None,
) -> list[PolicyOutputStats]:
    stats = [PolicyOutputStats(spec=spec, run_id=None) for spec in config.policies]
    if plan is None:
        return stats
    prefixes_by_policy = {prefix.policy_id: prefix for prefix in plan.policies}
    for index, spec in enumerate(config.policies):
        output_path = stage_dir / f"{spec.policy_id}.jsonl"
        prefix = prefixes_by_policy.get(spec.policy_id)
        if prefix is None:
            output_path.write_bytes(b"")
            stats[index] = PolicyOutputStats(spec=spec, run_id=None)
            continue
        copied_hash = _copy_file_prefix(prefix.source_file, output_path, prefix.copied_prefix_bytes)
        if copied_hash != prefix.copied_prefix_sha256:
            raise ValueError(f"resume copied-prefix hash mismatch for {spec.policy_id}")
        stats[index] = PolicyOutputStats(
            spec=spec,
            run_id=prefix.run_id,
            row_count=prefix.row_count,
            selected_count=prefix.selected_count,
        )
    return stats


def _iter_runtime_packets(
    config: SuiteConfig,
    runtime_image_root: Path,
    *,
    start_line: int,
    stop_line: int,
) -> Iterator[FramePacket]:
    adapter = ManifestAdapter(
        config.manifest,
        config.image_root,
        dataset=config.dataset,
        split=config.split,
        start_line=start_line,
        stop_line=stop_line,
    )
    for metadata in adapter.iter_metadata():
        runtime_source_path = runtime_image_root / metadata.file_name
        frame = cv2.imread(str(runtime_source_path))
        if frame is None:
            raise ValueError(f"cannot read manifest image from runtime root: {runtime_source_path}")
        yield FramePacket(frame=frame, metadata=metadata)


def _write_complete_video_policy_rows(
    video_packets: list[FramePacket],
    config: SuiteConfig,
    handles: list[Any],
    stats: list[PolicyOutputStats],
) -> None:
    for index, spec in enumerate(config.policies):
        rows = list(iter_complete_video_policy_rows(video_packets, spec, run_id=None, seed=config.seed))
        if len(rows) != len(video_packets):
            raise ValueError(f"complete-video policy row count mismatch for {spec.policy_id}")
        for row in rows:
            _write_json_line(handles[index], row)
            stats[index].row_count += 1
            stats[index].selected_count += int(row["selected"])
            if stats[index].run_id is None:
                stats[index].run_id = str(row["run_id"])


def _run_shard(task: ShardTask) -> ShardResult:
    """Decode one disjoint complete-video shard and write its nine outputs."""
    _cap_worker_threads()
    output_dir = task.shard_root / f"shard-{task.shard.index:02d}"
    if output_dir.exists():
        raise FileExistsError(f"worker shard output already exists: {output_dir}")
    resume_plan = task.resume
    if resume_plan is not None and task.resume_source is None:
        raise ValueError(f"resume source is missing for worker {task.shard.index}")
    if resume_plan is not None and resume_plan.shard_index != task.shard.index:
        raise ValueError(f"resume plan shard index mismatch for worker {task.shard.index}")
    stage_dir = task.shard_root / f".{output_dir.name}.staging-{uuid4().hex}"
    stage_dir.mkdir()
    handles: list[Any] = []
    try:
        manifest_sha256 = sha256_file(task.config.manifest)
        stats = _copy_resume_prefixes(task.config, stage_dir, resume_plan)
        reused_video_count = resume_plan.reused_video_count if resume_plan is not None else 0
        if reused_video_count < 0 or reused_video_count > len(task.shard.spans):
            raise ValueError(f"invalid resume video count for shard {task.shard.index}: {reused_video_count}")
        remaining_spans = task.shard.spans[reused_video_count:]
        for spec in task.config.policies:
            handles.append((stage_dir / f"{spec.policy_id}.jsonl").open("a", encoding="utf-8"))
        completed_video_counter = task.completed_video_counter
        current_span: VideoSpan | None = None
        if remaining_spans:
            logical_adapter = ManifestAdapter(
                task.config.manifest,
                task.config.image_root,
                dataset=task.config.dataset,
                split=task.config.split,
                start_line=remaining_spans[0].start_line,
                stop_line=task.shard.stop_line,
            )
            if logical_adapter.manifest_sha256 != manifest_sha256:
                raise ValueError("manifest SHA256 changed during shard setup")
            span_iter = iter(remaining_spans)
            current_span = next(span_iter)
            current_span_rows = 0
            current_video_packets: list[FramePacket] = []
            for packet in _iter_runtime_packets(
                task.config,
                task.runtime_image_root,
                start_line=remaining_spans[0].start_line,
                stop_line=task.shard.stop_line,
            ):
                metadata = packet.metadata
                if current_span is None:
                    raise ValueError(f"shard {task.shard.index} produced rows after the declared video spans")
                if (
                    metadata.dataset != current_span.dataset
                    or metadata.split != current_span.split
                    or metadata.video_id != current_span.video_id
                ):
                    raise ValueError(
                        f"shard {task.shard.index} video boundary mismatch: expected {current_span.video_id}, "
                        f"received {metadata.video_id}"
                    )
                current_video_packets.append(packet)
                current_span_rows += 1
                if current_span_rows == current_span.frame_count:
                    _write_complete_video_policy_rows(current_video_packets, task.config, handles, stats)
                    if completed_video_counter is not None and not _mark_completed_video(
                        completed_video_counter,
                        task.shard.index,
                    ):
                        completed_video_counter = None
                    current_span = next(span_iter, None)
                    current_span_rows = 0
                    current_video_packets = []
                elif current_span_rows > current_span.frame_count:
                    raise ValueError(f"shard {task.shard.index} produced too many rows for video {current_span.video_id}")
        if any(item.row_count != task.shard.frame_count for item in stats):
            raise ValueError(
                f"shard {task.shard.index} source row count mismatch: "
                f"expected {task.shard.frame_count}, received {[item.row_count for item in stats]}"
            )
        if current_span is not None:
            raise ValueError(f"shard {task.shard.index} did not complete video {current_span.video_id}")
        _flush_and_close(handles)
        handles.clear()
        _write_json(
            stage_dir / "shard_summary.json",
            {
                "schema_version": SUITE_SCHEMA_VERSION,
                "shard_index": task.shard.index,
                **_shard_summary(task.shard),
                "source_manifest_sha256": manifest_sha256,
                "source_config_sha256": task.config.source_config_sha256,
                "git_commit": task.launch_git_commit,
                "logical_image_root": str(task.config.image_root),
                "runtime_image_root": str(task.runtime_image_root),
                "policies": [_worker_policy_summary(item, stage_dir, task.config.seed) for item in stats],
                **(
                    {
                        "resume": _shard_resume_summary(
                            resume_plan,
                            task.resume_source,
                            task.config.image_root,
                            task.runtime_image_root,
                        )
                    }
                    if resume_plan is not None
                    else {}
                ),
            },
        )
        _publish_no_replace(stage_dir, output_dir)
        return ShardResult(index=task.shard.index, output_dir=output_dir)
    except BaseException:
        for handle in handles:
            handle.close()
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise


def _expected_shard_files(config: SuiteConfig) -> set[str]:
    return {"shard_summary.json", *(f"{spec.policy_id}.jsonl" for spec in config.policies)}


def _read_worker_summary(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid worker summary JSON: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"worker summary must be an object: {path}")
    return value


def _validate_worker_outputs(
    config: SuiteConfig,
    shards: tuple[VideoShard, ...],
    shard_root: Path,
    results: dict[int, ShardResult],
    manifest_sha256: str,
    launch_git_commit: str,
    runtime_image_root: Path,
) -> None:
    expected_indices = set(range(len(shards)))
    if set(results) != expected_indices:
        raise ValueError(f"worker completion mismatch: expected {sorted(expected_indices)}, received {sorted(results)}")
    expected_directories = {f"shard-{index:02d}" for index in expected_indices}
    actual_directories = {path.name for path in shard_root.iterdir()}
    if actual_directories != expected_directories:
        raise ValueError(f"foreign or missing worker shard output: expected {sorted(expected_directories)}, received {sorted(actual_directories)}")
    expected_files = _expected_shard_files(config)
    for shard in shards:
        directory = results[shard.index].output_dir
        if directory != shard_root / f"shard-{shard.index:02d}":
            raise ValueError(f"worker {shard.index} returned a foreign output directory: {directory}")
        files = {path.name for path in directory.iterdir()}
        if files != expected_files:
            raise ValueError(f"worker {shard.index} has foreign or incomplete files: {sorted(files)}")
        summary = _read_worker_summary(directory / "shard_summary.json")
        if summary.get("schema_version") != SUITE_SCHEMA_VERSION:
            raise ValueError(f"worker {shard.index} schema mismatch")
        if summary.get("shard_index") != shard.index:
            raise ValueError(f"worker {shard.index} summary index mismatch")
        if summary.get("source_line_range") != [shard.start_line, shard.stop_line]:
            raise ValueError(f"worker {shard.index} source line range mismatch")
        if summary.get("source_row_count") != shard.frame_count or summary.get("source_video_count") != len(shard.spans):
            raise ValueError(f"worker {shard.index} source coverage mismatch")
        if summary.get("first_video_id") != shard.spans[0].video_id or summary.get("last_video_id") != shard.spans[-1].video_id:
            raise ValueError(f"worker {shard.index} video boundary mismatch")
        if summary.get("video_span_sha256") != _shard_video_digest(shard):
            raise ValueError(f"worker {shard.index} video-span provenance mismatch")
        if summary.get("source_manifest_sha256") != manifest_sha256:
            raise ValueError(f"worker {shard.index} manifest provenance mismatch")
        if summary.get("source_config_sha256") != config.source_config_sha256:
            raise ValueError(f"worker {shard.index} config provenance mismatch")
        if summary.get("git_commit") != launch_git_commit:
            raise ValueError(f"worker {shard.index} Git provenance mismatch")
        if summary.get("logical_image_root") != str(config.image_root):
            raise ValueError(f"worker {shard.index} logical image-root provenance mismatch")
        if summary.get("runtime_image_root") != str(runtime_image_root):
            raise ValueError(f"worker {shard.index} runtime image-root provenance mismatch")
        policies = summary.get("policies")
        if not isinstance(policies, list) or len(policies) != len(config.policies):
            raise ValueError(f"worker {shard.index} policy summary count mismatch")
        for expected_spec, policy in zip(config.policies, policies, strict=True):
            if not isinstance(policy, dict) or policy.get("policy_id") != expected_spec.policy_id:
                raise ValueError(f"worker {shard.index} policy summary order mismatch")
            if policy.get("row_count") != shard.frame_count:
                raise ValueError(f"worker {shard.index} policy row count mismatch")
            if not isinstance(policy.get("selected_count"), int):
                raise ValueError(f"worker {shard.index} selected count is invalid")
            output_name = f"{expected_spec.policy_id}.jsonl"
            if policy.get("output_file") != output_name or policy.get("output_sha256") != sha256_file(directory / output_name):
                raise ValueError(f"worker {shard.index} output provenance mismatch for {output_name}")


def _iter_shard_metadata(
    config: SuiteConfig,
    shard: VideoShard,
    *,
    manifest_path: Path | None = None,
) -> Iterator[FrameMetadata]:
    adapter = ManifestAdapter(
        manifest_path or config.manifest,
        config.image_root,
        dataset=config.dataset,
        split=config.split,
        start_line=shard.start_line,
        stop_line=shard.stop_line,
    )
    yield from adapter.iter_metadata()


def _validate_merged_row(
    row: Any,
    metadata: FrameMetadata,
    spec: PolicySpec,
    seed: int,
    *,
    allow_input_source_path_mismatch: bool = False,
) -> None:
    if not isinstance(row, dict):
        raise ValueError("worker JSONL row must be an object")
    state = PolicyDecisionState(spec, seed=seed)
    expected = {
        "schema_version": SCHEMA_VERSION,
        "run_id": f"{spec.policy_id}-{metadata.manifest_sha256[:12]}-{state.config_sha256[:12]}",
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
        "manifest_sha256": metadata.manifest_sha256,
        "config_sha256": state.config_sha256,
        "seed": seed,
        "input_file_name": metadata.file_name,
        "input_fps": metadata.fps,
    }
    for name, value in expected.items():
        if row.get(name) != value:
            raise ValueError(f"worker row provenance/order mismatch for {spec.policy_id}: field {name}")
    if not allow_input_source_path_mismatch and row.get("input_source_path") != metadata.source_path:
        raise ValueError(f"worker row provenance/order mismatch for {spec.policy_id}: field input_source_path")
    if not isinstance(row.get("selected"), bool):
        raise ValueError(f"worker row selected field is invalid for {spec.policy_id}")
    if not isinstance(row.get("reason"), str) or not row["reason"]:
        raise ValueError(f"worker row reason field is invalid for {spec.policy_id}")
    score = row.get("score")
    if score is not None and (not isinstance(score, (int, float)) or isinstance(score, bool) or not math.isfinite(score)):
        raise ValueError(f"worker row score field is invalid for {spec.policy_id}")


def _validate_resume_policy_file(
    config: SuiteConfig,
    shard: VideoShard,
    spec: PolicySpec,
    source_file: Path,
    *,
    manifest_path: Path | None = None,
) -> _SourcePolicyValidation:
    if not source_file.is_file():
        raise ValueError(f"resume source policy file is missing: {source_file}")
    source_file_size = source_file.stat().st_size
    source_file_sha256 = sha256_file(source_file)
    video_boundaries: list[int] = []
    cumulative_rows = 0
    for span in shard.spans:
        cumulative_rows += span.frame_count
        video_boundaries.append(cumulative_rows)

    boundary_byte_offsets = [0]
    boundary_selected_counts = [0]
    boundary_run_ids: list[str | None] = [None]
    next_boundary_index = 0
    row_count = 0
    selected_count = 0
    run_id: str | None = None
    byte_offset = 0
    metadata_iter = iter(_iter_shard_metadata(config, shard, manifest_path=manifest_path))
    with source_file.open("rb") as handle:
        while True:
            raw_line = handle.readline()
            if not raw_line:
                break
            if not raw_line.endswith(b"\n"):
                break
            try:
                decoded_line = raw_line.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(f"invalid UTF-8 in resume source JSONL for {spec.policy_id}: {source_file}") from exc
            try:
                row = json.loads(decoded_line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid non-final resume source JSONL for {spec.policy_id}: {source_file}") from exc
            try:
                metadata = next(metadata_iter)
            except StopIteration as exc:
                raise ValueError(f"resume source has trailing rows outside shard {shard.index}: {source_file}") from exc
            _validate_merged_row(row, metadata, spec, config.seed)
            row_count += 1
            byte_offset += len(raw_line)
            selected_count += int(row["selected"])
            if run_id is None:
                run_id = str(row["run_id"])
            if next_boundary_index < len(video_boundaries) and row_count == video_boundaries[next_boundary_index]:
                boundary_byte_offsets.append(byte_offset)
                boundary_selected_counts.append(selected_count)
                boundary_run_ids.append(run_id)
                next_boundary_index += 1

    return _SourcePolicyValidation(
        spec=spec,
        source_file=source_file,
        source_file_size=source_file_size,
        source_file_sha256=source_file_sha256,
        valid_row_count=row_count,
        complete_video_count=next_boundary_index,
        boundary_byte_offsets=tuple(boundary_byte_offsets),
        boundary_selected_counts=tuple(boundary_selected_counts),
        boundary_run_ids=tuple(boundary_run_ids),
    )


def _validate_resume_source_summary(
    source: ResumeSource,
    shard: VideoShard,
    source_dir: Path,
    manifest_sha256: str,
) -> None:
    summary = _read_worker_summary(source_dir / "shard_summary.json")
    if summary.get("schema_version") != SUITE_SCHEMA_VERSION:
        raise ValueError(f"resume source shard {shard.index} schema mismatch")
    if summary.get("shard_index") != shard.index:
        raise ValueError(f"resume source shard {shard.index} summary index mismatch")
    if summary.get("source_line_range") != [shard.start_line, shard.stop_line]:
        raise ValueError(f"resume source shard {shard.index} line range mismatch")
    if summary.get("source_row_count") != shard.frame_count or summary.get("source_video_count") != len(shard.spans):
        raise ValueError(f"resume source shard {shard.index} coverage mismatch")
    if summary.get("first_video_id") != shard.spans[0].video_id or summary.get("last_video_id") != shard.spans[-1].video_id:
        raise ValueError(f"resume source shard {shard.index} video boundary mismatch")
    if summary.get("video_span_sha256") != _shard_video_digest(shard):
        raise ValueError(f"resume source shard {shard.index} video-span provenance mismatch")
    if summary.get("source_manifest_sha256") != manifest_sha256:
        raise ValueError(f"resume source shard {shard.index} manifest provenance mismatch")
    if summary.get("source_config_sha256") != source.config.source_config_sha256:
        raise ValueError(f"resume source shard {shard.index} config provenance mismatch")
    if summary.get("git_commit") != source.git_commit:
        raise ValueError(f"resume source shard {shard.index} Git provenance mismatch")
    policies = summary.get("policies")
    if not isinstance(policies, list) or len(policies) != len(source.config.policies):
        raise ValueError(f"resume source shard {shard.index} policy summary count mismatch")
    for expected_spec, policy in zip(source.config.policies, policies, strict=True):
        if not isinstance(policy, dict) or policy.get("policy_id") != expected_spec.policy_id:
            raise ValueError(f"resume source shard {shard.index} policy summary order mismatch")
        output_name = f"{expected_spec.policy_id}.jsonl"
        if policy.get("output_file") != output_name:
            raise ValueError(f"resume source shard {shard.index} output provenance mismatch for {output_name}")
        if policy.get("output_sha256") != sha256_file(source_dir / output_name):
            raise ValueError(f"resume source shard {shard.index} output hash mismatch for {output_name}")
        if policy.get("row_count") != shard.frame_count:
            raise ValueError(f"resume source shard {shard.index} policy row count mismatch")
        if not isinstance(policy.get("selected_count"), int):
            raise ValueError(f"resume source shard {shard.index} selected count is invalid")


def _validate_resume_source_dir_files(config: SuiteConfig, source_dir: Path, kind: str) -> bool:
    expected_policy_files = {f"{spec.policy_id}.jsonl" for spec in config.policies}
    entries = {path.name for path in source_dir.iterdir()}
    complete_files = expected_policy_files | {"shard_summary.json"}
    if kind == "complete_shard":
        if entries != complete_files:
            raise ValueError(f"resume complete shard has foreign or incomplete files: {source_dir}")
        return True
    if entries == expected_policy_files:
        return False
    if entries == complete_files:
        return True
    raise ValueError(f"resume partial shard has foreign or incomplete files: {source_dir}")


def _build_resume_plan_for_shard(
    config: SuiteConfig,
    source: ResumeSource,
    shard: VideoShard,
    kind: str,
    source_dir: Path | None,
    manifest_sha256: str,
) -> _ShardResumePlan:
    if kind == "absent_shard":
        return _ShardResumePlan(
            shard_index=shard.index,
            source_directory_kind=kind,
            source_directory=None,
            reused_video_count=0,
            reused_row_count=0,
            boundary_source_line=shard.start_line,
            boundary_video_id=None,
            policies=(),
        )
    if source_dir is None:
        raise AssertionError("non-absent resume source shard must have a directory")
    has_summary = _validate_resume_source_dir_files(source.config, source_dir, kind)
    if has_summary:
        _validate_resume_source_summary(source, shard, source_dir, manifest_sha256)

    validations = [
        _validate_resume_policy_file(
            source.config,
            shard,
            spec,
            source_dir / f"{spec.policy_id}.jsonl",
            manifest_path=config.manifest,
        )
        for spec in source.config.policies
    ]
    common_video_count = min(item.complete_video_count for item in validations)
    if kind == "complete_shard" and common_video_count != len(shard.spans):
        raise ValueError(f"resume complete shard {shard.index} does not contain complete policy outputs")
    reused_row_count = sum(span.frame_count for span in shard.spans[:common_video_count])
    boundary_source_line = shard.start_line + reused_row_count
    boundary_video_id = shard.spans[common_video_count - 1].video_id if common_video_count else None
    prefixes = []
    for item in validations:
        copied_prefix_bytes = item.boundary_byte_offsets[common_video_count]
        prefixes.append(
            _PolicyResumePrefix(
                policy_id=item.spec.policy_id,
                source_file=item.source_file,
                source_file_size=item.source_file_size,
                source_file_sha256=item.source_file_sha256,
                source_valid_row_count=item.valid_row_count,
                source_complete_video_count=item.complete_video_count,
                copied_prefix_bytes=copied_prefix_bytes,
                copied_prefix_sha256=_sha256_file_prefix(item.source_file, copied_prefix_bytes),
                row_count=reused_row_count,
                selected_count=item.boundary_selected_counts[common_video_count],
                run_id=item.boundary_run_ids[common_video_count],
            )
        )
    return _ShardResumePlan(
        shard_index=shard.index,
        source_directory_kind=kind,
        source_directory=source_dir,
        reused_video_count=common_video_count,
        reused_row_count=reused_row_count,
        boundary_source_line=boundary_source_line,
        boundary_video_id=boundary_video_id,
        policies=tuple(prefixes),
    )


def _prepare_resume_plan(
    config: SuiteConfig,
    shards: tuple[VideoShard, ...],
    manifest_sha256: str,
    source: ResumeSource | None,
) -> _ResumePlan | None:
    if source is None:
        return None
    _validate_resume_config_identity(config, source)
    if source.config.expected_manifest_sha256 is not None and source.config.expected_manifest_sha256 != manifest_sha256:
        raise ValueError(
            "resume source manifest SHA256 mismatch: "
            f"expected {source.config.expected_manifest_sha256}, received {manifest_sha256}"
        )
    discovered = _discover_resume_source_shards(source, shards)
    shard_plans = tuple(
        _build_resume_plan_for_shard(
            config,
            source,
            shard,
            discovered[shard.index][0],
            discovered[shard.index][1],
            manifest_sha256,
        )
        for shard in shards
    )
    return _ResumePlan(source=source, shards=shard_plans)


def _resolve_parallel_worker_count(
    config: SuiteConfig,
    worker_count: int | None,
    *,
    allow_config_mismatch: bool,
) -> int:
    resolved_worker_count = worker_count if worker_count is not None else config.parallel_workers
    if resolved_worker_count is None:
        raise ValueError("parallel suite config must declare parallel_workers or receive worker_count")
    if (
        not allow_config_mismatch
        and config.parallel_workers is not None
        and resolved_worker_count != config.parallel_workers
    ):
        raise ValueError("parallel worker_count must match the frozen config")
    return resolved_worker_count


def _prepare_parallel_suite(
    config: SuiteConfig,
    worker_count: int,
    resume_source_staging_dir: Path | None,
    resume_source_config: Path | None,
    resume_source_git_commit: str | None,
) -> _PreparedParallelSuite:
    source = _resolve_resume_source(
        resume_source_staging_dir,
        resume_source_config,
        resume_source_git_commit,
    )
    adapter = ManifestAdapter(config.manifest, config.image_root, dataset=config.dataset, split=config.split)
    if config.expected_manifest_sha256 is not None and adapter.manifest_sha256 != config.expected_manifest_sha256:
        raise ValueError(
            f"source manifest SHA256 mismatch: expected {config.expected_manifest_sha256}, received {adapter.manifest_sha256}"
        )
    spans = _validate_manifest_layout(adapter)
    source_row_count = sum(span.frame_count for span in spans)
    source_video_count = len(spans)
    if config.expected_row_count is not None and source_row_count != config.expected_row_count:
        raise ValueError(
            f"source manifest row count mismatch: expected {config.expected_row_count}, received {source_row_count}"
        )
    if config.expected_video_count is not None and source_video_count != config.expected_video_count:
        raise ValueError(
            f"source manifest video count mismatch: expected {config.expected_video_count}, received {source_video_count}"
        )
    shard_count = source.config.parallel_workers if source is not None else worker_count
    if shard_count is None:
        raise ValueError("resume source config must declare parallel_workers")
    shards = partition_video_spans(spans, shard_count)
    resume_plan = _prepare_resume_plan(
        config,
        shards,
        adapter.manifest_sha256,
        source,
    )
    return _PreparedParallelSuite(
        adapter=adapter,
        source_row_count=source_row_count,
        source_video_count=source_video_count,
        shards=shards,
        resume_plan=resume_plan,
    )


def inspect_parallel_suite_resume_plan(
    config: SuiteConfig,
    *,
    worker_count: int | None = None,
    resume_source_staging_dir: Path | None = None,
    resume_source_config: Path | None = None,
    resume_source_git_commit: str | None = None,
) -> dict[str, Any]:
    """Validate and report a resume plan without decoding images or creating outputs."""
    resolved_worker_count = _resolve_parallel_worker_count(
        config,
        worker_count,
        allow_config_mismatch=resume_source_config is not None,
    )
    prepared = _prepare_parallel_suite(
        config,
        resolved_worker_count,
        resume_source_staging_dir,
        resume_source_config,
        resume_source_git_commit,
    )
    plan = prepared.resume_plan
    if plan is None:
        raise ValueError("resume source is required for resume plan inspection")
    return {
        "schema_version": RESUME_PLAN_SCHEMA_VERSION,
        "target_config": str(config.source_config_path),
        "target_config_sha256": config.source_config_sha256,
        "source_staging_dir": str(plan.source.staging_dir),
        "source_config": str(plan.source.config.source_config_path),
        "source_config_sha256": plan.source.config.source_config_sha256,
        "source_git_commit": plan.source.git_commit,
        "manifest": str(config.manifest),
        "manifest_sha256": prepared.adapter.manifest_sha256,
        "source_row_count": prepared.source_row_count,
        "source_video_count": prepared.source_video_count,
        "worker_count": resolved_worker_count,
        "total_reused_video_count": sum(shard.reused_video_count for shard in plan.shards),
        "total_reused_row_count": sum(shard.reused_row_count for shard in plan.shards),
        "shards": [
            {
                "shard_index": shard.index,
                "source_line_range": [shard.start_line, shard.stop_line],
                "source_video_count": len(shard.spans),
                "source_directory_kind": shard_plan.source_directory_kind,
                "source_directory": (
                    str(shard_plan.source_directory) if shard_plan.source_directory is not None else None
                ),
                "reused_video_count": shard_plan.reused_video_count,
                "reused_row_count": shard_plan.reused_row_count,
                "boundary_source_line": shard_plan.boundary_source_line,
                "boundary_video_id": shard_plan.boundary_video_id,
            }
            for shard, shard_plan in zip(prepared.shards, plan.shards, strict=True)
        ],
    }


def _merge_shards(
    config: SuiteConfig,
    shards: tuple[VideoShard, ...],
    results: dict[int, ShardResult],
    publish_dir: Path,
    resume_plan: _ResumePlan | None,
) -> list[PolicyOutputStats]:
    handles: list[Any] = []
    stats = [PolicyOutputStats(spec=spec, run_id=None) for spec in config.policies]
    try:
        for spec in config.policies:
            handles.append((publish_dir / f"{spec.policy_id}.jsonl").open("w", encoding="utf-8"))
        for policy_index, spec in enumerate(config.policies):
            for shard in shards:
                input_path = results[shard.index].output_dir / f"{spec.policy_id}.jsonl"
                with input_path.open(encoding="utf-8") as input_handle:
                    resumed_row_count = (
                        resume_plan.shards[shard.index].reused_row_count if resume_plan is not None else 0
                    )
                    for row_index, metadata in enumerate(_iter_shard_metadata(config, shard)):
                        raw_line = input_handle.readline()
                        if not raw_line:
                            raise ValueError(f"worker {shard.index} output is incomplete for {spec.policy_id}")
                        try:
                            row = json.loads(raw_line)
                        except json.JSONDecodeError as exc:
                            raise ValueError(f"invalid worker JSONL for {spec.policy_id}") from exc
                        _validate_merged_row(
                            row,
                            metadata,
                            spec,
                            config.seed,
                            allow_input_source_path_mismatch=row_index < resumed_row_count,
                        )
                        _write_json_line(handles[policy_index], row)
                        stats[policy_index].row_count += 1
                        stats[policy_index].selected_count += int(row["selected"])
                        if stats[policy_index].run_id is None:
                            stats[policy_index].run_id = str(row["run_id"])
                    if input_handle.readline():
                        raise ValueError(f"worker {shard.index} output has trailing rows for {spec.policy_id}")
        _flush_and_close(handles)
        handles.clear()
        return stats
    except BaseException:
        for handle in handles:
            handle.close()
        raise


def _publish_no_replace(source: Path, target: Path) -> None:
    """Use Linux renameat2 so a late target collision can never be overwritten."""
    if target.exists():
        raise FileExistsError(f"refusing to overwrite existing suite output directory: {target}")
    libc = ctypes.CDLL(None, use_errno=True)
    renameat2 = getattr(libc, "renameat2", None)
    if renameat2 is None:
        raise RuntimeError("atomic no-replace publication requires Linux renameat2")
    renameat2.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    renameat2.restype = ctypes.c_int
    result = renameat2(-100, os.fsencode(source), -100, os.fsencode(target), 1)
    if result != 0:
        error_number = ctypes.get_errno()
        if error_number == errno.EEXIST:
            raise FileExistsError(f"refusing to overwrite existing suite output directory: {target}")
        raise OSError(error_number, os.strerror(error_number), str(target))


def run_parallel_suite(
    config: SuiteConfig,
    *,
    output_dir: Path | None = None,
    worker_count: int | None = None,
    progress_log_seconds: float = 30.0,
    runtime_image_root: Path | None = None,
    resume_source_staging_dir: Path | None = None,
    resume_source_config: Path | None = None,
    resume_source_git_commit: str | None = None,
) -> Path:
    """Generate a frozen suite by disjoint complete-video workers."""
    progress_interval = _validate_progress_log_seconds(progress_log_seconds)
    logger = _progress_logger()
    launch_git_provenance = capture_launch_git_provenance()
    launch_git_commit = launch_git_provenance.commit
    resolved_worker_count = _resolve_parallel_worker_count(
        config,
        worker_count,
        allow_config_mismatch=resume_source_config is not None,
    )
    resolved_runtime_image_root = (runtime_image_root or config.image_root).resolve()
    if not resolved_runtime_image_root.is_dir():
        raise ValueError(f"runtime image root is not a directory: {resolved_runtime_image_root}")
    target_dir = (output_dir or config.output_dir).resolve()
    if target_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing suite output directory: {target_dir}")
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    prepared = _prepare_parallel_suite(
        config,
        resolved_worker_count,
        resume_source_staging_dir,
        resume_source_config,
        resume_source_git_commit,
    )
    adapter = prepared.adapter
    source_row_count = prepared.source_row_count
    source_video_count = prepared.source_video_count
    shards = prepared.shards
    resume_plan = prepared.resume_plan
    resumed_video_count = sum(shard.reused_video_count for shard in resume_plan.shards) if resume_plan is not None else 0
    stage_root = target_dir.parent / f".{target_dir.name}.parallel-staging-{uuid4().hex}"
    shard_root = stage_root / "shards"
    stage_root.mkdir()
    shard_root.mkdir()
    published = False
    try:
        results: dict[int, ShardResult] = {}
        _cap_worker_threads()
        context = multiprocessing.get_context("spawn")
        manager: Any | None = None
        completed_video_counters: tuple[Any | None, ...]
        try:
            manager = context.Manager()
            completed_video_counters = tuple(manager.Value("i", 0) for _ in shards)
        except Exception as exc:
            logger.warning("progress telemetry Manager setup failed; continuing without shared counters: %s", exc)
            _shutdown_progress_manager(manager, logger)
            manager = None
            completed_video_counters = tuple(None for _ in shards)
        try:
            tasks = [
                ShardTask(
                    config,
                    shard,
                    shard_root,
                    launch_git_commit,
                    resolved_runtime_image_root,
                    completed_video_counters[shard.index],
                    resume_plan.shards[shard.index] if resume_plan is not None else None,
                    resume_plan.source if resume_plan is not None else None,
                )
                for shard in shards
            ]
            telemetry = _CompletedVideoTelemetry(
                counters=tuple(counter for counter in completed_video_counters if counter is not None),
                source_video_count=source_video_count,
                last_known_total=resumed_video_count,
                base_completed_video_count=resumed_video_count,
                read_disabled=manager is None,
            )
            _log_completed_videos(logger, resumed_video_count, source_video_count)
            next_progress_log = time.monotonic() + progress_interval
            with ProcessPoolExecutor(max_workers=resolved_worker_count, mp_context=context) as executor:
                futures = {executor.submit(_run_shard, task): task.shard.index for task in tasks}
                pending = set(futures)
                while pending:
                    timeout = max(0.0, next_progress_log - time.monotonic())
                    done, pending = wait(pending, timeout=timeout, return_when=FIRST_COMPLETED)
                    if not done:
                        _log_completed_videos(
                            logger,
                            telemetry.total(logger),
                            source_video_count,
                        )
                        next_progress_log = time.monotonic() + progress_interval
                        continue
                    for future in done:
                        result = future.result()
                        if result.index in results:
                            raise ValueError(f"duplicate worker result for shard {result.index}")
                        results[result.index] = result
                        _log_completed_videos(
                            logger,
                            telemetry.total(logger),
                            source_video_count,
                        )
                        next_progress_log = time.monotonic() + progress_interval
        finally:
            _shutdown_progress_manager(manager, logger)
        _log_completed_videos(logger, source_video_count, source_video_count)
        logger.info("validation phase started")
        _validate_worker_outputs(
            config,
            shards,
            shard_root,
            results,
            adapter.manifest_sha256,
            launch_git_commit,
            resolved_runtime_image_root,
        )
        logger.info("merge phase started")
        publish_dir = stage_root / "publish"
        publish_dir.mkdir()
        stats = _merge_shards(config, shards, results, publish_dir, resume_plan)
        if any(item.row_count != source_row_count for item in stats):
            raise ValueError("merged policy outputs do not provide exact global coverage")
        summary = _summary(
            config,
            stats,
            publish_dir,
            adapter.manifest_sha256,
            launch_git_provenance,
            source_video_count=source_video_count,
        )
        summary["parallelization"] = {
            "worker_count": resolved_worker_count,
            "shard_count": len(shards),
            "partition": "contiguous_complete_videos_nearest_cumulative_frame_target",
            "shards": [_shard_summary(shard) for shard in shards],
        }
        summary["image_roots"] = {
            "logical_image_root": str(config.image_root),
            "runtime_image_root": str(resolved_runtime_image_root),
        }
        if resume_plan is not None:
            summary["resume"] = _resume_plan_summary(
                resume_plan,
                config.image_root,
                resolved_runtime_image_root,
            )
        _write_json(publish_dir / "suite_summary.json", summary)
        logger.info("publish phase started")
        _publish_no_replace(publish_dir, target_dir)
        published = True
        logger.info("complete phase finished output_dir=%s", target_dir)
        return target_dir
    finally:
        if not published:
            shutil.rmtree(stage_root, ignore_errors=True)
        else:
            shutil.rmtree(stage_root, ignore_errors=True)
