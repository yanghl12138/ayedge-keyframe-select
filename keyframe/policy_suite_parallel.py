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
import shutil
import sys
import time
from typing import Any, Iterable, Iterator
from uuid import uuid4

import cv2

from .input_adapter import FrameMetadata, ManifestAdapter, sha256_file
from .policy_runner import SCHEMA_VERSION, PolicyDecisionState, PolicySpec
from .policy_suite import (
    SUITE_SCHEMA_VERSION,
    PolicyOutputStats,
    SuiteConfig,
    SuiteDecisionEngine,
    _flush_and_close,
    _summary,
    _write_json_line,
    capture_launch_git_commit,
)


LOGGER = logging.getLogger(__name__)
_PROGRESS_HANDLER_MARKER = "_aye_edge_policy_suite_progress_handler"
_PROGRESS_LOG_FORMAT = "%(asctime)s - %(message)s"
_PROGRESS_DATE_FORMAT = "%Y-%m-%d %H:%M:%S%z"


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
class ShardTask:
    config: SuiteConfig
    shard: VideoShard
    shard_root: Path
    launch_git_commit: str
    completed_video_counter: Any | None = None


@dataclass(frozen=True)
class ShardResult:
    index: int
    output_dir: Path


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
    read_disabled: bool = False
    warning_emitted: bool = False

    def total(self, logger: logging.Logger) -> int:
        if self.read_disabled:
            return self.last_known_total
        try:
            observed_total = sum(int(counter.value) for counter in self.counters)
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


def _run_shard(task: ShardTask) -> ShardResult:
    """Decode one disjoint complete-video shard and write its nine outputs."""
    _cap_worker_threads()
    output_dir = task.shard_root / f"shard-{task.shard.index:02d}"
    if output_dir.exists():
        raise FileExistsError(f"worker shard output already exists: {output_dir}")
    stage_dir = task.shard_root / f".{output_dir.name}.staging-{uuid4().hex}"
    stage_dir.mkdir()
    handles: list[Any] = []
    try:
        adapter = ManifestAdapter(
            task.config.manifest,
            task.config.image_root,
            dataset=task.config.dataset,
            split=task.config.split,
            start_line=task.shard.start_line,
            stop_line=task.shard.stop_line,
        )
        engine = SuiteDecisionEngine(task.config.policies, seed=task.config.seed)
        stats = [PolicyOutputStats(spec=spec, run_id=None) for spec in task.config.policies]
        for spec in task.config.policies:
            handles.append((stage_dir / f"{spec.policy_id}.jsonl").open("w", encoding="utf-8"))
        completed_video_counter = task.completed_video_counter
        span_iter = iter(task.shard.spans)
        current_span: VideoSpan | None = next(span_iter)
        current_span_rows = 0
        for packet in adapter.iter_packets():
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
            for index, row in enumerate(engine.process(packet)):
                _write_json_line(handles[index], row)
                stats[index].row_count += 1
                stats[index].selected_count += int(row["selected"])
                if stats[index].run_id is None:
                    stats[index].run_id = str(row["run_id"])
            current_span_rows += 1
            if current_span_rows == current_span.frame_count:
                if completed_video_counter is not None and not _mark_completed_video(
                    completed_video_counter,
                    task.shard.index,
                ):
                    completed_video_counter = None
                current_span = next(span_iter, None)
                current_span_rows = 0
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
                "source_manifest_sha256": adapter.manifest_sha256,
                "source_config_sha256": task.config.source_config_sha256,
                "git_commit": task.launch_git_commit,
                "policies": [_worker_policy_summary(item, stage_dir, task.config.seed) for item in stats],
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


def _iter_shard_metadata(config: SuiteConfig, shard: VideoShard) -> Iterator[FrameMetadata]:
    adapter = ManifestAdapter(
        config.manifest,
        config.image_root,
        dataset=config.dataset,
        split=config.split,
        start_line=shard.start_line,
        stop_line=shard.stop_line,
    )
    yield from adapter.iter_metadata()


def _validate_merged_row(row: Any, metadata: FrameMetadata, spec: PolicySpec, seed: int) -> None:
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
        "input_source_path": metadata.source_path,
        "input_fps": metadata.fps,
    }
    for name, value in expected.items():
        if row.get(name) != value:
            raise ValueError(f"worker row provenance/order mismatch for {spec.policy_id}: field {name}")
    if not isinstance(row.get("selected"), bool):
        raise ValueError(f"worker row selected field is invalid for {spec.policy_id}")
    if not isinstance(row.get("reason"), str) or not row["reason"]:
        raise ValueError(f"worker row reason field is invalid for {spec.policy_id}")
    score = row.get("score")
    if score is not None and (not isinstance(score, (int, float)) or isinstance(score, bool) or not math.isfinite(score)):
        raise ValueError(f"worker row score field is invalid for {spec.policy_id}")


def _merge_shards(
    config: SuiteConfig,
    shards: tuple[VideoShard, ...],
    results: dict[int, ShardResult],
    publish_dir: Path,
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
                    for metadata in _iter_shard_metadata(config, shard):
                        raw_line = input_handle.readline()
                        if not raw_line:
                            raise ValueError(f"worker {shard.index} output is incomplete for {spec.policy_id}")
                        try:
                            row = json.loads(raw_line)
                        except json.JSONDecodeError as exc:
                            raise ValueError(f"invalid worker JSONL for {spec.policy_id}") from exc
                        _validate_merged_row(row, metadata, spec, config.seed)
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
) -> Path:
    """Generate a frozen suite by disjoint complete-video workers."""
    progress_interval = _validate_progress_log_seconds(progress_log_seconds)
    logger = _progress_logger()
    launch_git_commit = capture_launch_git_commit()
    resolved_worker_count = worker_count if worker_count is not None else config.parallel_workers
    if resolved_worker_count is None:
        raise ValueError("parallel suite config must declare parallel_workers or receive worker_count")
    if config.parallel_workers is not None and resolved_worker_count != config.parallel_workers:
        raise ValueError("parallel worker_count must match the frozen config")
    target_dir = (output_dir or config.output_dir).resolve()
    if target_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing suite output directory: {target_dir}")
    target_dir.parent.mkdir(parents=True, exist_ok=True)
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
    shards = partition_video_spans(spans, resolved_worker_count)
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
                ShardTask(config, shard, shard_root, launch_git_commit, completed_video_counters[shard.index])
                for shard in shards
            ]
            telemetry = _CompletedVideoTelemetry(
                counters=tuple(counter for counter in completed_video_counters if counter is not None),
                source_video_count=source_video_count,
                read_disabled=manager is None,
            )
            _log_completed_videos(logger, 0, source_video_count)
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
        _validate_worker_outputs(config, shards, shard_root, results, adapter.manifest_sha256, launch_git_commit)
        logger.info("merge phase started")
        publish_dir = stage_root / "publish"
        publish_dir.mkdir()
        stats = _merge_shards(config, shards, results, publish_dir)
        if any(item.row_count != source_row_count for item in stats):
            raise ValueError("merged policy outputs do not provide exact global coverage")
        summary = _summary(
            config,
            stats,
            publish_dir,
            adapter.manifest_sha256,
            launch_git_commit,
            source_video_count=source_video_count,
        )
        summary["parallelization"] = {
            "worker_count": resolved_worker_count,
            "shard_count": len(shards),
            "partition": "contiguous_complete_videos_nearest_cumulative_frame_target",
            "shards": [_shard_summary(shard) for shard in shards],
        }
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
