from __future__ import annotations

import contextlib
from concurrent.futures import Future
import io
import json
from pathlib import Path
import re
import shutil
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import keyframe.policy_suite_parallel as parallel_module
from keyframe.input_adapter import ManifestAdapter, sha256_file
from keyframe.policy_suite import FROZEN_NON_ALL_FRAMES_POLICY_IDS, LaunchGitProvenance, load_suite_config, run_suite
from keyframe.policy_suite_parallel import (
    ShardTask,
    VideoShard,
    _run_shard,
    _validate_manifest_layout,
    inspect_parallel_suite_resume_plan,
    partition_video_spans,
    run_parallel_suite,
)
from keyframe.policy_suite_parallel_cli import main as parallel_cli_main, parse_args


TEST_GIT_COMMIT = "4" * 40


class FlushCountingStringIO(io.StringIO):
    def __init__(self) -> None:
        super().__init__()
        self.flush_count = 0

    def flush(self) -> None:
        self.flush_count += 1
        super().flush()


class Counter:
    def __init__(self) -> None:
        self.value = 0


class FailingReadCounter:
    def __init__(self) -> None:
        self.read_attempts = 0
        self.write_attempts = 0

    @property
    def value(self) -> int:
        self.read_attempts += 1
        raise RuntimeError("injected counter read failure")

    @value.setter
    def value(self, value: int) -> None:
        self.write_attempts += 1


class FailingWriteCounter:
    def __init__(self) -> None:
        self._value = 0
        self.read_attempts = 0
        self.write_attempts = 0

    @property
    def value(self) -> int:
        self.read_attempts += 1
        return self._value

    @value.setter
    def value(self, value: int) -> None:
        self.write_attempts += 1
        raise RuntimeError("injected counter write failure")


class FailOnRepeatedPostWriteReadCounter:
    def __init__(self) -> None:
        self._value = 0
        self.read_attempts = 0
        self.write_attempts = 0
        self.post_write_reads = 0

    @property
    def value(self) -> int:
        self.read_attempts += 1
        if self.write_attempts:
            self.post_write_reads += 1
            if self.post_write_reads > 1:
                raise RuntimeError("injected main counter read failure")
        return self._value

    @value.setter
    def value(self, value: int) -> None:
        self.write_attempts += 1
        self._value = value


class InjectedManager:
    def __init__(self) -> None:
        self.counters: list[FailOnRepeatedPostWriteReadCounter] = []
        self.shutdown_count = 0

    def Value(self, typecode: str, value: int) -> FailOnRepeatedPostWriteReadCounter:
        if typecode != "i" or value != 0:
            raise AssertionError("unexpected Manager.Value arguments")
        counter = FailOnRepeatedPostWriteReadCounter()
        self.counters.append(counter)
        return counter

    def shutdown(self) -> None:
        self.shutdown_count += 1


class InjectedContext:
    def __init__(self, manager: InjectedManager) -> None:
        self.manager = manager

    def Manager(self) -> InjectedManager:
        return self.manager


class InlineFuture(Future[object]):
    def __init__(self, function: object, task: ShardTask) -> None:
        super().__init__()
        self.function = function
        self.task = task

    def run_inline(self) -> None:
        if self.done():
            return
        try:
            self.set_result(self.function(self.task))  # type: ignore[operator]
        except BaseException as exc:
            self.set_exception(exc)


class InlineExecutor:
    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs

    def __enter__(self) -> InlineExecutor:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def submit(self, function: object, task: ShardTask) -> InlineFuture:
        return InlineFuture(function, task)


def wait_one_inline(
    pending: set[InlineFuture],
    *,
    timeout: float,
    return_when: str,
) -> tuple[set[InlineFuture], set[InlineFuture]]:
    del timeout, return_when
    future = min(pending, key=lambda item: item.task.shard.index)
    future.run_inline()
    return {future}, pending - {future}


def non_all_training_config(
    manifest: Path,
    image_root: Path,
    output_dir: Path,
    *,
    parallel_workers: int | None = None,
    expected_video_count: int | None = None,
) -> dict[str, object]:
    with manifest.open(encoding="utf-8") as handle:
        expected_row_count = sum(1 for _ in handle)
    config: dict[str, object] = {
        "schema_version": "aye-edge-keyframe-suite-config-v1",
        "suite_id": "test_imagenet_vid_train_parallel_suite",
        "manifest": str(manifest),
        "image_root": str(image_root),
        "dataset": "imagenet_vid",
        "split": "train",
        "output_dir": str(output_dir),
        "seed": 42,
        "expected_manifest_sha256": sha256_file(manifest),
        "expected_row_count": expected_row_count,
        "policies": [
            {"family": "fixed_interval", "value": 2},
            {"family": "fixed_interval", "value": 4},
            {"family": "fixed_interval", "value": 8},
            {"family": "ssim", "value": 0.5},
            {"family": "ssim", "value": 0.6},
            {"family": "ssim", "value": 0.7},
            {"family": "reducto_diffpeak", "value": 0.3},
            {"family": "reducto_diffpeak", "value": 0.5},
            {"family": "reducto_diffpeak", "value": 0.7},
        ],
    }
    if expected_video_count is not None:
        config["expected_video_count"] = expected_video_count
    if parallel_workers is not None:
        config["parallel_workers"] = parallel_workers
    return config


def write_vid_fixture(
    root: Path,
    lengths: tuple[int, ...],
    *,
    missing_image: tuple[int, int] | None = None,
) -> tuple[Path, Path]:
    image_root = root / "images"
    manifest_path = root / "frames.train.jsonl"
    records = []
    image_id = 1000
    for video_number, frame_count in enumerate(lengths):
        video_id = f"ILSVRC2015_train_{video_number:08d}"
        for frame_index in range(frame_count):
            relative_path = Path("train") / video_id / f"{frame_index:06d}.JPEG"
            image_path = image_root / relative_path
            image_path.parent.mkdir(parents=True, exist_ok=True)
            if missing_image != (video_number, frame_index):
                value = (video_number * 37 + frame_index * 41) % 256
                written = cv2.imwrite(str(image_path), np.full((32, 32, 3), value, dtype=np.uint8))
                if not written:
                    raise AssertionError(f"cannot write fixture image: {image_path}")
            records.append(
                {
                    "schema_version": "aye-edge-video-v1",
                    "dataset": "imagenet_vid",
                    "split": "train",
                    "video_id": video_id,
                    "frame_id": f"{frame_index:06d}",
                    "image_id": image_id,
                    "frame_index": frame_index,
                    "source_frame_number": frame_index,
                    "file_name": relative_path.as_posix(),
                    "width": 32,
                    "height": 32,
                    "fps": 30.0,
                    "timestamp_ms": frame_index * 1000.0 / 30.0,
                    "annotation_count": 0,
                    "category_protocol": "vid_30_class",
                    "manifest_sha256": "obsolete-row-hash",
                }
            )
            image_id += 1
    manifest_path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    return manifest_path, image_root


def tree_sha256s(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def truncate_jsonl(path: Path, row_count: int, *, tail: bytes = b"") -> None:
    lines = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(b"".join(lines[:row_count]) + tail)


def source_staging_from_shards(
    config_path: Path,
    *,
    complete_indices: tuple[int, ...] = (),
    partial_indices: tuple[int, ...] = (),
    source_git_commit: str = TEST_GIT_COMMIT,
) -> tuple[Path, tuple[VideoShard, ...]]:
    config = load_suite_config(config_path)
    spans = _validate_manifest_layout(ManifestAdapter(config.manifest, config.image_root, dataset=config.dataset, split=config.split))
    assert config.parallel_workers is not None
    shards = partition_video_spans(spans, config.parallel_workers)
    source_stage = config_path.parent / "source.parallel-staging-test"
    shard_root = source_stage / "shards"
    shard_root.mkdir(parents=True)
    for index in (*complete_indices, *partial_indices):
        _run_shard(
            ShardTask(
                config,
                shards[index],
                shard_root,
                source_git_commit,
                config.image_root.resolve(),
            )
        )
        if index in partial_indices:
            published = shard_root / f"shard-{index:02d}"
            hidden = shard_root / f".shard-{index:02d}.staging-test"
            published.rename(hidden)
            (hidden / "shard_summary.json").unlink()
    return source_stage, shards


class PolicySuiteParallelTest(unittest.TestCase):
    def run_serial_suite(self, config_path: Path) -> Path:
        config = load_suite_config(config_path)
        with patch(
            "keyframe.policy_suite.capture_launch_git_provenance",
            return_value=LaunchGitProvenance(commit=TEST_GIT_COMMIT, status_porcelain=""),
        ):
            return run_suite(config)

    def run_parallel_suite(
        self,
        config_path: Path,
        *,
        progress_log_seconds: float = 30.0,
        worker_count: int | None = None,
        runtime_image_root: Path | None = None,
        resume_source_staging_dir: Path | None = None,
        resume_source_config: Path | None = None,
        resume_source_git_commit: str | None = None,
        git_status_porcelain: str = "",
    ) -> Path:
        config = load_suite_config(config_path)
        with patch(
            "keyframe.policy_suite_parallel.capture_launch_git_provenance",
            return_value=LaunchGitProvenance(commit=TEST_GIT_COMMIT, status_porcelain=git_status_porcelain),
        ):
            return run_parallel_suite(
                config,
                worker_count=worker_count,
                progress_log_seconds=progress_log_seconds,
                runtime_image_root=runtime_image_root,
                resume_source_staging_dir=resume_source_staging_dir,
                resume_source_config=resume_source_config,
                resume_source_git_commit=resume_source_git_commit,
            )

    def test_parallel_suite_matches_serial_ordered_rows_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manifest_path, image_root = write_vid_fixture(root, (4, 2, 5, 3, 6, 1))
            serial_config_path = root / "serial.json"
            parallel_config_path = root / "parallel.json"
            row_count = sum((4, 2, 5, 3, 6, 1))
            serial_config_path.write_text(
                json.dumps(non_all_training_config(manifest_path, image_root, root / "serial")),
                encoding="utf-8",
            )
            parallel_config_path.write_text(
                json.dumps(
                    non_all_training_config(
                        manifest_path,
                        image_root,
                        root / "parallel",
                        parallel_workers=3,
                        expected_video_count=6,
                    )
                ),
                encoding="utf-8",
            )

            serial_output = self.run_serial_suite(serial_config_path)
            parallel_output = self.run_parallel_suite(parallel_config_path, git_status_porcelain="?? inputs/\n M uv.lock\n")

            for policy_id in FROZEN_NON_ALL_FRAMES_POLICY_IDS:
                self.assertEqual(
                    (parallel_output / f"{policy_id}.jsonl").read_bytes(),
                    (serial_output / f"{policy_id}.jsonl").read_bytes(),
                )
                rows = [json.loads(line) for line in (parallel_output / f"{policy_id}.jsonl").read_text().splitlines()]
                self.assertEqual(len(rows), row_count)
                self.assertEqual([row["image_id"] for row in rows], list(range(1000, 1000 + row_count)))
                self.assertEqual([row["policy_id"] for row in rows], [policy_id] * row_count)

            summary = json.loads((parallel_output / "suite_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["git_commit"], TEST_GIT_COMMIT)
            self.assertEqual(summary["git_status_porcelain"], "?? inputs/\n M uv.lock\n")
            self.assertEqual(summary["source_row_count"], row_count)
            self.assertEqual(summary["source_video_count"], 6)
            self.assertEqual(summary["expected_source_video_count"], 6)
            self.assertEqual(summary["policy_count"], len(FROZEN_NON_ALL_FRAMES_POLICY_IDS))
            self.assertEqual(summary["parallelization"]["worker_count"], 3)
            self.assertEqual(
                [item["source_line_range"] for item in summary["parallelization"]["shards"]],
                [[0, 6], [6, 14], [14, 21]],
            )
            self.assertTrue(all(item["output_sha256"] == sha256_file(parallel_output / item["output_file"]) for item in summary["policies"]))
            self.assertEqual(list(root.glob(".parallel.parallel-staging-*")), [])

    def test_parallel_logs_timestamped_monotonic_video_progress_and_phases(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manifest_path, image_root = write_vid_fixture(root, (4, 2, 5, 3, 6, 1))
            config_path = root / "parallel.json"
            config_path.write_text(
                json.dumps(
                    non_all_training_config(
                        manifest_path,
                        image_root,
                        root / "parallel",
                        parallel_workers=3,
                        expected_video_count=6,
                    )
                ),
                encoding="utf-8",
            )

            stream = FlushCountingStringIO()
            with contextlib.redirect_stdout(stream):
                self.run_parallel_suite(config_path, progress_log_seconds=60.0)

            lines = stream.getvalue().splitlines()
            progress_pattern = re.compile(
                r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}[+-]\d{4} - (\d+)/(\d+)$"
            )
            progress_lines = [line for line in lines if progress_pattern.fullmatch(line)]
            self.assertGreaterEqual(len(progress_lines), 2)
            self.assertRegex(
                progress_lines[0],
                r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}[+-]\d{4} - 0/6$",
            )
            counts = []
            for line in progress_lines:
                match = progress_pattern.fullmatch(line)
                self.assertIsNotNone(match)
                assert match is not None
                counts.append(int(match.group(1)))
                self.assertEqual(int(match.group(2)), 6)
            self.assertEqual(counts[0], 0)
            self.assertEqual(counts[-1], 6)
            self.assertEqual(counts, sorted(counts))
            self.assertNotIn("completed_videos=", stream.getvalue())
            last_progress_index = max(index for index, line in enumerate(lines) if progress_pattern.fullmatch(line))
            for phrase in ("validation phase started", "merge phase started", "publish phase started", "complete phase finished"):
                phase_index = next(index for index, line in enumerate(lines) if phrase in line)
                self.assertGreater(phase_index, last_progress_index)
            self.assertGreater(stream.flush_count, 0)

    def test_main_counter_read_failure_preserves_monotonic_progress_and_suite_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manifest_path, image_root = write_vid_fixture(root, (2, 2))
            serial_config_path = root / "serial.json"
            parallel_config_path = root / "parallel.json"
            output_dir = root / "parallel"
            serial_config_path.write_text(
                json.dumps(non_all_training_config(manifest_path, image_root, root / "serial")),
                encoding="utf-8",
            )
            parallel_config_path.write_text(
                json.dumps(
                    non_all_training_config(
                        manifest_path,
                        image_root,
                        output_dir,
                        parallel_workers=2,
                        expected_video_count=2,
                    )
                ),
                encoding="utf-8",
            )
            serial_output = self.run_serial_suite(serial_config_path)
            manager = InjectedManager()
            context = InjectedContext(manager)
            validation_calls = 0
            original_validate = parallel_module._validate_worker_outputs

            def validate_before_publication(*args: object, **kwargs: object) -> None:
                nonlocal validation_calls
                validation_calls += 1
                self.assertFalse(output_dir.exists())
                original_validate(*args, **kwargs)  # type: ignore[arg-type]

            stream = FlushCountingStringIO()
            with (
                contextlib.redirect_stdout(stream),
                patch("keyframe.policy_suite_parallel.multiprocessing.get_context", return_value=context),
                patch("keyframe.policy_suite_parallel.ProcessPoolExecutor", InlineExecutor),
                patch("keyframe.policy_suite_parallel.wait", wait_one_inline),
                patch("keyframe.policy_suite_parallel._validate_worker_outputs", validate_before_publication),
            ):
                parallel_output = self.run_parallel_suite(parallel_config_path, progress_log_seconds=60.0)

            self.assertEqual(parallel_output, output_dir)
            self.assertEqual(validation_calls, 1)
            self.assertEqual(manager.shutdown_count, 1)
            self.assertEqual(len(manager.counters), 2)
            self.assertEqual([counter.write_attempts for counter in manager.counters], [1, 1])
            warning_lines = [
                line for line in stream.getvalue().splitlines() if "main progress telemetry disabled" in line
            ]
            self.assertEqual(len(warning_lines), 1)
            self.assertIn("retaining 1/2", warning_lines[0])
            progress_pattern = re.compile(
                r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}[+-]\d{4} - (\d+)/2$"
            )
            counts = [
                int(match.group(1))
                for line in stream.getvalue().splitlines()
                if (match := progress_pattern.fullmatch(line)) is not None
            ]
            self.assertEqual(counts, [0, 1, 1, 2])
            self.assertNotIn("completed_videos=", stream.getvalue())
            for policy_id in FROZEN_NON_ALL_FRAMES_POLICY_IDS:
                self.assertEqual(
                    (parallel_output / f"{policy_id}.jsonl").read_bytes(),
                    (serial_output / f"{policy_id}.jsonl").read_bytes(),
                )
            self.assertEqual(list(root.glob(".parallel.parallel-staging-*")), [])

    def test_parallel_progress_log_seconds_validation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manifest_path, image_root = write_vid_fixture(root, (1, 1))
            config_path = root / "parallel.json"
            config_path.write_text(
                json.dumps(
                    non_all_training_config(
                        manifest_path,
                        image_root,
                        root / "parallel",
                        parallel_workers=2,
                        expected_video_count=2,
                    )
                ),
                encoding="utf-8",
            )
            config = load_suite_config(config_path)
            for value in (0.0, -1.0, float("nan"), float("inf")):
                with self.assertRaisesRegex(ValueError, "progress_log_seconds"):
                    run_parallel_suite(config, progress_log_seconds=value)

        args = parse_args(["--config", "suite.json", "--progress-log-seconds", "30"])
        self.assertEqual(args.progress_log_seconds, 30.0)
        for value in ("0", "-1", "nan", "inf"):
            with self.assertRaises(SystemExit):
                parse_args(["--config", "suite.json", "--progress-log-seconds", value])

    def test_partition_boundaries_are_deterministic_complete_and_contiguous(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manifest_path, image_root = write_vid_fixture(root, (4, 2, 5, 3, 6, 1))
            adapter = ManifestAdapter(manifest_path, image_root, dataset="imagenet_vid", split="train")
            spans = _validate_manifest_layout(adapter)

            first = partition_video_spans(spans, 3)
            second = partition_video_spans(spans, 3)
            self.assertEqual(first, second)
            self.assertEqual([(shard.start_line, shard.stop_line) for shard in first], [(0, 6), (6, 14), (14, 21)])
            self.assertEqual([shard.frame_count for shard in first], [6, 8, 7])
            self.assertEqual(sum(shard.frame_count for shard in first), 21)
            self.assertEqual(first[0].spans[-1].stop_line, first[1].spans[0].start_line)
            self.assertEqual(first[1].spans[-1].stop_line, first[2].spans[0].start_line)

    def test_parallel_fails_closed_on_missing_source_image(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manifest_path, image_root = write_vid_fixture(root, (3, 3, 3), missing_image=(1, 1))
            config_path = root / "parallel.json"
            output_dir = root / "failed"
            config_path.write_text(
                json.dumps(
                    non_all_training_config(
                        manifest_path,
                        image_root,
                        output_dir,
                        parallel_workers=2,
                        expected_video_count=3,
                    )
                ),
                encoding="utf-8",
            )

            stream = FlushCountingStringIO()
            with contextlib.redirect_stdout(stream):
                with self.assertRaisesRegex(ValueError, "cannot read manifest image"):
                    self.run_parallel_suite(config_path)
            self.assertFalse(output_dir.exists())
            self.assertEqual(list(root.glob(".failed.parallel-staging-*")), [])
            self.assertNotIn("complete phase finished", stream.getvalue())

    def test_worker_counter_updates_only_after_complete_video_rows(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manifest_path, image_root = write_vid_fixture(root, (2, 2), missing_image=(1, 0))
            config_path = root / "parallel.json"
            config_path.write_text(
                json.dumps(
                    non_all_training_config(
                        manifest_path,
                        image_root,
                        root / "parallel",
                        parallel_workers=1,
                        expected_video_count=2,
                    )
                ),
                encoding="utf-8",
            )
            config = load_suite_config(config_path)
            spans = _validate_manifest_layout(ManifestAdapter(manifest_path, image_root, dataset="imagenet_vid", split="train"))
            shard = VideoShard(index=0, spans=spans)
            shard_root = root / "shards"
            shard_root.mkdir()
            counter = Counter()

            with self.assertRaisesRegex(ValueError, "cannot read manifest image"):
                _run_shard(ShardTask(config, shard, shard_root, TEST_GIT_COMMIT, image_root.resolve(), counter))

            self.assertEqual(counter.value, 1)
            self.assertFalse((shard_root / "shard-00").exists())
            self.assertEqual(list(shard_root.glob(".shard-00.staging-*")), [])

    def test_worker_counter_read_and_write_failures_warn_once_without_changing_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manifest_path, image_root = write_vid_fixture(root, (2, 2, 2))
            config_path = root / "parallel.json"
            config_path.write_text(
                json.dumps(
                    non_all_training_config(
                        manifest_path,
                        image_root,
                        root / "unused",
                        parallel_workers=1,
                        expected_video_count=3,
                    )
                ),
                encoding="utf-8",
            )
            config = load_suite_config(config_path)
            spans = _validate_manifest_layout(
                ManifestAdapter(manifest_path, image_root, dataset="imagenet_vid", split="train")
            )
            shard = VideoShard(index=0, spans=spans)
            baseline_root = root / "baseline-shards"
            baseline_root.mkdir()
            baseline = _run_shard(ShardTask(config, shard, baseline_root, TEST_GIT_COMMIT, image_root.resolve()))
            baseline_files = {
                path.name: path.read_bytes() for path in baseline.output_dir.iterdir() if path.is_file()
            }

            for failure_name, counter in (
                ("read", FailingReadCounter()),
                ("write", FailingWriteCounter()),
            ):
                with self.subTest(failure=failure_name):
                    shard_root = root / f"{failure_name}-failure-shards"
                    shard_root.mkdir()
                    stream = FlushCountingStringIO()
                    with contextlib.redirect_stdout(stream):
                        result = _run_shard(
                            ShardTask(config, shard, shard_root, TEST_GIT_COMMIT, image_root.resolve(), counter)
                        )

                    warning_lines = [
                        line
                        for line in stream.getvalue().splitlines()
                        if "worker progress telemetry disabled for shard 0" in line
                    ]
                    self.assertEqual(len(warning_lines), 1)
                    self.assertIn(f"injected counter {failure_name} failure", warning_lines[0])
                    self.assertEqual(counter.read_attempts, 1)
                    self.assertEqual(counter.write_attempts, int(failure_name == "write"))
                    self.assertEqual(
                        {path.name: path.read_bytes() for path in result.output_dir.iterdir() if path.is_file()},
                        baseline_files,
                    )
                    self.assertEqual(list(shard_root.glob(".shard-00.staging-*")), [])

    def test_parallel_rejects_collisions_and_serial_misuse(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manifest_path, image_root = write_vid_fixture(root, (2, 2, 2))
            config_path = root / "parallel.json"
            output_dir = root / "collision"
            config_path.write_text(
                json.dumps(
                    non_all_training_config(
                        manifest_path,
                        image_root,
                        output_dir,
                        parallel_workers=2,
                        expected_video_count=3,
                    )
                ),
                encoding="utf-8",
            )
            config = load_suite_config(config_path)

            with self.assertRaisesRegex(ValueError, "parallel suite configs"):
                run_suite(config)

            output_dir.mkdir()
            sentinel = output_dir / "keep"
            sentinel.write_text("unchanged", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                self.run_parallel_suite(config_path)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "unchanged")
            self.assertEqual(list(root.glob(".collision.parallel-staging-*")), [])

    def test_parallel_video_count_mismatch_fails_before_publication(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manifest_path, image_root = write_vid_fixture(root, (2, 2, 2))
            config_path = root / "parallel.json"
            output_dir = root / "bad-count"
            config_path.write_text(
                json.dumps(
                    non_all_training_config(
                        manifest_path,
                        image_root,
                        output_dir,
                        parallel_workers=2,
                        expected_video_count=4,
                    )
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "video count mismatch"):
                self.run_parallel_suite(config_path)
            self.assertFalse(output_dir.exists())
            self.assertEqual(list(root.glob(".bad-count.parallel-staging-*")), [])

    def test_runtime_image_root_decodes_without_changing_policy_jsonl_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manifest_path, logical_root = write_vid_fixture(root, (3, 2, 4, 1))
            runtime_root = root / "runtime-images"
            shutil.copytree(logical_root, runtime_root)
            baseline_config_path = root / "baseline.json"
            runtime_config_path = root / "runtime.json"
            baseline_config_path.write_text(
                json.dumps(
                    non_all_training_config(
                        manifest_path,
                        logical_root,
                        root / "baseline",
                        parallel_workers=3,
                        expected_video_count=4,
                    )
                ),
                encoding="utf-8",
            )
            runtime_config_path.write_text(
                json.dumps(
                    non_all_training_config(
                        manifest_path,
                        logical_root,
                        root / "runtime",
                        parallel_workers=2,
                        expected_video_count=4,
                    )
                ),
                encoding="utf-8",
            )

            baseline_output = self.run_parallel_suite(baseline_config_path)
            shutil.rmtree(logical_root)
            runtime_output = self.run_parallel_suite(runtime_config_path, runtime_image_root=runtime_root)

            for policy_id in FROZEN_NON_ALL_FRAMES_POLICY_IDS:
                self.assertEqual(
                    (runtime_output / f"{policy_id}.jsonl").read_bytes(),
                    (baseline_output / f"{policy_id}.jsonl").read_bytes(),
                )
            summary = json.loads((runtime_output / "suite_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["image_roots"]["logical_image_root"], str(logical_root))
            self.assertEqual(summary["image_roots"]["runtime_image_root"], str(runtime_root.resolve()))

    def test_resume_reuses_only_common_complete_video_prefix_and_preserves_source(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manifest_path, image_root = write_vid_fixture(root, (2, 2, 2, 2, 2, 2))
            source_config_path = root / "source.json"
            baseline_config_path = root / "baseline.json"
            resume_config_path = root / "resume.json"
            source_config_path.write_text(
                json.dumps(
                    non_all_training_config(
                        manifest_path,
                        image_root,
                        root / "source-output",
                        parallel_workers=3,
                        expected_video_count=6,
                    )
                ),
                encoding="utf-8",
            )
            baseline_config_path.write_text(
                json.dumps(
                    non_all_training_config(
                        manifest_path,
                        image_root,
                        root / "baseline",
                        parallel_workers=3,
                        expected_video_count=6,
                    )
                ),
                encoding="utf-8",
            )
            resume_config_path.write_text(
                json.dumps(
                    non_all_training_config(
                        manifest_path,
                        image_root,
                        root / "resume",
                        parallel_workers=3,
                        expected_video_count=6,
                    )
                ),
                encoding="utf-8",
            )
            baseline_output = self.run_parallel_suite(baseline_config_path)
            source_stage, shards = source_staging_from_shards(
                source_config_path,
                complete_indices=(0,),
                partial_indices=(1,),
            )
            hidden_partial = source_stage / "shards" / ".shard-01.staging-test"
            first_partial_video_rows = shards[1].spans[0].frame_count
            policy_ids = tuple(FROZEN_NON_ALL_FRAMES_POLICY_IDS)
            truncate_jsonl(hidden_partial / f"{policy_ids[0]}.jsonl", first_partial_video_rows + 1)
            truncate_jsonl(hidden_partial / f"{policy_ids[1]}.jsonl", first_partial_video_rows, tail=b'{"truncated"')
            before_source_hashes = tree_sha256s(source_stage)

            stream = FlushCountingStringIO()
            with contextlib.redirect_stdout(stream):
                resumed_output = self.run_parallel_suite(
                    resume_config_path,
                    progress_log_seconds=60.0,
                    resume_source_staging_dir=source_stage,
                    resume_source_config=source_config_path,
                    resume_source_git_commit=TEST_GIT_COMMIT,
                )

            self.assertEqual(tree_sha256s(source_stage), before_source_hashes)
            for policy_id in FROZEN_NON_ALL_FRAMES_POLICY_IDS:
                self.assertEqual(
                    (resumed_output / f"{policy_id}.jsonl").read_bytes(),
                    (baseline_output / f"{policy_id}.jsonl").read_bytes(),
                )

            reused_videos = len(shards[0].spans) + 1
            reused_rows = shards[0].frame_count + first_partial_video_rows
            progress_pattern = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}[+-]\d{4} - (\d+)/6$")
            progress_counts = [
                int(match.group(1))
                for line in stream.getvalue().splitlines()
                if (match := progress_pattern.fullmatch(line)) is not None
            ]
            self.assertGreaterEqual(len(progress_counts), 2)
            self.assertEqual(progress_counts[0], reused_videos)
            self.assertEqual(progress_counts[-1], 6)

            summary = json.loads((resumed_output / "suite_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["source_row_count"], 12)
            self.assertEqual(summary["resume"]["source_staging_dir"], str(source_stage.resolve()))
            self.assertEqual(summary["resume"]["source_config"], str(source_config_path.resolve()))
            self.assertEqual(summary["resume"]["source_git_commit"], TEST_GIT_COMMIT)
            self.assertEqual(summary["resume"]["total_reused_video_count"], reused_videos)
            self.assertEqual(summary["resume"]["total_reused_row_count"], reused_rows)
            self.assertEqual(summary["resume"]["target_logical_image_root"], str(image_root))
            self.assertEqual(summary["resume"]["target_runtime_image_root"], str(image_root.resolve()))
            shard_resume = summary["resume"]["shards"]
            self.assertEqual([item["source_directory_kind"] for item in shard_resume], ["complete_shard", "partial_hidden_shard", "absent_shard"])
            self.assertEqual([item["reused_video_count"] for item in shard_resume], [2, 1, 0])
            self.assertEqual([item["reused_row_count"] for item in shard_resume], [4, 2, 0])
            partial_policy = shard_resume[1]["policies"][1]
            self.assertEqual(partial_policy["source_complete_video_count"], 1)
            self.assertEqual(partial_policy["copied_prefix_bytes"], len((hidden_partial / f"{policy_ids[1]}.jsonl").read_bytes()) - len(b'{"truncated"'))
            for policy_summary in summary["policies"]:
                baseline_summary = json.loads((baseline_output / "suite_summary.json").read_text(encoding="utf-8"))
                expected = next(item for item in baseline_summary["policies"] if item["policy_id"] == policy_summary["policy_id"])
                self.assertEqual(policy_summary["row_count"], expected["row_count"])
                self.assertEqual(policy_summary["selected_count"], expected["selected_count"])

    def test_resume_accepts_cross_root_same_manifest_content_and_preserves_source_rows(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_manifest, source_image_root = write_vid_fixture(root / "source", (2, 2, 2, 2))
            source_config_path = root / "source.json"
            source_config_path.write_text(
                json.dumps(
                    non_all_training_config(
                        source_manifest,
                        source_image_root,
                        root / "source-output",
                        parallel_workers=2,
                        expected_video_count=4,
                    )
                ),
                encoding="utf-8",
            )
            source_stage, shards = source_staging_from_shards(source_config_path, partial_indices=(0,))
            reused_rows = shards[0].frame_count

            target_data = root / "target-data"
            target_data.mkdir()
            target_manifest = target_data / source_manifest.name
            shutil.copy2(source_manifest, target_manifest)
            target_image_root = target_data / "images"
            shutil.copytree(source_image_root, target_image_root)
            target_config_path = root / "target.json"
            target_config_path.write_text(
                json.dumps(
                    non_all_training_config(
                        target_manifest,
                        target_image_root,
                        root / "target-output",
                        parallel_workers=3,
                        expected_video_count=4,
                    )
                ),
                encoding="utf-8",
            )
            source_manifest.unlink()

            plan = inspect_parallel_suite_resume_plan(
                load_suite_config(target_config_path),
                worker_count=1,
                resume_source_staging_dir=source_stage,
                resume_source_config=source_config_path,
                resume_source_git_commit=TEST_GIT_COMMIT,
            )
            self.assertEqual(plan["total_reused_video_count"], len(shards[0].spans))
            self.assertEqual(plan["total_reused_row_count"], reused_rows)
            self.assertEqual(plan["worker_count"], 1)
            self.assertEqual(len(plan["shards"]), 2)

            output = self.run_parallel_suite(
                target_config_path,
                worker_count=1,
                resume_source_staging_dir=source_stage,
                resume_source_config=source_config_path,
                resume_source_git_commit=TEST_GIT_COMMIT,
            )
            rows = [
                json.loads(line)
                for line in (output / f"{FROZEN_NON_ALL_FRAMES_POLICY_IDS[0]}.jsonl").read_text().splitlines()
            ]
            self.assertTrue(all(row["input_source_path"].startswith(str(source_image_root)) for row in rows[:reused_rows]))
            self.assertTrue(all(row["input_source_path"].startswith(str(target_image_root)) for row in rows[reused_rows:]))
            summary = json.loads((output / "suite_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["parallelization"]["worker_count"], 1)
            self.assertEqual(summary["parallelization"]["shard_count"], 2)

    def test_resume_rejects_cross_root_manifest_content_hash_and_policy_order_mismatches(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_manifest, source_image_root = write_vid_fixture(root / "source", (2, 2, 2, 2))
            source_config_path = root / "source.json"
            source_config_path.write_text(
                json.dumps(
                    non_all_training_config(
                        source_manifest,
                        source_image_root,
                        root / "source-output",
                        parallel_workers=2,
                        expected_video_count=4,
                    )
                ),
                encoding="utf-8",
            )
            source_stage, _ = source_staging_from_shards(source_config_path, partial_indices=(0,))

            target_manifest = root / "target.frames.jsonl"
            shutil.copy2(source_manifest, target_manifest)
            target_config = non_all_training_config(
                target_manifest,
                source_image_root,
                root / "target-output",
                parallel_workers=2,
                expected_video_count=4,
            )
            records = target_manifest.read_text(encoding="utf-8").splitlines()
            first = json.loads(records[0])
            first["annotation_count"] += 1
            records[0] = json.dumps(first)
            target_manifest.write_text("\n".join(records) + "\n", encoding="utf-8")
            target_config["expected_manifest_sha256"] = sha256_file(target_manifest)
            content_mismatch_config = root / "content-mismatch.json"
            content_mismatch_config.write_text(json.dumps(target_config), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "config identity mismatch for expected_manifest_sha256"):
                inspect_parallel_suite_resume_plan(
                    load_suite_config(content_mismatch_config),
                    resume_source_staging_dir=source_stage,
                    resume_source_config=source_config_path,
                    resume_source_git_commit=TEST_GIT_COMMIT,
                )

            shutil.copy2(source_manifest, target_manifest)
            order_mismatch = non_all_training_config(
                target_manifest,
                source_image_root,
                root / "order-output",
                parallel_workers=2,
                expected_video_count=4,
            )
            order_mismatch["policies"] = list(reversed(order_mismatch["policies"]))
            order_mismatch_config = root / "order-mismatch.json"
            order_mismatch_config.write_text(json.dumps(order_mismatch), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "frozen ordered set"):
                inspect_parallel_suite_resume_plan(
                    load_suite_config(order_mismatch_config),
                    resume_source_staging_dir=source_stage,
                    resume_source_config=source_config_path,
                    resume_source_git_commit=TEST_GIT_COMMIT,
                )

    def test_resume_plan_inspection_is_read_only_and_does_not_decode_images(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manifest_path, image_root = write_vid_fixture(root, (2, 2, 2, 2, 2, 2))
            config_path = root / "parallel.json"
            target_dir = root / "resume-inspection-output"
            config_path.write_text(
                json.dumps(
                    non_all_training_config(
                        manifest_path,
                        image_root,
                        target_dir,
                        parallel_workers=3,
                        expected_video_count=6,
                    )
                ),
                encoding="utf-8",
            )
            source_stage, shards = source_staging_from_shards(
                config_path,
                complete_indices=(0,),
                partial_indices=(1,),
            )
            partial_dir = source_stage / "shards" / ".shard-01.staging-test"
            first_partial_video_rows = shards[1].spans[0].frame_count
            policy_ids = tuple(FROZEN_NON_ALL_FRAMES_POLICY_IDS)
            truncate_jsonl(partial_dir / f"{policy_ids[0]}.jsonl", first_partial_video_rows + 1)
            truncate_jsonl(
                partial_dir / f"{policy_ids[1]}.jsonl",
                first_partial_video_rows,
                tail=b'{"truncated"',
            )
            before_source_hashes = tree_sha256s(source_stage)
            shutil.rmtree(image_root)

            plan = inspect_parallel_suite_resume_plan(
                load_suite_config(config_path),
                resume_source_staging_dir=source_stage,
                resume_source_config=config_path,
                resume_source_git_commit=TEST_GIT_COMMIT,
            )

            self.assertEqual(plan["total_reused_video_count"], 3)
            self.assertEqual(plan["total_reused_row_count"], 6)
            self.assertEqual(
                [item["source_directory_kind"] for item in plan["shards"]],
                ["complete_shard", "partial_hidden_shard", "absent_shard"],
            )
            self.assertEqual([item["reused_video_count"] for item in plan["shards"]], [2, 1, 0])
            self.assertEqual([item["boundary_source_line"] for item in plan["shards"]], [4, 6, 8])
            self.assertEqual(
                [item["boundary_video_id"] for item in plan["shards"]],
                ["ILSVRC2015_train_00000001", "ILSVRC2015_train_00000002", None],
            )
            self.assertEqual(tree_sha256s(source_stage), before_source_hashes)
            self.assertFalse(target_dir.exists())
            self.assertEqual(list(root.glob(".resume-inspection-output.parallel-staging-*")), [])

    def test_resume_plan_inspection_rejects_malformed_source_without_publication(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manifest_path, image_root = write_vid_fixture(root, (2, 2, 2, 2))
            config_path = root / "parallel.json"
            target_dir = root / "resume-inspection-output"
            config_path.write_text(
                json.dumps(
                    non_all_training_config(
                        manifest_path,
                        image_root,
                        target_dir,
                        parallel_workers=2,
                        expected_video_count=4,
                    )
                ),
                encoding="utf-8",
            )
            source_stage, _ = source_staging_from_shards(config_path, partial_indices=(0,))
            policy_path = (
                source_stage
                / "shards"
                / ".shard-00.staging-test"
                / f"{FROZEN_NON_ALL_FRAMES_POLICY_IDS[0]}.jsonl"
            )
            contents = policy_path.read_bytes()
            first_newline = contents.index(b"\n")
            policy_path.write_bytes(b"not-json\n" + contents[first_newline + 1 :])
            before_source_hashes = tree_sha256s(source_stage)
            shutil.rmtree(image_root)

            with self.assertRaisesRegex(ValueError, "invalid non-final resume source JSONL"):
                inspect_parallel_suite_resume_plan(
                    load_suite_config(config_path),
                    resume_source_staging_dir=source_stage,
                    resume_source_config=config_path,
                    resume_source_git_commit=TEST_GIT_COMMIT,
                )

            self.assertEqual(tree_sha256s(source_stage), before_source_hashes)
            self.assertFalse(target_dir.exists())
            self.assertEqual(list(root.glob(".resume-inspection-output.parallel-staging-*")), [])

    def test_resume_plan_cli_prints_exact_plan_and_rejects_off_by_one_total(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manifest_path, image_root = write_vid_fixture(root, (2, 2, 2, 2))
            config_path = root / "parallel.json"
            target_dir = root / "resume-inspection-output"
            config_path.write_text(
                json.dumps(
                    non_all_training_config(
                        manifest_path,
                        image_root,
                        target_dir,
                        parallel_workers=2,
                        expected_video_count=4,
                    )
                ),
                encoding="utf-8",
            )
            source_stage, shards = source_staging_from_shards(config_path, complete_indices=(0,))
            expected_videos = len(shards[0].spans)
            expected_rows = shards[0].frame_count
            shutil.rmtree(image_root)
            arguments = [
                "--config",
                str(config_path),
                "--workers",
                "2",
                "--inspect-resume-plan",
                "--resume-source-staging-dir",
                str(source_stage),
                "--resume-source-config",
                str(config_path),
                "--resume-source-git-commit",
                TEST_GIT_COMMIT,
            ]

            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                parallel_cli_main(
                    arguments
                    + [
                        "--expected-resume-videos",
                        str(expected_videos),
                        "--expected-resume-rows",
                        str(expected_rows),
                    ]
                )
            plan = json.loads(stream.getvalue())
            self.assertEqual(plan["total_reused_video_count"], expected_videos)
            self.assertEqual(plan["total_reused_row_count"], expected_rows)

            with self.assertRaisesRegex(SystemExit, "resume plan totals mismatch"):
                parallel_cli_main(
                    arguments
                    + [
                        "--expected-resume-videos",
                        str(expected_videos + 1),
                        "--expected-resume-rows",
                        str(expected_rows),
                    ]
                )

            self.assertFalse(target_dir.exists())
            self.assertEqual(list(root.glob(".resume-inspection-output.parallel-staging-*")), [])

    def test_resume_rejects_row_provenance_mismatch_and_ambiguous_source(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manifest_path, image_root = write_vid_fixture(root, (2, 2, 2, 2))
            config_path = root / "parallel.json"
            config_path.write_text(
                json.dumps(
                    non_all_training_config(
                        manifest_path,
                        image_root,
                        root / "resume",
                        parallel_workers=2,
                        expected_video_count=4,
                    )
                ),
                encoding="utf-8",
            )
            source_stage, _ = source_staging_from_shards(config_path, partial_indices=(0,))
            hidden_partial = source_stage / "shards" / ".shard-00.staging-test"
            policy_path = hidden_partial / f"{FROZEN_NON_ALL_FRAMES_POLICY_IDS[0]}.jsonl"
            rows = policy_path.read_text(encoding="utf-8").splitlines()
            first = json.loads(rows[0])
            first["policy_id"] = "foreign_policy"
            rows[0] = json.dumps(first, sort_keys=True, allow_nan=False, separators=(",", ":"))
            policy_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
            before_source_hashes = tree_sha256s(source_stage)

            with self.assertRaisesRegex(ValueError, "provenance/order mismatch"):
                self.run_parallel_suite(
                    config_path,
                    resume_source_staging_dir=source_stage,
                    resume_source_config=config_path,
                    resume_source_git_commit=TEST_GIT_COMMIT,
                )
            self.assertEqual(tree_sha256s(source_stage), before_source_hashes)
            self.assertFalse((root / "resume").exists())

            (source_stage / "shards" / ".shard-00.staging-other").mkdir()
            with self.assertRaisesRegex(ValueError, "ambiguous partial artifacts"):
                self.run_parallel_suite(
                    config_path,
                    resume_source_staging_dir=source_stage,
                    resume_source_config=config_path,
                    resume_source_git_commit=TEST_GIT_COMMIT,
                )

    def test_resume_requires_all_source_identity_arguments(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manifest_path, image_root = write_vid_fixture(root, (1, 1))
            config_path = root / "parallel.json"
            config_path.write_text(
                json.dumps(
                    non_all_training_config(
                        manifest_path,
                        image_root,
                        root / "resume",
                        parallel_workers=2,
                        expected_video_count=2,
                    )
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "must be provided together"):
                self.run_parallel_suite(config_path, resume_source_staging_dir=root / "source")

    def test_resume_worker_failure_prevents_publication_and_preserves_source(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manifest_path, image_root = write_vid_fixture(root, (2, 2, 2, 2, 2, 2))
            config_path = root / "parallel.json"
            config_path.write_text(
                json.dumps(
                    non_all_training_config(
                        manifest_path,
                        image_root,
                        root / "resume-fail",
                        parallel_workers=3,
                        expected_video_count=6,
                    )
                ),
                encoding="utf-8",
            )
            source_stage, _ = source_staging_from_shards(config_path, complete_indices=(0,), partial_indices=(1,))
            before_source_hashes = tree_sha256s(source_stage)
            original_run_shard = parallel_module._run_shard

            def fail_last_worker(task: ShardTask) -> object:
                if task.shard.index == 2:
                    raise RuntimeError("injected worker failure")
                return original_run_shard(task)

            with (
                patch("keyframe.policy_suite_parallel.ProcessPoolExecutor", InlineExecutor),
                patch("keyframe.policy_suite_parallel.wait", wait_one_inline),
                patch("keyframe.policy_suite_parallel._run_shard", fail_last_worker),
            ):
                with self.assertRaisesRegex(RuntimeError, "injected worker failure"):
                    self.run_parallel_suite(
                        config_path,
                        resume_source_staging_dir=source_stage,
                        resume_source_config=config_path,
                        resume_source_git_commit=TEST_GIT_COMMIT,
                    )

            self.assertEqual(tree_sha256s(source_stage), before_source_hashes)
            self.assertFalse((root / "resume-fail").exists())
            self.assertEqual(list(root.glob(".resume-fail.parallel-staging-*")), [])


if __name__ == "__main__":
    unittest.main()
