from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from keyframe.input_adapter import ManifestAdapter, sha256_file
from keyframe.policy_suite import FROZEN_NON_ALL_FRAMES_POLICY_IDS, load_suite_config, run_suite
from keyframe.policy_suite_parallel import _validate_manifest_layout, partition_video_spans, run_parallel_suite


TEST_GIT_COMMIT = "4" * 40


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


class PolicySuiteParallelTest(unittest.TestCase):
    def run_serial_suite(self, config_path: Path) -> Path:
        config = load_suite_config(config_path)
        with patch("keyframe.policy_suite.capture_launch_git_commit", return_value=TEST_GIT_COMMIT):
            return run_suite(config)

    def run_parallel_suite(self, config_path: Path) -> Path:
        config = load_suite_config(config_path)
        with patch("keyframe.policy_suite_parallel.capture_launch_git_commit", return_value=TEST_GIT_COMMIT):
            return run_parallel_suite(config)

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
            parallel_output = self.run_parallel_suite(parallel_config_path)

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

            with self.assertRaisesRegex(ValueError, "cannot read manifest image"):
                self.run_parallel_suite(config_path)
            self.assertFalse(output_dir.exists())
            self.assertEqual(list(root.glob(".failed.parallel-staging-*")), [])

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


if __name__ == "__main__":
    unittest.main()
