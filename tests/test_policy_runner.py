from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import peakutils
import polars as pl

from generate_keyframe_list import write_selected_frame_lists
from keyframe.input_adapter import FrameMetadata, FramePacket, ManifestAdapter, sha256_file
from keyframe.keyframe_diff_peak import (
    convert_frame_to_grayscale,
    legacy_diffpeak_difference_curve,
    legacy_diffpeak_peak_indices,
)
from keyframe.policy_cli import main as policy_cli_main
from keyframe.policy_runner import (
    SSIM_FRAME2FRAME_POLICY_SCHEMA_VERSION,
    PolicySpec,
    build_config_sha256,
    iter_policy_rows,
    policy_algorithm_metadata,
    run_policy,
)
from keyframe.policy_suite import (
    FROZEN_NON_ALL_FRAMES_POLICY_IDS,
    FROZEN_POLICY_IDS,
    FROZEN_SSIM_FRAME2FRAME_POLICY_IDS,
    LaunchGitProvenance,
    SuiteConfig,
    SuiteDecisionEngine,
    load_suite_config,
    run_suite,
)


MANIFEST_SHA256 = "a" * 64
TEST_GIT_COMMIT = "1" * 40


def packet(video_id: str, frame_index: int, value: int, image_id: int | None = None) -> FramePacket:
    resolved_image_id = image_id if image_id is not None else 100000 + sum(map(ord, video_id)) * 100 + frame_index
    return FramePacket(
        frame=np.full((32, 32, 3), value, dtype=np.uint8),
        metadata=FrameMetadata(
            dataset="imagenet_vid",
            split="val",
            video_id=video_id,
            frame_id=f"{frame_index:06d}",
            image_id=resolved_image_id,
            frame_index=frame_index,
            timestamp_ms=frame_index * 1000.0 / 30.0,
            fps=30.0,
            file_name=f"{video_id}/{frame_index:06d}.jpg",
            source_path=f"/fixtures/{video_id}/{frame_index:06d}.jpg",
            manifest_sha256=MANIFEST_SHA256,
        ),
    )


def image_packet(video_id: str, frame_index: int, frame: np.ndarray, image_id: int | None = None) -> FramePacket:
    base = packet(video_id, frame_index, 0, image_id=image_id)
    return FramePacket(frame=frame.copy(), metadata=base.metadata)


def patterned_frame(block_size: int) -> np.ndarray:
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    if block_size:
        frame[:block_size, :block_size] = 255
    return frame


def old_reference_diffpeak(frames: list[np.ndarray], threshold: float) -> tuple[list[int], list[bool]]:
    last_frame: np.ndarray | None = None
    scores: list[int] = []
    for frame in frames:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, None, fx=1, fy=1, interpolation=cv2.INTER_AREA)
        blur_gray = cv2.GaussianBlur(gray, (9, 9), 0.0)
        if last_frame is None:
            last_frame = blur_gray
        diff = cv2.subtract(blur_gray, last_frame)
        scores.append(int(cv2.countNonZero(diff)))

    keyframe = [False] * len(scores)
    if keyframe:
        keyframe[0] = True
    if scores:
        y = np.array(scores)
        base = peakutils.baseline(y, 2)
        for index in peakutils.indexes(y - base, threshold, min_dist=1):
            keyframe[int(index)] = True
    return scores, keyframe


def frozen_suite_config(
    manifest: Path,
    image_root: Path,
    output_dir: Path,
    *,
    seed: int = 42,
    dataset: str = "ua_detrac",
    split: str = "dev_val",
    expected_manifest_sha256: str | None = None,
    expected_row_count: int | None = None,
) -> dict[str, object]:
    config: dict[str, object] = {
        "schema_version": "aye-edge-keyframe-suite-config-v1",
        "suite_id": f"test_{dataset}_{split}_frozen_suite",
        "manifest": str(manifest),
        "image_root": str(image_root),
        "dataset": dataset,
        "split": split,
        "output_dir": str(output_dir),
        "seed": seed,
        "policies": [
            {"family": "all_frames", "value": None},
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
    if expected_manifest_sha256 is not None:
        config["expected_manifest_sha256"] = expected_manifest_sha256
    if expected_row_count is not None:
        config["expected_row_count"] = expected_row_count
    return config


def ssim_frame2frame_suite_config(
    manifest: Path,
    image_root: Path,
    output_dir: Path,
    *,
    dataset: str,
    split: str,
) -> dict[str, object]:
    config = frozen_suite_config(
        manifest,
        image_root,
        output_dir,
        dataset=dataset,
        split=split,
    )
    config["suite_id"] = f"test_{dataset}_{split}_ssim_frame2frame"
    config["policies"] = [
        {"family": "ssim_frame2frame", "value": 0.5},
        {"family": "ssim_frame2frame", "value": 0.6},
        {"family": "ssim_frame2frame", "value": 0.7},
    ]
    return config


def run_suite_with_clean_git(config: SuiteConfig, *, output_dir: Path | None = None) -> Path:
    with patch(
        "keyframe.policy_suite.capture_launch_git_provenance",
        return_value=LaunchGitProvenance(commit=TEST_GIT_COMMIT, status_porcelain=""),
    ):
        return run_suite(config, output_dir=output_dir)


def write_ua_fixture(root: Path, *, include_gap: bool = False) -> tuple[Path, Path]:
    image_root = root / "images"
    manifest_path = root / "frames.dev_val.jsonl"
    records = []
    image_id = 1
    # The first sequence makes SSIM and interval policies exercise nontrivial rows.
    sequences = ((9, (0, 102, 153, 204)), (10, (0, 30, 60)))
    for video_id, values in sequences:
        for frame_index, value in enumerate(values):
            relative_path = Path(f"MVI_{video_id:05d}") / f"img{frame_index + 1:05d}.jpg"
            image_path = image_root / relative_path
            image_path.parent.mkdir(parents=True, exist_ok=True)
            if not include_gap or not (video_id == 9 and frame_index == 1):
                record_frame_index = frame_index + 1 if include_gap and video_id == 9 else frame_index
                records.append(
                    {
                        "id": image_id,
                        "file_name": relative_path.as_posix(),
                        "video_id": video_id,
                        "frame_id": frame_index + 1,
                        "frame_index": record_frame_index,
                        "sequence_name": f"MVI_{video_id:05d}",
                        "frame_rate": 25,
                    }
                )
            image_id += 1
            written = cv2.imwrite(str(image_path), np.full((32, 32, 3), value, dtype=np.uint8))
            if not written:
                raise AssertionError(f"cannot write fixture image: {image_path}")
    manifest_path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    return manifest_path, image_root


class PolicyRunnerTest(unittest.TestCase):
    def test_frozen_policy_suite_has_complete_deterministic_coverage(self) -> None:
        packets = [packet("video_a", index, index * 20) for index in range(3)]
        packets += [packet("video_b", index, index * 20) for index in range(3)]
        specs = [PolicySpec("all_frames")]
        specs += [PolicySpec("fixed_interval", float(value)) for value in (2, 4, 8)]
        specs += [PolicySpec("ssim", value) for value in (0.5, 0.6, 0.7)]
        specs += [PolicySpec("reducto_diffpeak", value) for value in (0.3, 0.5, 0.7)]

        for spec in specs:
            rows = run_policy(packets, spec)
            self.assertEqual(len(rows), len(packets))
            self.assertEqual(rows, run_policy(packets, spec))
            self.assertEqual([row["frame_index"] for row in rows], [packet.metadata.frame_index for packet in packets])
            for video_id in ("video_a", "video_b"):
                first = next(row for row in rows if row["video_id"] == video_id and row["frame_index"] == 0)
                self.assertTrue(first["selected"])
                self.assertEqual(first["reason"], "first_frame")
            self.assertTrue(all(row["seed"] == 42 for row in rows))
            self.assertTrue(all(row["manifest_sha256"] == MANIFEST_SHA256 for row in rows))

    def test_similarity_policies_update_only_after_selection(self) -> None:
        packets = [packet("video_a", 0, 0), packet("video_a", 1, 120), packet("video_a", 2, 130)]
        ssim_rows = run_policy(packets, PolicySpec("ssim", 0.7))
        self.assertEqual([row["selected"] for row in ssim_rows], [True, True, False])

    def test_ssim_frame2frame_selects_first_frame_and_advances_after_skips(self) -> None:
        packets = [packet("video_a", frame_index, value) for frame_index, value in enumerate((0, 1, 2, 3))]
        rows = run_policy(packets, PolicySpec("ssim_frame2frame", 0.7))

        self.assertEqual([row["selected"] for row in rows], [True, False, False, False])
        self.assertEqual(rows[0]["reason"], "first_frame")
        self.assertGreater(rows[2]["score"], 0.7)
        self.assertEqual(rows[2]["comparison_reference"], "previous_source_frame")
        self.assertEqual(rows[2]["reference_update"], "every_source_frame")

    def test_ssim_frame2frame_is_causal(self) -> None:
        prefix = [packet("video_a", frame_index, value) for frame_index, value in enumerate((0, 1, 2))]
        changed_future = prefix + [packet("video_a", 3, 255)]
        spec = PolicySpec("ssim_frame2frame", 0.7)

        self.assertEqual(run_policy(prefix, spec), run_policy(changed_future, spec)[: len(prefix)])

    def test_ssim_frame2frame_has_distinct_identity_and_metadata(self) -> None:
        static_spec = PolicySpec("ssim", 0.7)
        frame2frame_spec = PolicySpec("ssim_frame2frame", 0.7)
        metadata = policy_algorithm_metadata(frame2frame_spec)
        rows = run_policy([packet("video_a", 0, 0), packet("video_a", 1, 1)], frame2frame_spec)

        self.assertEqual(frame2frame_spec.policy_id, "ssim_frame2frame_0.7")
        self.assertNotEqual(frame2frame_spec.policy_id, static_spec.policy_id)
        self.assertNotEqual(build_config_sha256(frame2frame_spec), build_config_sha256(static_spec))
        self.assertEqual(metadata["policy_semantics_schema_version"], SSIM_FRAME2FRAME_POLICY_SCHEMA_VERSION)
        self.assertEqual(metadata["reference"], "previous_source_frame")
        self.assertEqual(metadata["reference_update"], "every_source_frame")
        self.assertTrue(all(row["policy_family"] == "ssim_frame2frame" for row in rows))
        self.assertTrue(all(row["policy_semantics_schema_version"] == SSIM_FRAME2FRAME_POLICY_SCHEMA_VERSION for row in rows))

    def test_static_ssim_behavior_and_config_hash_are_unchanged(self) -> None:
        packets = [packet("video_a", frame_index, value) for frame_index, value in enumerate((0, 1, 2, 3))]
        rows = run_policy(packets, PolicySpec("ssim", 0.7))

        self.assertEqual([row["selected"] for row in rows], [True, False, True, False])
        self.assertEqual(
            build_config_sha256(PolicySpec("ssim", 0.7)),
            "941fc30c6589ee967c7c70eb79846c5e758e53372da692674c3b8e9c37ae2221",
        )
        self.assertTrue(all("policy_semantics_schema_version" not in row for row in rows))

    def test_diffpeak_threshold_is_peakutils_relative_not_absolute(self) -> None:
        scores = [0, 2, 0, 5, 0, 10, 0]
        y = np.array(scores, dtype=float)
        detrended = y - peakutils.baseline(y, 2)

        self.assertEqual(legacy_diffpeak_peak_indices(scores, 0.3).tolist(), [3, 5])
        self.assertEqual(peakutils.indexes(detrended, 0.3, min_dist=1, thres_abs=True).tolist(), [1, 3, 5])

    def test_diffpeak_difference_curve_keeps_first_frame_reference(self) -> None:
        frames = [patterned_frame(size) for size in (0, 1, 1)]
        scores = legacy_diffpeak_difference_curve(frames)
        _, first_blur = convert_frame_to_grayscale(frames[0])
        _, second_blur = convert_frame_to_grayscale(frames[1])
        _, third_blur = convert_frame_to_grayscale(frames[2])
        fixed_reference_third = int(cv2.countNonZero(cv2.subtract(third_blur, first_blur)))
        previous_reference_third = int(cv2.countNonZero(cv2.subtract(third_blur, second_blur)))

        self.assertEqual(scores[0], 0)
        self.assertEqual(scores[2], fixed_reference_third)
        self.assertNotEqual(scores[2], previous_reference_third)

    def test_diffpeak_policy_matches_old_whole_video_reference(self) -> None:
        frames = [patterned_frame(size) for size in (0, 4, 0, 10, 0, 2, 0)]
        packets = [image_packet("video_a", index, frame) for index, frame in enumerate(frames)]
        expected_scores, expected_selected = old_reference_diffpeak(frames, 0.3)
        rows = run_policy(packets, PolicySpec("reducto_diffpeak", 0.3))

        self.assertEqual([row["score"] for row in rows], [float(score) for score in expected_scores])
        self.assertEqual([row["selected"] for row in rows], expected_selected)
        self.assertEqual(rows[0]["reason"], "first_frame")
        self.assertTrue(all(row["reason"].startswith("whole_video_peakutils") for row in rows[1:]))

    def test_no_future_frame_can_change_prior_decisions(self) -> None:
        prefix = [packet("video_a", 0, 0), packet("video_a", 1, 120), packet("video_a", 2, 130)]
        changed_future = prefix + [packet("video_a", 3, 255)]
        self.assertEqual(run_policy(prefix, PolicySpec("ssim", 0.7)), run_policy(changed_future, PolicySpec("ssim", 0.7))[: len(prefix)])

    def test_empty_and_gapped_inputs_are_explicit(self) -> None:
        self.assertEqual(run_policy([], PolicySpec("all_frames")), [])
        with self.assertRaisesRegex(ValueError, "one of"):
            PolicySpec("fixed_interval", 3.0)
        with self.assertRaisesRegex(ValueError, "one of"):
            PolicySpec("ssim", 0.4)
        with self.assertRaisesRegex(ValueError, "contiguous"):
            run_policy([packet("video_a", 1, 0)], PolicySpec("all_frames"))

    def test_video_blocks_and_image_ids_are_validated_without_lexical_ordering(self) -> None:
        numeric_transition = [packet("9", 0, 0, 9), packet("9", 1, 20, 10), packet("10", 0, 0, 11)]
        self.assertEqual(len(run_policy(numeric_transition, PolicySpec("all_frames"))), 3)
        with self.assertRaisesRegex(ValueError, "contiguous block"):
            run_policy(numeric_transition + [packet("9", 2, 40, 12)], PolicySpec("all_frames"))
        duplicate_id = FramePacket(
            frame=packet("other", 0, 0, 11).frame,
            metadata=replace(packet("other", 0, 0, 11).metadata, image_id=9),
        )
        with self.assertRaisesRegex(ValueError, "duplicate image_id"):
            run_policy([packet("9", 0, 0, 9), duplicate_id], PolicySpec("all_frames"))

    def test_normalized_v1_manifest_remains_supported(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            image_root = root / "images"
            manifest_path = root / "frames.jsonl"
            output_path = root / "decisions.jsonl"
            records = []
            for index, value in enumerate((0, 120, 130)):
                relative_path = Path("video_a") / f"{index:06d}.jpg"
                image_path = image_root / relative_path
                image_path.parent.mkdir(parents=True, exist_ok=True)
                self.assertTrue(cv2.imwrite(str(image_path), np.full((32, 32, 3), value, dtype=np.uint8)))
                records.append(
                    {
                        "schema_version": "aye-edge-video-v1",
                        "dataset": "imagenet_vid",
                        "split": "val",
                        "video_id": "video_a",
                        "frame_id": f"{index:06d}",
                        "image_id": index + 1,
                        "frame_index": index,
                        "source_frame_number": index,
                        "file_name": relative_path.as_posix(),
                        "width": 32,
                        "height": 32,
                        "fps": 30.0,
                        "timestamp_ms": index * 1000.0 / 30.0,
                        "annotation_count": 0,
                        "category_protocol": "vid_30_class",
                        "manifest_sha256": "obsolete-row-hash",
                    }
                )
            manifest_path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
            policy_cli_main(
                [
                    "--manifest",
                    str(manifest_path),
                    "--image-root",
                    str(image_root),
                    "--output",
                    str(output_path),
                    "--policy",
                    "ssim",
                    "--value",
                    "0.7",
                ]
            )
            rows = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[0]["schema_version"], "aye-edge-video-v1")
            self.assertEqual(rows[0]["frame_id"], "000000")
            self.assertEqual(rows[0]["input_file_name"], "video_a/000000.jpg")
            self.assertEqual(rows[0]["input_fps"], 30.0)
            self.assertEqual(rows[0]["input_source_path"], str(image_root / "video_a/000000.jpg"))
            self.assertEqual([row["selected"] for row in rows], [True, True, False])
            self.assertEqual(rows[0]["manifest_sha256"], sha256_file(manifest_path))
            self.assertEqual(list(ManifestAdapter(manifest_path, image_root).iter_packets())[0].metadata.video_id, "video_a")

    def test_converter_vid_and_ua_rows_are_streamed_and_normalized(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            image_root = root / "images"
            vid_manifest = root / "vid.jsonl"
            ua_manifest = root / "ua.jsonl"
            vid_rows = [
                {"id": 90, "file_name": "val/seq9/000000.JPEG", "width": 32, "height": 32, "video_id": 9, "frame_id": 0, "frame_index": 0, "sequence_name": "seq9"},
                {"id": 91, "file_name": "val/seq9/000001.JPEG", "width": 32, "height": 32, "video_id": 9, "frame_id": 1, "frame_index": 1, "sequence_name": "seq9"},
                {"id": 100, "file_name": "val/seq10/000000.JPEG", "width": 32, "height": 32, "video_id": 10, "frame_id": 0, "frame_index": 0, "sequence_name": "seq10"},
            ]
            ua_rows = [
                {"id": 201, "file_name": "MVI_20032/img00001.jpg", "width": 32, "height": 32, "video_id": 9, "frame_id": 1, "frame_index": 0, "sequence_name": "MVI_20032", "frame_rate": 25},
                {"id": 202, "file_name": "MVI_20032/img00002.jpg", "width": 32, "height": 32, "video_id": 10, "frame_id": 1, "frame_index": 0, "sequence_name": "MVI_20033", "frame_rate": 25},
            ]
            for index, row in enumerate(vid_rows + ua_rows):
                path = image_root / row["file_name"]
                path.parent.mkdir(parents=True, exist_ok=True)
                self.assertTrue(cv2.imwrite(str(path), np.full((32, 32, 3), index * 20, dtype=np.uint8)))
            vid_manifest.write_text("".join(json.dumps(row) + "\n" for row in vid_rows), encoding="utf-8")
            ua_manifest.write_text("".join(json.dumps(row) + "\n" for row in ua_rows), encoding="utf-8")

            with patch.object(Path, "read_text", side_effect=AssertionError("adapter must stream, not read_text")):
                vid_adapter = ManifestAdapter(vid_manifest, image_root, dataset="imagenet_vid", split="val")
                vid_packets = list(vid_adapter.iter_packets())
            ua_adapter = ManifestAdapter(ua_manifest, image_root, dataset="ua_detrac", split="dev_val")
            ua_packets = list(ua_adapter.iter_packets())

            self.assertEqual([item.metadata.image_id for item in vid_packets], [90, 91, 100])
            self.assertEqual([item.metadata.video_id for item in vid_packets], ["9", "9", "10"])
            self.assertEqual(vid_packets[1].metadata.frame_id, "1")
            self.assertEqual(vid_packets[1].metadata.fps, 30.0)
            self.assertAlmostEqual(vid_packets[1].metadata.timestamp_ms, 1000.0 / 30.0)
            self.assertTrue(all(item.metadata.manifest_sha256 == sha256_file(vid_manifest) for item in vid_packets))
            self.assertEqual([item.metadata.fps for item in ua_packets], [25.0, 25.0])
            self.assertEqual(ua_packets[0].metadata.frame_id, "1")
            self.assertAlmostEqual(ua_packets[1].metadata.timestamp_ms, 0.0)
            self.assertEqual(len(list(iter_policy_rows(iter(vid_packets), PolicySpec("all_frames")))), 3)
            converter_output = root / "converter-decisions.jsonl"
            policy_cli_main(
                [
                    "--manifest", str(ua_manifest), "--image-root", str(image_root),
                    "--dataset", "ua_detrac", "--split", "dev_val", "--output", str(converter_output),
                    "--policy", "all_frames",
                ]
            )
            converter_rows = [json.loads(line) for line in converter_output.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["image_id"] for row in converter_rows], [201, 202])
            self.assertTrue(all(row["manifest_sha256"] == sha256_file(ua_manifest) for row in converter_rows))
            with self.assertRaisesRegex(ValueError, "explicit dataset and split"):
                list(ManifestAdapter(vid_manifest, image_root).iter_packets())

    def test_legacy_list_generator_reads_its_diffpeak_input(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "diffpeak.parquet"
            pl.DataFrame(
                {
                    "idx": [4, 7],
                    "video": ["diff_video", "other_video"],
                    "threshold": [0.3, 0.5],
                    "keyframe": [True, True],
                }
            ).write_parquet(source)
            counts = write_selected_frame_lists(source, root / "output", [0.3, 0.5, 0.7])
            self.assertEqual(counts, {0.3: 1, 0.5: 1, 0.7: 0})
            self.assertEqual(json.loads((root / "output/threshold_0.30.json").read_text()), ["diff_video_0004.jpg"])


class PolicySuiteTest(unittest.TestCase):
    def test_suite_matches_single_policy_rows_with_one_decode_per_source_frame(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manifest_path, image_root = write_ua_fixture(root)
            config_path = root / "suite.json"
            output_dir = root / "suite-output"
            config_path.write_text(json.dumps(frozen_suite_config(manifest_path, image_root, output_dir)), encoding="utf-8")
            config = load_suite_config(config_path)

            original_imread = cv2.imread
            with patch("keyframe.input_adapter.cv2.imread", wraps=original_imread) as read_image:
                run_suite_with_clean_git(config)
            self.assertEqual(read_image.call_count, 7)
            self.assertEqual({path.stem for path in output_dir.glob("*.jsonl")}, set(FROZEN_POLICY_IDS))

            for policy_id in FROZEN_POLICY_IDS:
                if policy_id == "all_frames":
                    cli_args = ["--policy", "all_frames"]
                elif policy_id.startswith("fixed_interval_"):
                    cli_args = ["--policy", "fixed_interval", "--value", policy_id.rsplit("_", 1)[1]]
                elif policy_id.startswith("reducto_diffpeak_"):
                    cli_args = ["--policy", "reducto_diffpeak", "--value", policy_id.rsplit("_", 1)[1]]
                else:
                    cli_args = ["--policy", "ssim", "--value", policy_id.rsplit("_", 1)[1]]
                single_output = root / f"single-{policy_id}.jsonl"
                policy_cli_main(
                    [
                        "--manifest", str(manifest_path), "--image-root", str(image_root),
                        "--dataset", "ua_detrac", "--split", "dev_val", "--output", str(single_output),
                        *cli_args,
                    ]
                )
                self.assertEqual((output_dir / f"{policy_id}.jsonl").read_bytes(), single_output.read_bytes())

            diffpeak_03 = [json.loads(line) for line in (output_dir / "reducto_diffpeak_0.3.jsonl").read_text().splitlines()]
            first_video_frames = [
                cv2.imread(str(image_root / "MVI_00009" / f"img{frame_index + 1:05d}.jpg"))
                for frame_index in range(4)
            ]
            self.assertTrue(all(frame is not None for frame in first_video_frames))
            expected_scores, expected_selected = old_reference_diffpeak(first_video_frames, 0.3)
            self.assertEqual([row["score"] for row in diffpeak_03[:4]], [float(score) for score in expected_scores])
            self.assertEqual([row["selected"] for row in diffpeak_03[:4]], expected_selected)

            summary = json.loads((output_dir / "suite_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["source_manifest_sha256"], sha256_file(manifest_path))
            self.assertEqual(summary["source_config_sha256"], sha256_file(config_path))
            self.assertEqual(summary["git_commit"], TEST_GIT_COMMIT)
            self.assertEqual(summary["policy_count"], 10)
            diffpeak_summary = next(item for item in summary["policies"] if item["policy_id"] == "reducto_diffpeak_0.3")
            self.assertEqual(diffpeak_summary["algorithm"]["selection_scope"], "whole_video")
            self.assertEqual(diffpeak_summary["algorithm"]["reference"], "fixed_first_frame_per_video")
            self.assertEqual(diffpeak_summary["algorithm"]["threshold_semantics"], "PeakUtils relative normalized threshold")
            self.assertTrue(all(item["row_count"] == 7 for item in summary["policies"]))
            self.assertTrue(all(item["output_sha256"] == sha256_file(output_dir / item["output_file"]) for item in summary["policies"]))

    def test_suite_summary_reports_the_selected_ssim_reference_rule(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manifest_path, image_root = write_ua_fixture(root)
            static_config_path = root / "static-suite.json"
            f2f_config_path = root / "f2f-suite.json"
            static_config_path.write_text(
                json.dumps(frozen_suite_config(manifest_path, image_root, root / "static-output")),
                encoding="utf-8",
            )
            f2f_config_path.write_text(
                json.dumps(
                    ssim_frame2frame_suite_config(
                        manifest_path,
                        image_root,
                        root / "f2f-output",
                        dataset="ua_detrac",
                        split="dev_val",
                    )
                ),
                encoding="utf-8",
            )

            static_output = run_suite_with_clean_git(load_suite_config(static_config_path))
            f2f_output = run_suite_with_clean_git(load_suite_config(f2f_config_path))
            static_contract = json.loads((static_output / "suite_summary.json").read_text(encoding="utf-8"))["decode_contract"]
            f2f_contract = json.loads((f2f_output / "suite_summary.json").read_text(encoding="utf-8"))["decode_contract"]

            self.assertEqual(static_contract["streaming_causal_reference"], "SSIM uses most_recently_selected_keyframe")
            self.assertNotIn("streaming_causal_reference_update", static_contract)
            self.assertEqual(f2f_contract["streaming_causal_reference"], "previous_source_frame")
            self.assertEqual(f2f_contract["streaming_causal_reference_update"], "every_source_frame")

    def test_suite_is_deterministic_and_engine_keeps_only_policy_references(self) -> None:
        with self.assertRaisesRegex(ValueError, "whole-video policies"):
            SuiteDecisionEngine([PolicySpec("ssim", 0.5), PolicySpec("reducto_diffpeak", 0.3)])

        engine = SuiteDecisionEngine([PolicySpec("ssim", 0.5)])
        for frame_index in range(100):
            engine.process(packet("state", frame_index, (frame_index * 17) % 256, image_id=frame_index + 1))
            self.assertLessEqual(engine.image_policy_reference_count, engine.image_policy_count)
            self.assertLessEqual(engine.image_policy_reference_count, 1)
        engine.process(packet("next", 0, 0, image_id=101))
        self.assertEqual(engine.image_policy_reference_count, 1)

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manifest_path, image_root = write_ua_fixture(root)
            config_path = root / "suite.json"
            config_path.write_text(json.dumps(frozen_suite_config(manifest_path, image_root, root / "configured-output")), encoding="utf-8")
            config = load_suite_config(config_path)
            first = run_suite_with_clean_git(config, output_dir=root / "first")
            second = run_suite_with_clean_git(config, output_dir=root / "second")
            for output_name in [*(f"{policy_id}.jsonl" for policy_id in FROZEN_POLICY_IDS), "suite_summary.json"]:
                self.assertEqual((first / output_name).read_bytes(), (second / output_name).read_bytes())

    def test_suite_rejects_invalid_config_and_publishes_nothing_on_failure(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manifest_path, image_root = write_ua_fixture(root, include_gap=True)
            output_dir = root / "failed-output"
            config_path = root / "suite.json"
            config_data = frozen_suite_config(manifest_path, image_root, output_dir)
            config_path.write_text(json.dumps(config_data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "contiguous"):
                run_suite_with_clean_git(load_suite_config(config_path))
            self.assertFalse(output_dir.exists())
            self.assertEqual(list(root.glob(".failed-output.staging-*")), [])

            config_data["seed"] = 7
            config_path.write_text(json.dumps(config_data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "seed"):
                load_suite_config(config_path)
            config_data["seed"] = 42
            config_data["policies"] = config_data["policies"][:-1]
            config_path.write_text(json.dumps(config_data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "frozen ordered set"):
                load_suite_config(config_path)

            config_data = frozen_suite_config(manifest_path, image_root, output_dir)
            config_path.write_text(json.dumps(config_data), encoding="utf-8")
            output_dir.mkdir()
            sentinel = output_dir / "keep"
            sentinel.write_text("unchanged", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                run_suite_with_clean_git(load_suite_config(config_path))
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "unchanged")

    def test_config_accepts_only_frozen_suite_pairs_and_policy_sets(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manifest_path, image_root = write_ua_fixture(root)
            config_path = root / "suite.json"
            for dataset, split in (("ua_detrac", "dev_val"), ("ua_detrac", "test"), ("imagenet_vid", "val")):
                config_path.write_text(
                    json.dumps(frozen_suite_config(manifest_path, image_root, root / "output", dataset=dataset, split=split)),
                    encoding="utf-8",
                )
                loaded = load_suite_config(config_path)
                self.assertEqual((loaded.dataset, loaded.split), (dataset, split))
                self.assertEqual(tuple(spec.policy_id for spec in loaded.policies), FROZEN_POLICY_IDS)

            rejected_validation = frozen_suite_config(
                manifest_path,
                image_root,
                root / "rejected-validation-output",
                dataset="ua_detrac",
                split="official_train",
            )
            config_path.write_text(json.dumps(rejected_validation), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not allowed"):
                load_suite_config(config_path)

            calibration_config = frozen_suite_config(
                manifest_path,
                image_root,
                root / "calibration-output",
                dataset="ua_detrac",
                split="dev_train",
            )
            calibration_config["policies"] = calibration_config["policies"][1:]
            config_path.write_text(json.dumps(calibration_config), encoding="utf-8")
            loaded = load_suite_config(config_path)
            self.assertEqual(tuple(spec.policy_id for spec in loaded.policies), FROZEN_NON_ALL_FRAMES_POLICY_IDS)
            self.assertEqual(FROZEN_POLICY_IDS[1:], FROZEN_NON_ALL_FRAMES_POLICY_IDS)

            calibration_config["dataset"] = "imagenet_vid"
            calibration_config["split"] = "train"
            config_path.write_text(json.dumps(calibration_config), encoding="utf-8")
            loaded = load_suite_config(config_path)
            self.assertEqual((loaded.dataset, loaded.split), ("imagenet_vid", "train"))

            calibration_config["split"] = "val"
            config_path.write_text(json.dumps(calibration_config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not allowed"):
                load_suite_config(config_path)

    def test_config_accepts_only_declared_ssim_frame2frame_suite_pairs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manifest_path, image_root = write_ua_fixture(root)
            config_path = root / "suite.json"
            allowed_pairs = (
                ("ua_detrac", "dev_train"),
                ("ua_detrac", "dev_val"),
                ("ua_detrac", "test"),
                ("imagenet_vid", "train"),
                ("imagenet_vid", "val"),
            )
            for dataset, split in allowed_pairs:
                config_path.write_text(
                    json.dumps(
                        ssim_frame2frame_suite_config(
                            manifest_path,
                            image_root,
                            root / "output",
                            dataset=dataset,
                            split=split,
                        )
                    ),
                    encoding="utf-8",
                )
                loaded = load_suite_config(config_path)
                self.assertEqual(tuple(spec.policy_id for spec in loaded.policies), FROZEN_SSIM_FRAME2FRAME_POLICY_IDS)
                self.assertEqual((loaded.dataset, loaded.split), (dataset, split))

            rejected = ssim_frame2frame_suite_config(
                manifest_path,
                image_root,
                root / "output",
                dataset="imagenet_vid",
                split="test",
            )
            config_path.write_text(json.dumps(rejected), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not allowed"):
                load_suite_config(config_path)

            rejected["policies"] = [
                {"family": "ssim", "value": 0.5},
                {"family": "ssim_frame2frame", "value": 0.6},
                {"family": "ssim_frame2frame", "value": 0.7},
            ]
            config_path.write_text(json.dumps(rejected), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "frozen ordered set"):
                load_suite_config(config_path)

            config_path.write_text(
                json.dumps(frozen_suite_config(manifest_path, image_root, root / "output", dataset="ua_detrac", split="val")),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "not allowed"):
                load_suite_config(config_path)

    def test_expected_manifest_hash_and_row_count_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manifest_path, image_root = write_ua_fixture(root)
            config_path = root / "suite.json"

            hash_output = root / "hash-output"
            hash_config = frozen_suite_config(
                manifest_path,
                image_root,
                hash_output,
                dataset="imagenet_vid",
                split="val",
                expected_manifest_sha256="0" * 64,
                expected_row_count=7,
            )
            config_path.write_text(json.dumps(hash_config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                run_suite_with_clean_git(load_suite_config(config_path))
            self.assertFalse(hash_output.exists())

            count_output = root / "count-output"
            count_config = frozen_suite_config(
                manifest_path,
                image_root,
                count_output,
                dataset="imagenet_vid",
                split="val",
                expected_manifest_sha256=sha256_file(manifest_path),
                expected_row_count=8,
            )
            config_path.write_text(json.dumps(count_config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "row count mismatch"):
                run_suite_with_clean_git(load_suite_config(config_path))
            self.assertFalse(count_output.exists())
            self.assertEqual(list(root.glob(".count-output.staging-*")), [])

    def test_launch_records_dirty_git_status_and_freezes_start_commit(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manifest_path, image_root = write_ua_fixture(root)
            config_path = root / "suite.json"
            output_dir = root / "output"
            config_path.write_text(json.dumps(frozen_suite_config(manifest_path, image_root, output_dir)), encoding="utf-8")
            config = load_suite_config(config_path)

            with (
                patch("keyframe.policy_suite._git_head", return_value=TEST_GIT_COMMIT),
                patch("keyframe.policy_suite._git_status_porcelain", return_value=" M README.md\n"),
            ):
                run_suite(config)
            summary = json.loads((output_dir / "suite_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["git_commit"], TEST_GIT_COMMIT)
            self.assertEqual(summary["git_status_porcelain"], " M README.md\n")

            launch_commit = "2" * 40
            later_commit = "3" * 40
            with (
                patch("keyframe.policy_suite._git_status_porcelain", return_value=""),
                patch("keyframe.policy_suite._git_head", side_effect=[launch_commit, later_commit]),
            ):
                with self.assertRaisesRegex(RuntimeError, "HEAD changed"):
                    run_suite(config, output_dir=root / "changed-output")
            self.assertFalse((root / "changed-output").exists())


if __name__ == "__main__":
    unittest.main()
