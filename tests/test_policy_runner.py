from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
import polars as pl

from generate_keyframe_list import write_selected_frame_lists
from keyframe.input_adapter import FrameMetadata, FramePacket, ManifestAdapter
from keyframe.policy_cli import main as policy_cli_main
from keyframe.policy_runner import PolicySpec, run_policy


MANIFEST_SHA256 = "a" * 64


def packet(video_id: str, frame_index: int, value: int) -> FramePacket:
    return FramePacket(
        frame=np.full((32, 32, 3), value, dtype=np.uint8),
        metadata=FrameMetadata(
            dataset="imagenet_vid",
            split="val",
            video_id=video_id,
            frame_id=f"{frame_index:06d}",
            image_id=1000 + frame_index,
            frame_index=frame_index,
            timestamp_ms=frame_index * 1000.0 / 30.0,
            fps=30.0,
            file_name=f"{video_id}/{frame_index:06d}.jpg",
            source_path=f"/fixtures/{video_id}/{frame_index:06d}.jpg",
            manifest_sha256=MANIFEST_SHA256,
        ),
    )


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
        diffpeak_rows = run_policy(packets, PolicySpec("reducto_diffpeak", 0.3))
        self.assertEqual([row["selected"] for row in ssim_rows], [True, True, False])
        self.assertEqual([row["selected"] for row in diffpeak_rows], [True, True, False])
        self.assertGreater(diffpeak_rows[1]["score"], 0.3)
        self.assertLess(diffpeak_rows[2]["score"], 0.3)

    def test_no_future_frame_can_change_prior_decisions(self) -> None:
        prefix = [packet("video_a", 0, 0), packet("video_a", 1, 120), packet("video_a", 2, 130)]
        changed_future = prefix + [packet("video_a", 3, 255)]
        for spec in (PolicySpec("ssim", 0.7), PolicySpec("reducto_diffpeak", 0.3)):
            self.assertEqual(run_policy(prefix, spec), run_policy(changed_future, spec)[: len(prefix)])

    def test_empty_and_gapped_inputs_are_explicit(self) -> None:
        self.assertEqual(run_policy([], PolicySpec("all_frames")), [])
        with self.assertRaisesRegex(ValueError, "one of"):
            PolicySpec("fixed_interval", 3.0)
        with self.assertRaisesRegex(ValueError, "one of"):
            PolicySpec("ssim", 0.4)
        with self.assertRaisesRegex(ValueError, "contiguous"):
            run_policy([packet("video_a", 1, 0)], PolicySpec("all_frames"))

    def test_manifest_cli_preserves_identifiers_and_paths(self) -> None:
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
                        "manifest_sha256": MANIFEST_SHA256,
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
            self.assertEqual(list(ManifestAdapter(manifest_path, image_root).iter_packets())[0].metadata.video_id, "video_a")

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


if __name__ == "__main__":
    unittest.main()
