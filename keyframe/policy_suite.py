"""One-pass production runner for frozen keyframe policy suites."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import string
import subprocess
from typing import Any, Iterable
from uuid import uuid4

import cv2

from .input_adapter import FramePacket, ManifestAdapter, sha256_file
from .policy_runner import (
    FROZEN_DIFFPEAK_THRESHOLDS,
    FROZEN_INTERVALS,
    FROZEN_SIMILARITY_THRESHOLDS,
    SEED,
    WHOLE_VIDEO_POLICY_FAMILIES,
    PacketStreamValidator,
    PolicyDecisionState,
    PolicySpec,
    iter_policy_row_batches_by_video,
    policy_algorithm_metadata,
)


SUITE_SCHEMA_VERSION = "aye-edge-keyframe-suite-v1"
SUITE_CONFIG_SCHEMA_VERSION = "aye-edge-keyframe-suite-config-v1"
VALIDATION_SUITE_DATASET_SPLITS = frozenset(
    (("ua_detrac", "dev_val"), ("ua_detrac", "test"), ("imagenet_vid", "val"))
)
TRAINING_CALIBRATION_SUITE_DATASET_SPLITS = frozenset(
    (("ua_detrac", "dev_train"), ("imagenet_vid", "train"))
)
SSIM_FRAME2FRAME_SUITE_DATASET_SPLITS = frozenset(
    (
        ("ua_detrac", "dev_train"),
        ("ua_detrac", "dev_val"),
        ("ua_detrac", "test"),
        ("imagenet_vid", "train"),
        ("imagenet_vid", "val"),
    )
)


def frozen_policy_specs() -> tuple[PolicySpec, ...]:
    return (
        PolicySpec("all_frames"),
        *(PolicySpec("fixed_interval", float(value)) for value in sorted(FROZEN_INTERVALS)),
        *(PolicySpec("ssim", value) for value in sorted(FROZEN_SIMILARITY_THRESHOLDS)),
        *(PolicySpec("reducto_diffpeak", value) for value in sorted(FROZEN_DIFFPEAK_THRESHOLDS)),
    )


FROZEN_POLICY_IDS = tuple(spec.policy_id for spec in frozen_policy_specs())
FROZEN_NON_ALL_FRAMES_POLICY_IDS = FROZEN_POLICY_IDS[1:]
FROZEN_SSIM_FRAME2FRAME_POLICY_IDS = tuple(
    PolicySpec("ssim_frame2frame", value).policy_id for value in sorted(FROZEN_SIMILARITY_THRESHOLDS)
)
_ALLOWED_SUITE_DATASET_SPLITS = {
    FROZEN_POLICY_IDS: VALIDATION_SUITE_DATASET_SPLITS,
    FROZEN_NON_ALL_FRAMES_POLICY_IDS: TRAINING_CALIBRATION_SUITE_DATASET_SPLITS,
    FROZEN_SSIM_FRAME2FRAME_POLICY_IDS: SSIM_FRAME2FRAME_SUITE_DATASET_SPLITS,
}


@dataclass(frozen=True)
class SuiteConfig:
    suite_id: str
    manifest: Path
    image_root: Path
    dataset: str
    split: str
    output_dir: Path
    seed: int
    policies: tuple[PolicySpec, ...]
    source_config_path: Path
    source_config_sha256: str
    expected_manifest_sha256: str | None
    expected_row_count: int | None
    expected_video_count: int | None
    parallel_workers: int | None


@dataclass
class PolicyOutputStats:
    spec: PolicySpec
    run_id: str | None
    row_count: int = 0
    selected_count: int = 0


@dataclass(frozen=True)
class LaunchGitProvenance:
    """Git state observed immediately before a suite starts decoding."""

    commit: str
    status_porcelain: str


class SuiteDecisionEngine:
    """Fan one decoded packet into independent streaming policy states."""

    def __init__(self, specs: Iterable[PolicySpec], *, seed: int = SEED) -> None:
        resolved_specs = tuple(specs)
        whole_video_specs = [spec.policy_id for spec in resolved_specs if spec.family in WHOLE_VIDEO_POLICY_FAMILIES]
        if whole_video_specs:
            raise ValueError(f"whole-video policies require batched suite processing: {whole_video_specs}")
        self._validator = PacketStreamValidator()
        self._states = tuple(PolicyDecisionState(spec, seed=seed) for spec in resolved_specs)

    @property
    def image_policy_reference_count(self) -> int:
        """Number of retained decoded references, at most one per image policy."""
        return sum(state.image_reference is not None for state in self._states)

    @property
    def image_policy_count(self) -> int:
        return sum(state.retains_image_reference for state in self._states)

    def process(self, packet: FramePacket) -> tuple[dict[str, Any], ...]:
        if self._validator.validate(packet):
            for state in self._states:
                state.begin_video()
        rows = []
        for state in self._states:
            selected, reason, score = state.decide(packet)
            rows.append(state.row(packet, selected, reason, score, run_id=None))
        return tuple(rows)


def _read_config(config_path: Path) -> dict[str, Any]:
    try:
        value = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid suite config JSON: {config_path}") from exc
    if not isinstance(value, dict):
        raise ValueError("suite config must be a JSON object")
    return value


def _require_string(config: dict[str, Any], name: str) -> str:
    value = config.get(name)
    if not isinstance(value, str) or not value:
        raise ValueError(f"suite config {name!r} must be a non-empty string")
    return value


def _parse_policies(raw_policies: Any) -> tuple[PolicySpec, ...]:
    if not isinstance(raw_policies, list):
        raise ValueError("suite config 'policies' must be a list")
    specs: list[PolicySpec] = []
    for index, raw_policy in enumerate(raw_policies):
        if not isinstance(raw_policy, dict):
            raise ValueError(f"suite config policy {index} must be an object")
        family = raw_policy.get("family")
        if not isinstance(family, str):
            raise ValueError(f"suite config policy {index} family must be a string")
        value = raw_policy.get("value")
        if value is not None and (not isinstance(value, (int, float)) or isinstance(value, bool)):
            raise ValueError(f"suite config policy {index} value must be a number or null")
        try:
            # The single-policy argparse path parses all values as floats, and
            # config hashes must remain identical even when JSON spells 2 as 2.
            specs.append(PolicySpec(family, None if value is None else float(value)))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid suite config policy {index}: {exc}") from exc
    policy_ids = tuple(spec.policy_id for spec in specs)
    if policy_ids not in _ALLOWED_SUITE_DATASET_SPLITS:
        raise ValueError(
            "suite config policies must be exactly one frozen ordered set: "
            f"all policies {list(FROZEN_POLICY_IDS)}, non-All-Frames policies {list(FROZEN_NON_ALL_FRAMES_POLICY_IDS)}, "
            f"or SSIM-F2F policies {list(FROZEN_SSIM_FRAME2FRAME_POLICY_IDS)}"
        )
    return tuple(specs)


def load_suite_config(config_path: Path) -> SuiteConfig:
    """Load a frozen policy suite and validate its static contract."""
    config = _read_config(config_path)
    if config.get("schema_version") != SUITE_CONFIG_SCHEMA_VERSION:
        raise ValueError(f"suite config schema_version must be {SUITE_CONFIG_SCHEMA_VERSION!r}")
    expected_keys = {
        "schema_version",
        "suite_id",
        "manifest",
        "image_root",
        "dataset",
        "split",
        "output_dir",
        "seed",
        "policies",
        "expected_manifest_sha256",
        "expected_row_count",
        "expected_video_count",
        "parallel_workers",
    }
    unknown_keys = set(config) - expected_keys
    if unknown_keys:
        raise ValueError(f"suite config has unknown keys: {sorted(unknown_keys)}")
    seed = config.get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed != SEED:
        raise ValueError(f"suite config seed must be the frozen value {SEED}")
    policies = _parse_policies(config.get("policies"))
    dataset = _require_string(config, "dataset")
    split = _require_string(config, "split")
    dataset_split = (dataset, split)
    policy_ids = tuple(spec.policy_id for spec in policies)
    allowed_dataset_splits = _ALLOWED_SUITE_DATASET_SPLITS[policy_ids]
    if dataset_split not in allowed_dataset_splits:
        raise ValueError(
            f"suite config dataset/split {dataset_split!r} is not allowed for the selected frozen policy set; "
            f"expected one of {sorted(allowed_dataset_splits)}"
        )
    expected_manifest_sha256 = config.get("expected_manifest_sha256")
    if expected_manifest_sha256 is not None:
        if (
            not isinstance(expected_manifest_sha256, str)
            or len(expected_manifest_sha256) != 64
            or any(character not in string.hexdigits for character in expected_manifest_sha256)
            or expected_manifest_sha256 != expected_manifest_sha256.lower()
        ):
            raise ValueError("suite config expected_manifest_sha256 must be a lowercase 64-character SHA256")
    expected_row_count = config.get("expected_row_count")
    if expected_row_count is not None and (
        not isinstance(expected_row_count, int) or isinstance(expected_row_count, bool) or expected_row_count < 0
    ):
        raise ValueError("suite config expected_row_count must be a non-negative integer")
    expected_video_count = config.get("expected_video_count")
    if expected_video_count is not None and (
        not isinstance(expected_video_count, int) or isinstance(expected_video_count, bool) or expected_video_count < 0
    ):
        raise ValueError("suite config expected_video_count must be a non-negative integer")
    parallel_workers = config.get("parallel_workers")
    if parallel_workers is not None and (
        not isinstance(parallel_workers, int) or isinstance(parallel_workers, bool) or parallel_workers < 1
    ):
        raise ValueError("suite config parallel_workers must be a positive integer")
    return SuiteConfig(
        suite_id=_require_string(config, "suite_id"),
        manifest=Path(_require_string(config, "manifest")),
        image_root=Path(_require_string(config, "image_root")),
        dataset=dataset,
        split=split,
        output_dir=Path(_require_string(config, "output_dir")),
        seed=seed,
        policies=policies,
        source_config_path=config_path.resolve(),
        source_config_sha256=sha256_file(config_path),
        expected_manifest_sha256=expected_manifest_sha256,
        expected_row_count=expected_row_count,
        expected_video_count=expected_video_count,
        parallel_workers=parallel_workers,
    )


def _run_git(*args: str) -> str:
    repo_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        ["git", *args],
        cwd=repo_root,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"Git provenance command failed: git {' '.join(args)}: {detail}")
    return result.stdout


def _git_head() -> str:
    commit = _run_git("rev-parse", "HEAD").strip()
    if len(commit) != 40 or any(character not in string.hexdigits for character in commit):
        raise RuntimeError("cannot determine the keyframe_select Git commit for suite provenance")
    return commit.lower()


def _git_status_porcelain() -> str:
    return _run_git("status", "--porcelain", "--untracked-files=all")


def capture_launch_git_provenance() -> LaunchGitProvenance:
    """Freeze the launch commit and record, rather than gate on, worktree state."""
    commit_before = _git_head()
    status_porcelain = _git_status_porcelain()
    commit_after = _git_head()
    if commit_before != commit_after:
        raise RuntimeError("refusing suite launch because HEAD changed during provenance capture")
    return LaunchGitProvenance(commit=commit_after, status_porcelain=status_porcelain)


def _write_json_line(handle: Any, row: dict[str, Any]) -> None:
    handle.write(json.dumps(row, sort_keys=True, allow_nan=False, separators=(",", ":")))
    handle.write("\n")


def _flush_and_close(handles: Iterable[Any]) -> None:
    for handle in handles:
        handle.flush()
        os.fsync(handle.fileno())
        handle.close()


def _streaming_causal_decode_contract(policies: Iterable[PolicySpec]) -> dict[str, str]:
    """Describe the sole streaming SSIM reference rule for suite provenance."""
    specs = tuple(policies)
    if specs and all(spec.family == "ssim_frame2frame" for spec in specs):
        return {
            "streaming_causal_reference": "previous_source_frame",
            "streaming_causal_reference_update": "every_source_frame",
        }
    return {"streaming_causal_reference": "SSIM uses most_recently_selected_keyframe"}


def _summary(
    config: SuiteConfig,
    stats: list[PolicyOutputStats],
    stage_dir: Path,
    manifest_sha256: str,
    launch_git_provenance: LaunchGitProvenance,
    *,
    source_video_count: int | None = None,
) -> dict[str, Any]:
    policy_summaries = []
    for item in stats:
        output_name = f"{item.spec.policy_id}.jsonl"
        policy_summaries.append(
            {
                "policy_id": item.spec.policy_id,
                "policy_family": item.spec.family,
                "policy_value": item.spec.value,
                "run_id": item.run_id,
                "config_sha256": PolicyDecisionState(item.spec, seed=config.seed).config_sha256,
                "output_file": output_name,
                "output_sha256": sha256_file(stage_dir / output_name),
                "row_count": item.row_count,
                "selected_count": item.selected_count,
                "processed_frame_ratio": item.selected_count / item.row_count if item.row_count else 0.0,
                "algorithm": policy_algorithm_metadata(item.spec),
            }
        )
    return {
        "schema_version": SUITE_SCHEMA_VERSION,
        "suite_id": config.suite_id,
        "source_manifest": str(config.manifest),
        "source_manifest_sha256": manifest_sha256,
        "expected_source_manifest_sha256": config.expected_manifest_sha256,
        "source_row_count": stats[0].row_count if stats else 0,
        "expected_source_row_count": config.expected_row_count,
        "source_video_count": source_video_count,
        "expected_source_video_count": config.expected_video_count,
        "source_config": str(config.source_config_path),
        "source_config_sha256": config.source_config_sha256,
        "git_commit": launch_git_provenance.commit,
        "git_status_porcelain": launch_git_provenance.status_porcelain,
        "dataset": config.dataset,
        "split": config.split,
        "seed": config.seed,
        "policy_count": len(stats),
        "decode_contract": {
            "decoder": "cv2.imread default color mode (BGR)",
            "opencv_version": cv2.__version__,
            "geometry": "native source-image geometry; no resize or crop",
            "source_frame_order": "input JSONL order; each video is one contiguous frame_index-0 block",
            "policy_selection_scope": "per-policy; DiffPeak is whole_video and finalized after collecting each complete video",
            **_streaming_causal_decode_contract(config.policies),
            "diffpeak_reference": "fixed_first_frame_per_video",
            "first_frame_selected": True,
        },
        "policies": policy_summaries,
    }


def run_suite(config: SuiteConfig, *, output_dir: Path | None = None) -> Path:
    """Generate and atomically publish all frozen policy decision manifests."""
    if config.parallel_workers is not None:
        raise ValueError("parallel suite configs must be run with keyframe.policy_suite_parallel_cli")
    launch_git_provenance = capture_launch_git_provenance()
    target_dir = (output_dir or config.output_dir).resolve()
    if target_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing suite output directory: {target_dir}")
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    adapter = ManifestAdapter(
        config.manifest,
        config.image_root,
        dataset=config.dataset,
        split=config.split,
    )
    if config.expected_manifest_sha256 is not None and adapter.manifest_sha256 != config.expected_manifest_sha256:
        raise ValueError(
            f"source manifest SHA256 mismatch: expected {config.expected_manifest_sha256}, "
            f"received {adapter.manifest_sha256}"
        )
    stage_dir = target_dir.parent / f".{target_dir.name}.staging-{uuid4().hex}"
    stage_dir.mkdir()

    handles: list[Any] = []
    try:
        stats = [PolicyOutputStats(spec=spec, run_id=None) for spec in config.policies]
        for spec in config.policies:
            handles.append((stage_dir / f"{spec.policy_id}.jsonl").open("w", encoding="utf-8"))

        for row_batch in iter_policy_row_batches_by_video(adapter.iter_packets(), config.policies, seed=config.seed):
            for index, row in enumerate(row_batch):
                _write_json_line(handles[index], row)
                stats[index].row_count += 1
                stats[index].selected_count += int(row["selected"])
                if stats[index].run_id is None:
                    stats[index].run_id = str(row["run_id"])
        source_row_count = stats[0].row_count if stats else 0
        if config.expected_row_count is not None and source_row_count != config.expected_row_count:
            raise ValueError(
                f"source manifest row count mismatch: expected {config.expected_row_count}, received {source_row_count}"
            )
        _flush_and_close(handles)
        handles.clear()

        summary = _summary(config, stats, stage_dir, adapter.manifest_sha256, launch_git_provenance)
        summary_path = stage_dir / "suite_summary.json"
        with summary_path.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, sort_keys=True, allow_nan=False, separators=(",", ":"))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        if target_dir.exists():
            raise FileExistsError(f"refusing to overwrite existing suite output directory: {target_dir}")
        stage_dir.replace(target_dir)
        return target_dir
    except BaseException:
        for handle in handles:
            handle.close()
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise
