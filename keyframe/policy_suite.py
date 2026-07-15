"""One-pass production runner for the frozen causal keyframe policy suite."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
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
    PacketStreamValidator,
    PolicyDecisionState,
    PolicySpec,
)


SUITE_SCHEMA_VERSION = "aye-edge-keyframe-suite-v1"
SUITE_CONFIG_SCHEMA_VERSION = "aye-edge-keyframe-suite-config-v1"


def frozen_policy_specs() -> tuple[PolicySpec, ...]:
    return (
        PolicySpec("all_frames"),
        *(PolicySpec("fixed_interval", float(value)) for value in sorted(FROZEN_INTERVALS)),
        *(PolicySpec("ssim", value) for value in sorted(FROZEN_SIMILARITY_THRESHOLDS)),
        *(PolicySpec("reducto_diffpeak", value) for value in sorted(FROZEN_DIFFPEAK_THRESHOLDS)),
    )


FROZEN_POLICY_IDS = tuple(spec.policy_id for spec in frozen_policy_specs())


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


@dataclass
class PolicyOutputStats:
    spec: PolicySpec
    run_id: str | None
    row_count: int = 0
    selected_count: int = 0


class SuiteDecisionEngine:
    """Fan one decoded packet into independent, bounded causal policy states."""

    def __init__(self, specs: Iterable[PolicySpec], *, seed: int = SEED) -> None:
        self._validator = PacketStreamValidator()
        self._states = tuple(PolicyDecisionState(spec, seed=seed) for spec in specs)

    @property
    def image_policy_reference_count(self) -> int:
        """Number of retained decoded references, at most one per image policy."""
        return sum(state.selected_reference is not None for state in self._states)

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
    if tuple(spec.policy_id for spec in specs) != FROZEN_POLICY_IDS:
        raise ValueError(f"suite config policies must be exactly the frozen ordered set: {list(FROZEN_POLICY_IDS)}")
    return tuple(specs)


def load_suite_config(config_path: Path) -> SuiteConfig:
    """Load the complete frozen P13/P33 suite and validate its static contract."""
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
    }
    unknown_keys = set(config) - expected_keys
    if unknown_keys:
        raise ValueError(f"suite config has unknown keys: {sorted(unknown_keys)}")
    seed = config.get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed != SEED:
        raise ValueError(f"suite config seed must be the frozen value {SEED}")
    dataset = _require_string(config, "dataset")
    split = _require_string(config, "split")
    if dataset != "ua_detrac" or split != "dev_val":
        raise ValueError("the frozen production suite only supports dataset='ua_detrac' and split='dev_val'")
    return SuiteConfig(
        suite_id=_require_string(config, "suite_id"),
        manifest=Path(_require_string(config, "manifest")),
        image_root=Path(_require_string(config, "image_root")),
        dataset=dataset,
        split=split,
        output_dir=Path(_require_string(config, "output_dir")),
        seed=seed,
        policies=_parse_policies(config.get("policies")),
        source_config_path=config_path.resolve(),
        source_config_sha256=sha256_file(config_path),
    )


def _git_commit() -> str:
    repo_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root,
        check=False,
        capture_output=True,
        text=True,
    )
    commit = result.stdout.strip()
    if result.returncode != 0 or len(commit) != 40:
        raise RuntimeError("cannot determine the keyframe_select Git commit for suite provenance")
    return commit


def _write_json_line(handle: Any, row: dict[str, Any]) -> None:
    handle.write(json.dumps(row, sort_keys=True, allow_nan=False, separators=(",", ":")))
    handle.write("\n")


def _flush_and_close(handles: Iterable[Any]) -> None:
    for handle in handles:
        handle.flush()
        os.fsync(handle.fileno())
        handle.close()


def _summary(config: SuiteConfig, stats: list[PolicyOutputStats], stage_dir: Path, manifest_sha256: str) -> dict[str, Any]:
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
            }
        )
    return {
        "schema_version": SUITE_SCHEMA_VERSION,
        "suite_id": config.suite_id,
        "source_manifest": str(config.manifest),
        "source_manifest_sha256": manifest_sha256,
        "source_config": str(config.source_config_path),
        "source_config_sha256": config.source_config_sha256,
        "git_commit": _git_commit(),
        "dataset": config.dataset,
        "split": config.split,
        "seed": config.seed,
        "policy_count": len(stats),
        "decode_contract": {
            "decoder": "cv2.imread default color mode (BGR)",
            "opencv_version": cv2.__version__,
            "geometry": "native source-image geometry; no resize or crop",
            "source_frame_order": "input JSONL order; each video is one contiguous frame_index-0 block",
            "causal_reference": "most_recently_selected_keyframe",
            "first_frame_selected": True,
        },
        "policies": policy_summaries,
    }


def run_suite(config: SuiteConfig, *, output_dir: Path | None = None) -> Path:
    """Generate and atomically publish all frozen policy decision manifests."""
    target_dir = (output_dir or config.output_dir).resolve()
    if target_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing suite output directory: {target_dir}")
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = target_dir.parent / f".{target_dir.name}.staging-{uuid4().hex}"
    stage_dir.mkdir()

    handles: list[Any] = []
    try:
        engine = SuiteDecisionEngine(config.policies, seed=config.seed)
        stats = [PolicyOutputStats(spec=spec, run_id=None) for spec in config.policies]
        for spec in config.policies:
            handles.append((stage_dir / f"{spec.policy_id}.jsonl").open("w", encoding="utf-8"))

        adapter = ManifestAdapter(
            config.manifest,
            config.image_root,
            dataset=config.dataset,
            split=config.split,
        )
        for packet in adapter.iter_packets():
            for index, row in enumerate(engine.process(packet)):
                _write_json_line(handles[index], row)
                stats[index].row_count += 1
                stats[index].selected_count += int(row["selected"])
                if stats[index].run_id is None:
                    stats[index].run_id = str(row["run_id"])
        _flush_and_close(handles)
        handles.clear()

        summary = _summary(config, stats, stage_dir, adapter.manifest_sha256)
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
