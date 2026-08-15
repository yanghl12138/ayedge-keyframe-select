#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
script_path="$repo_root/scripts/$(basename "${BASH_SOURCE[0]}")"
config_path="$repo_root/configs/ua_detrac_official_test_frozen_policy_suite_20260815.json"
namespace="ua_detrac_official_test_frozen_policy_suite_20260815"
screen_name="$namespace"
log_path="$repo_root/logs/${namespace}.log"
screen_log_path="$repo_root/logs/${namespace}.screen.log"
resolved_config_path="$repo_root/logs/${namespace}.resolved_config.json"
dataset_root="${DATASET_ROOT:-/home/kokomi/datasets}"
workers=16
mode="--print-screen-command"
resume_args=()

usage() {
  printf 'usage: %s [--runtime-dataset-root <path>] [--workers <n>] [--resume-source-staging-dir <path> --resume-source-config <path> --resume-source-git-commit <commit>] [--print-screen-command|--preflight|--launch|--run-foreground]\n' "$(basename "$0")" >&2
}

while (($#)); do
  case "$1" in
    --runtime-dataset-root)
      shift
      (($#)) || { usage; exit 2; }
      dataset_root="$1"
      ;;
    --workers)
      shift
      (($#)) || { usage; exit 2; }
      workers="$1"
      ;;
    --resume-source-staging-dir|--resume-source-config|--resume-source-git-commit)
      option="$1"
      shift
      (($#)) || { usage; exit 2; }
      resume_args+=("$option" "$1")
      ;;
    --print-screen-command|--preflight|--launch|--run-foreground)
      mode="$1"
      ;;
    *) usage; exit 2 ;;
  esac
  shift
done

[[ "$workers" =~ ^[1-9][0-9]*$ ]] || { printf 'workers must be a positive integer\n' >&2; exit 2; }
(( ${#resume_args[@]} == 0 || ${#resume_args[@]} == 6 )) || {
  printf 'all three resume-source options are required together\n' >&2
  exit 2
}

runtime_frames_manifest="$dataset_root/converted/ua_detrac/vehicle/manifests/frames.test.jsonl"
runtime_videos_manifest="$dataset_root/converted/ua_detrac/vehicle/manifests/videos.test.jsonl"
runtime_annotation="$dataset_root/converted/ua_detrac/vehicle/annotations/test.json"
runtime_image_root="$dataset_root/UA-DETRAC/DETRAC-Images/DETRAC-Images"
uv_command=("${UV_BIN:-uv}" run --no-sync)

require_foreground_screen() {
  local sty="${STY:-}"
  [[ -n "$sty" && "${sty##*.}" == "$screen_name" ]] || {
    printf 'refusing foreground run outside expected screen: %s\n' "$screen_name" >&2
    return 1
  }
}

require_no_screen() {
  command -v screen >/dev/null || return 0
  ! screen -ls "$screen_name" >/dev/null 2>&1 || {
    printf 'refusing existing screen session: %s\n' "$screen_name" >&2
    return 1
  }
}

output_dir_from_config() {
  "${uv_command[@]}" python - "$config_path" <<'PY'
from pathlib import Path
import sys
from keyframe.policy_suite import load_suite_config
print(load_suite_config(Path(sys.argv[1])).output_dir.resolve())
PY
}

validate_contract() {
  "${uv_command[@]}" python - "$config_path" "$runtime_frames_manifest" "$runtime_videos_manifest" "$runtime_annotation" "$runtime_image_root" "$workers" <<'PY'
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

from keyframe.input_adapter import ManifestAdapter, sha256_file
from keyframe.policy_suite import FROZEN_POLICY_IDS, load_suite_config
from keyframe.policy_suite_parallel import _validate_manifest_layout

config_path, frames_path, videos_path, annotation_path, image_root = map(Path, sys.argv[1:6])
worker_count = int(sys.argv[6])
config = load_suite_config(config_path)
expected = {
    frames_path: "7a77d4f4ce54d834fddb7f5f1a0de0cc060d2e737867c88c9dcea34e5f93c8bf",
    videos_path: "6b9bde9a566ae9b2b723ae824733e4424aa4b5f706a95fbe255951af237dcd83",
    annotation_path: "2e48a09a1f0204c0abeefd0a4857b2823099955b5928d238dc3192cfbb4b2e29",
}
for path, expected_sha256 in expected.items():
    if not path.is_file():
        raise SystemExit(f"missing required UA official-test input: {path}")
    actual_sha256 = sha256_file(path)
    if actual_sha256 != expected_sha256:
        raise SystemExit(f"identity mismatch for {path}: {actual_sha256}")
if not image_root.is_dir():
    raise SystemExit(f"missing UA image root: {image_root}")
if config.dataset != "ua_detrac" or config.split != "test" or config.seed != 42:
    raise SystemExit("config must be the frozen UA-DETRAC test seed-42 contract")
if config.expected_manifest_sha256 != expected[frames_path] or config.expected_row_count != 56340 or config.expected_video_count != 40:
    raise SystemExit("config does not pin the UA official-test frame identity and 56340/40 coverage")
if tuple(spec.policy_id for spec in config.policies) != FROZEN_POLICY_IDS:
    raise SystemExit("config must contain exactly the frozen ten-policy order")
if worker_count < 1:
    raise SystemExit("runtime worker count must be positive")

adapter = ManifestAdapter(frames_path, image_root, dataset="ua_detrac", split="test")
spans = _validate_manifest_layout(adapter)
if sum(span.frame_count for span in spans) != 56340 or len(spans) != 40:
    raise SystemExit("frame manifest does not provide exact 56340-frame / 40-video coverage")
frame_rows = []
with frames_path.open(encoding="utf-8") as handle:
    for line in handle:
        row = json.loads(line)
        if not all(math.isfinite(float(value)) for value in (row["width"], row["height"], row["frame_rate"])):
            raise SystemExit("frame manifest contains non-finite geometry or frame rate")
        frame_rows.append((row["id"], row["file_name"], row["video_id"], row["frame_id"], row["frame_index"]))
with videos_path.open(encoding="utf-8") as handle:
    video_rows = [json.loads(line) for line in handle]
if len(video_rows) != 40 or len({row["id"] for row in video_rows}) != 40:
    raise SystemExit("video manifest does not provide 40 unique videos")
frame_video_ids = {row[2] for row in frame_rows}
if frame_video_ids != {row["id"] for row in video_rows}:
    raise SystemExit("frame/video manifest video identities do not match")

annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
images = annotation.get("images")
videos = annotation.get("videos")
categories = annotation.get("categories")
if not isinstance(images, list) or not isinstance(videos, list) or len(images) != 56340 or len(videos) != 40:
    raise SystemExit("annotation does not provide exact 56340 images / 40 videos")
if categories != [{"id": 0, "name": "vehicle", "supercategory": "vehicle"}]:
    raise SystemExit("annotation category identity is not the UA vehicle protocol")
annotation_frames = {(row["id"], row["file_name"], row["video_id"], row["frame_id"], row["frame_index"]) for row in images}
if len(annotation_frames) != 56340 or annotation_frames != set(frame_rows):
    raise SystemExit("annotation image identity does not exactly match frames.test.jsonl")
if {row["id"] for row in videos} != frame_video_ids:
    raise SystemExit("annotation video identity does not exactly match frames.test.jsonl")

print(f"template_config={config.source_config_path}")
print(f"template_config_sha256={config.source_config_sha256}")
print(f"frames_manifest={frames_path}")
print(f"frames_manifest_sha256={expected[frames_path]}")
print(f"videos_manifest={videos_path}")
print(f"videos_manifest_sha256={expected[videos_path]}")
print(f"annotation={annotation_path}")
print(f"annotation_sha256={expected[annotation_path]}")
print("source_row_count=56340")
print("source_video_count=40")
print(f"runtime_image_root={image_root}")
print(f"configured_workers={config.parallel_workers}")
print(f"runtime_workers={worker_count}")
print(f"policy_ids={','.join(spec.policy_id for spec in config.policies)}")
PY
}

write_resolved_config() {
  "${uv_command[@]}" python - "$config_path" "$resolved_config_path" "$runtime_frames_manifest" "$runtime_image_root" <<'PY'
import json
from pathlib import Path
import sys

template_path, output_path, manifest_path, image_root = map(Path, sys.argv[1:5])
config = json.loads(template_path.read_text(encoding="utf-8"))
config["manifest"] = str(manifest_path)
config["image_root"] = str(image_root)
output_path.write_text(json.dumps(config, sort_keys=True, indent=2) + "\n", encoding="utf-8")
PY
}

preflight() {
  local context="$1"
  cd "$repo_root"
  case "$context" in
    external) require_no_screen ;;
    foreground) require_foreground_screen ;;
    *) printf 'invalid preflight context: %s\n' "$context" >&2; return 2 ;;
  esac
  [[ -f "$config_path" ]] || { printf 'missing config: %s\n' "$config_path" >&2; return 1; }
  [[ ! -e "$log_path" ]] || { printf 'refusing to overwrite log: %s\n' "$log_path" >&2; return 1; }
  [[ ! -e "$resolved_config_path" ]] || { printf 'refusing to overwrite resolved config: %s\n' "$resolved_config_path" >&2; return 1; }
  if [[ "$context" == external ]]; then
    [[ ! -e "$screen_log_path" ]] || { printf 'refusing to overwrite screen log: %s\n' "$screen_log_path" >&2; return 1; }
  fi
  local output_dir
  output_dir="$(output_dir_from_config)"
  [[ ! -e "$output_dir" ]] || { printf 'refusing to overwrite output: %s\n' "$output_dir" >&2; return 1; }
  validate_contract
}

print_screen_command() {
  printf 'DATASET_ROOT=%q UV_BIN=%q screen -L -Logfile %q -dmS %q %q --runtime-dataset-root %q --workers %q --run-foreground\n' \
    "$dataset_root" "${UV_BIN:-uv}" "$screen_log_path" "$screen_name" "$script_path" "$dataset_root" "$workers"
}

run_foreground() {
  report_exit() {
    local status="$?"
    trap - EXIT
    printf 'launcher_exit_code=%s\n' "$status" | tee -a "$log_path"
    exit "$status"
  }
  trap report_exit EXIT
  preflight foreground
  mkdir -p "$repo_root/logs"
  write_resolved_config
  local command=("${uv_command[@]}" python -u -m keyframe.policy_suite_parallel_cli --config "$resolved_config_path" --workers "$workers" --runtime-image-root "$runtime_image_root" --progress-log-seconds 30)
  command+=("${resume_args[@]}")
  {
    printf 'started_utc='; date -u +%Y-%m-%dT%H:%M:%SZ
    printf 'git_commit='; git -C "$repo_root" rev-parse HEAD
    printf 'screen_name=%s\n' "$screen_name"
    printf 'template_config=%s\n' "$config_path"
    printf 'resolved_config=%s\n' "$resolved_config_path"
    printf 'output_dir=%s\n' "$(output_dir_from_config)"
    validate_contract
    printf 'command='; printf '%q ' "${command[@]}"; printf '\n'
  } | tee "$log_path"
  "${command[@]}" 2>&1 | tee -a "$log_path"
}

case "$mode" in
  --print-screen-command) print_screen_command ;;
  --preflight) preflight external ;;
  --launch)
    preflight external
    command -v screen >/dev/null || { printf 'screen is required\n' >&2; exit 1; }
    print_screen_command
    screen -L -Logfile "$screen_log_path" -dmS "$screen_name" \
      "$script_path" --runtime-dataset-root "$dataset_root" --workers "$workers" "${resume_args[@]}" --run-foreground
    ;;
  --run-foreground) run_foreground ;;
  *) usage; exit 2 ;;
esac
