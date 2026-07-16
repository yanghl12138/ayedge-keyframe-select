#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
script_path="$repo_root/scripts/$(basename "${BASH_SOURCE[0]}")"
parallel_id="parallel_r2_20260716"
screen_name="p35_kcal_vid_${parallel_id}"
log_path="$repo_root/logs/p35_training_calibration_imagenet_vid_${parallel_id}.log"
screen_log_path="$repo_root/logs/p35_training_calibration_imagenet_vid_${parallel_id}.screen.log"
config_path="$repo_root/configs/imagenet_vid_train_p35_training_calibration_${parallel_id}_policy_suite.json"

# These consumed, failed, or accepted artifacts are evidence, not launch destinations.
failed_initial_log_path="$repo_root/logs/p35_training_calibration_policy_suites.log"
failed_initial_ua_staging_dir="$repo_root/outputs/.ua_detrac_dev_train_p35_training_calibration.staging-2b9ee0cc2ef3403eb9bc18e60bda64fa"
serial_retry_log_path="$repo_root/logs/p35_training_calibration_policy_suites_retry_20260716.log"
serial_retry_screen_log_path="$repo_root/logs/p35_training_calibration_policy_suites_retry_20260716.screen.log"
accepted_ua_retry_output="$repo_root/outputs/ua_detrac_dev_train_p35_training_calibration_retry_20260716"
consumed_parallel_log_path="$repo_root/logs/p35_training_calibration_imagenet_vid_parallel_20260716.log"
consumed_parallel_screen_log_path="$repo_root/logs/p35_training_calibration_imagenet_vid_parallel_20260716.screen.log"
consumed_parallel_r1_log_path="$repo_root/logs/p35_training_calibration_imagenet_vid_parallel_r1_20260716.log"
consumed_parallel_r1_screen_log_path="$repo_root/logs/p35_training_calibration_imagenet_vid_parallel_r1_20260716.screen.log"
protected_output_dirs=(
  "$repo_root/outputs/ua_detrac_dev_train_p35_training_calibration"
  "$repo_root/outputs/imagenet_vid_train_p35_training_calibration"
  "$repo_root/outputs/ua_detrac_dev_train_p35_training_calibration_retry_20260716"
  "$repo_root/outputs/imagenet_vid_train_p35_training_calibration_retry_20260716"
  "$repo_root/outputs/imagenet_vid_train_p35_training_calibration_parallel_20260716"
  "$repo_root/outputs/imagenet_vid_train_p35_training_calibration_parallel_r1_20260716"
  "$accepted_ua_retry_output"
)
protected_staging_dirs=(
  "$failed_initial_ua_staging_dir"
)
protected_staging_prefixes=(
  "$repo_root/outputs/.ua_detrac_dev_train_p35_training_calibration_retry_20260716.staging-"
  "$repo_root/outputs/.imagenet_vid_train_p35_training_calibration_retry_20260716.staging-"
  "$repo_root/outputs/.imagenet_vid_train_p35_training_calibration_parallel_20260716.parallel-staging-"
  "$repo_root/outputs/.imagenet_vid_train_p35_training_calibration_parallel_r1_20260716.parallel-staging-"
)

expected_launch_commit=""

usage() {
  printf 'usage: %s [--print-screen-command|--preflight|--launch|--run-foreground] --expected-launch-commit <40-char-git-commit>\n' "$(basename "$0")" >&2
}

require_expected_launch_commit() {
  if [[ ! "$expected_launch_commit" =~ ^[0-9a-f]{40}$ ]]; then
    printf 'expected launch commit must be a lowercase 40-character Git commit\n' >&2
    return 2
  fi
  local actual_commit
  actual_commit="$(git -C "$repo_root" rev-parse HEAD)"
  if [[ "$actual_commit" != "$expected_launch_commit" ]]; then
    printf 'refusing parallel VID R2 launch from unexpected commit: expected %s, found %s\n' "$expected_launch_commit" "$actual_commit" >&2
    return 1
  fi
}

print_screen_command() {
  printf 'screen -L -Logfile %q -dmS %q %q --run-foreground --expected-launch-commit %q\n' \
    "$screen_log_path" "$screen_name" "$script_path" "$expected_launch_commit"
}

require_foreground_screen() {
  local sty="${STY:-}"
  if [[ -z "$sty" || "${sty##*.}" != "$screen_name" ]]; then
    printf 'refusing foreground run outside expected screen: expected STY suffix %s, found %s\n' \
      "$screen_name" "${sty:-<unset>}" >&2
    return 1
  fi
}

parallel_screen_exists() {
  command -v screen >/dev/null || return 1
  screen -ls "$screen_name" >/dev/null 2>&1
}

require_no_parallel_screen() {
  if parallel_screen_exists; then
    printf 'refusing to reuse existing parallel VID R2 screen session: %s\n' "$screen_name" >&2
    return 1
  fi
}

validate_config() {
  uv run python - "$config_path" <<'PY'
from pathlib import Path
import sys

from keyframe.input_adapter import ManifestAdapter, sha256_file
from keyframe.policy_suite import FROZEN_NON_ALL_FRAMES_POLICY_IDS, load_suite_config
from keyframe.policy_suite_parallel import _validate_manifest_layout

config = load_suite_config(Path(sys.argv[1]))
actual_hash = sha256_file(config.manifest)
with config.manifest.open(encoding="utf-8") as handle:
    actual_rows = sum(1 for _ in handle)
if config.expected_manifest_sha256 != actual_hash:
    raise SystemExit(f"manifest SHA256 mismatch for {config.manifest}: {actual_hash}")
if config.expected_row_count != actual_rows:
    raise SystemExit(f"manifest row-count mismatch for {config.manifest}: {actual_rows}")
if config.parallel_workers != 8:
    raise SystemExit(f"parallel_workers must be 8, found {config.parallel_workers}")
if tuple(spec.policy_id for spec in config.policies) != FROZEN_NON_ALL_FRAMES_POLICY_IDS:
    raise SystemExit("parallel VID suite must use the frozen nine non-All-Frames policies")
if not config.image_root.is_dir():
    raise SystemExit(f"image root is not a directory: {config.image_root}")
spans = _validate_manifest_layout(
    ManifestAdapter(config.manifest, config.image_root, dataset=config.dataset, split=config.split)
)
actual_videos = len(spans)
if config.expected_video_count != actual_videos:
    raise SystemExit(f"manifest video-count mismatch for {config.manifest}: {actual_videos}")
print(f"config={config.source_config_path}")
print(f"config_sha256={config.source_config_sha256}")
print(f"manifest={config.manifest}")
print(f"manifest_sha256={actual_hash}")
print(f"source_row_count={actual_rows}")
print(f"source_video_count={actual_videos}")
print(f"image_root={config.image_root}")
print(f"output_dir={config.output_dir.resolve()}")
print(f"parallel_workers={config.parallel_workers}")
print(f"policy_ids={','.join(spec.policy_id for spec in config.policies)}")
PY
}

parallel_namespace_is_clear() {
  local context="$1"
  local collision
  shopt -s nullglob
  local parallel_paths=(
    "$repo_root/logs"/*"$parallel_id"*
    "$repo_root/outputs"/*"$parallel_id"*
    "$repo_root/outputs"/.*"$parallel_id"*
  )
  shopt -u nullglob
  for collision in "${parallel_paths[@]}"; do
    if [[ "$context" == "foreground" && "$collision" == "$screen_log_path" ]]; then
      continue
    fi
    if [[ -e "$collision" ]]; then
      printf 'refusing parallel VID R2 namespace collision: %s\n' "$collision" >&2
      return 1
    fi
  done
}

output_dir_from_config() {
  uv run python - "$config_path" <<'PY'
from pathlib import Path
import sys
from keyframe.policy_suite import load_suite_config
print(load_suite_config(Path(sys.argv[1])).output_dir.resolve())
PY
}

require_distinct_from_preserved_evidence() {
  local output_dir="$1"
  local protected_path
  local launch_paths=("$log_path" "$screen_log_path" "$output_dir")
  local protected_paths=(
    "$failed_initial_log_path"
    "$failed_initial_ua_staging_dir"
    "$serial_retry_log_path"
    "$serial_retry_screen_log_path"
    "$consumed_parallel_log_path"
    "$consumed_parallel_screen_log_path"
    "$consumed_parallel_r1_log_path"
    "$consumed_parallel_r1_screen_log_path"
    "${protected_output_dirs[@]}"
    "${protected_staging_dirs[@]}"
  )
  local launch_path
  local protected_prefix
  for launch_path in "${launch_paths[@]}"; do
    for protected_path in "${protected_paths[@]}"; do
      if [[ "$launch_path" == "$protected_path" ]]; then
        printf 'refusing parallel VID R2 evidence collision: %s\n' "$launch_path" >&2
        return 1
      fi
    done
    for protected_prefix in "${protected_staging_prefixes[@]}"; do
      if [[ "$launch_path" == "$protected_prefix"* ]]; then
        printf 'refusing parallel VID R2 evidence collision: %s\n' "$launch_path" >&2
        return 1
      fi
    done
  done
}

print_preserved_evidence() {
  printf 'preserved_failed_initial_log=%s\n' "$failed_initial_log_path"
  printf 'preserved_failed_initial_ua_staging_dir=%s\n' "$failed_initial_ua_staging_dir"
  printf 'preserved_serial_retry_log=%s\n' "$serial_retry_log_path"
  printf 'preserved_serial_retry_screen_log=%s\n' "$serial_retry_screen_log_path"
  printf 'preserved_accepted_ua_retry_output=%s\n' "$accepted_ua_retry_output"
  printf 'preserved_consumed_parallel_log=%s\n' "$consumed_parallel_log_path"
  printf 'preserved_consumed_parallel_screen_log=%s\n' "$consumed_parallel_screen_log_path"
  printf 'preserved_consumed_parallel_r1_log=%s\n' "$consumed_parallel_r1_log_path"
  printf 'preserved_consumed_parallel_r1_screen_log=%s\n' "$consumed_parallel_r1_screen_log_path"
  printf 'screen_log=%s\n' "$screen_log_path"
}

preflight() {
  local context="$1"
  cd "$repo_root"
  require_expected_launch_commit
  case "$context" in
    external) require_no_parallel_screen ;;
    foreground) require_foreground_screen ;;
    *) printf 'invalid preflight context: %s\n' "$context" >&2; return 2 ;;
  esac
  if [[ -e "$log_path" ]]; then
    printf 'refusing to overwrite parallel VID R2 log: %s\n' "$log_path" >&2
    return 1
  fi
  if [[ "$context" == "external" && -e "$screen_log_path" ]]; then
    printf 'refusing to overwrite parallel VID R2 screen log: %s\n' "$screen_log_path" >&2
    return 1
  fi
  parallel_namespace_is_clear "$context"
  validate_config
  local output_dir
  output_dir="$(output_dir_from_config)"
  require_distinct_from_preserved_evidence "$output_dir"
  if [[ -e "$output_dir" ]]; then
    printf 'refusing to overwrite parallel VID R2 output: %s\n' "$output_dir" >&2
    return 1
  fi
  print_preserved_evidence
}

run_foreground() {
  report_foreground_exit() {
    local status="$?"
    trap - EXIT
    printf 'launcher_exit_code=%s\n' "$status"
    exit "$status"
  }
  trap report_foreground_exit EXIT
  preflight foreground
  mkdir -p "$(dirname "$log_path")"
  {
    printf 'started_utc='
    date -u +%Y-%m-%dT%H:%M:%SZ
    printf 'git_commit=%s\n' "$expected_launch_commit"
    printf 'screen_name=%s\n' "$screen_name"
    print_preserved_evidence
    printf 'launch_command='
    printf '%q ' "$script_path" --run-foreground --expected-launch-commit "$expected_launch_commit"
    printf '\n'
    validate_config
  } | tee "$log_path"

  local command=(uv run python -u -m keyframe.policy_suite_parallel_cli --config "$config_path" --workers 8 --progress-log-seconds 30)
  printf 'command=' | tee -a "$log_path"
  printf '%q ' "${command[@]}" | tee -a "$log_path"
  printf '\n' | tee -a "$log_path"
  "${command[@]}" 2>&1 | tee -a "$log_path"
}

main() {
  local mode="--print-screen-command"
  while (($#)); do
    case "$1" in
      --print-screen-command|--preflight|--launch|--run-foreground) mode="$1" ;;
      --expected-launch-commit)
        shift
        (($#)) || { usage; exit 2; }
        expected_launch_commit="$1"
        ;;
      *) usage; exit 2 ;;
    esac
    shift
  done

  case "$mode" in
    --print-screen-command) require_expected_launch_commit; print_screen_command ;;
    --preflight) preflight external ;;
    --launch)
      preflight external
      command -v screen >/dev/null || {
        printf 'screen is required to launch the P35 VID parallel R2 calibration suite\n' >&2
        exit 1
      }
      print_screen_command
      screen -L -Logfile "$screen_log_path" -dmS "$screen_name" \
        "$script_path" --run-foreground --expected-launch-commit "$expected_launch_commit"
      ;;
    --run-foreground) run_foreground ;;
  esac
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  main "$@"
fi
