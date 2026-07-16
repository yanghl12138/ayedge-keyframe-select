#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
script_path="$repo_root/scripts/$(basename "${BASH_SOURCE[0]}")"
retry_id="retry_20260716"
screen_name="p35_kcal_keyframe_suites_${retry_id}"
log_path="$repo_root/logs/p35_training_calibration_policy_suites_${retry_id}.log"
screen_log_path="$repo_root/logs/p35_training_calibration_policy_suites_${retry_id}.screen.log"
failed_log_path="$repo_root/logs/p35_training_calibration_policy_suites.log"
failed_ua_staging_dir="$repo_root/outputs/.ua_detrac_dev_train_p35_training_calibration.staging-2b9ee0cc2ef3403eb9bc18e60bda64fa"
failed_retry_launch_commit="1c46002085aa260336c1a89b3bec7654a567e22e"
old_output_dirs=(
  "$repo_root/outputs/ua_detrac_dev_train_p35_training_calibration"
  "$repo_root/outputs/imagenet_vid_train_p35_training_calibration"
)
config_paths=(
  "$repo_root/configs/ua_detrac_dev_train_p35_training_calibration_${retry_id}_policy_suite.json"
  "$repo_root/configs/imagenet_vid_train_p35_training_calibration_${retry_id}_policy_suite.json"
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
    printf 'refusing retry launch from unexpected commit: expected %s, found %s\n' "$expected_launch_commit" "$actual_commit" >&2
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

retry_screen_exists() {
  command -v screen >/dev/null || return 1
  screen -ls "$screen_name" >/dev/null 2>&1
}

require_no_retry_screen() {
  if retry_screen_exists; then
    printf 'refusing to reuse existing retry screen session: %s\n' "$screen_name" >&2
    return 1
  fi
}

validate_config() {
  local config_path="$1"
  uv run python - "$config_path" <<'PY'
from pathlib import Path
import sys

from keyframe.input_adapter import sha256_file
from keyframe.policy_suite import load_suite_config

config = load_suite_config(Path(sys.argv[1]))
actual_hash = sha256_file(config.manifest)
actual_rows = sum(1 for _ in config.manifest.open(encoding="utf-8"))
if config.expected_manifest_sha256 != actual_hash:
    raise SystemExit(f"manifest SHA256 mismatch for {config.manifest}: {actual_hash}")
if config.expected_row_count != actual_rows:
    raise SystemExit(f"manifest row-count mismatch for {config.manifest}: {actual_rows}")
if not config.image_root.is_dir():
    raise SystemExit(f"image root is not a directory: {config.image_root}")
print(f"config={config.source_config_path}")
print(f"config_sha256={config.source_config_sha256}")
print(f"manifest={config.manifest}")
print(f"manifest_sha256={actual_hash}")
print(f"source_row_count={actual_rows}")
print(f"image_root={config.image_root}")
print(f"output_dir={config.output_dir.resolve()}")
print(f"policy_ids={','.join(spec.policy_id for spec in config.policies)}")
PY
}

retry_namespace_is_clear() {
  local context="$1"
  local collision
  shopt -s nullglob
  local retry_paths=(
    "$repo_root/logs"/*"$retry_id"*
    "$repo_root/outputs"/*"$retry_id"*
    "$repo_root/outputs"/.*"$retry_id"*
  )
  shopt -u nullglob
  for collision in "${retry_paths[@]}"; do
    if [[ "$context" == "foreground" && "$collision" == "$screen_log_path" ]]; then
      continue
    fi
    if [[ -e "$collision" ]]; then
      printf 'refusing retry namespace collision: %s\n' "$collision" >&2
      return 1
    fi
  done
}

preflight() {
  local context="$1"
  cd "$repo_root"
  require_expected_launch_commit
  case "$context" in
    external)
      require_no_retry_screen
      ;;
    foreground)
      require_foreground_screen
      ;;
    *)
      printf 'invalid preflight context: %s\n' "$context" >&2
      return 2
      ;;
  esac
  if [[ -e "$log_path" ]]; then
    printf 'refusing to overwrite retry log: %s\n' "$log_path" >&2
    return 1
  fi
  if [[ "$context" == "external" && -e "$screen_log_path" ]]; then
    printf 'refusing to overwrite retry screen log: %s\n' "$screen_log_path" >&2
    return 1
  fi
  local old_output_dir
  for old_output_dir in "${old_output_dirs[@]}"; do
    if [[ -e "$old_output_dir" ]]; then
      printf 'refusing old accepted-output collision: %s\n' "$old_output_dir" >&2
      return 1
    fi
  done
  retry_namespace_is_clear "$context"
  local config_path output_dir
  for config_path in "${config_paths[@]}"; do
    validate_config "$config_path"
    output_dir="$(uv run python - "$config_path" <<'PY'
from pathlib import Path
import sys
from keyframe.policy_suite import load_suite_config
print(load_suite_config(Path(sys.argv[1])).output_dir.resolve())
PY
)"
    if [[ -e "$output_dir" ]]; then
      printf 'refusing to overwrite retry output: %s\n' "$output_dir" >&2
      return 1
    fi
  done
  printf 'preserved_failed_log=%s\n' "$failed_log_path"
  printf 'preserved_failed_ua_staging_dir=%s\n' "$failed_ua_staging_dir"
  printf 'preserved_failed_retry_launch_commit=%s\n' "$failed_retry_launch_commit"
  printf 'screen_log=%s\n' "$screen_log_path"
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
    printf 'screen_log=%s\n' "$screen_log_path"
    printf 'preserved_failed_log=%s\n' "$failed_log_path"
    printf 'preserved_failed_ua_staging_dir=%s\n' "$failed_ua_staging_dir"
    printf 'preserved_failed_retry_launch_commit=%s\n' "$failed_retry_launch_commit"
    printf 'launch_command='
    printf '%q ' "$script_path" --run-foreground --expected-launch-commit "$expected_launch_commit"
    printf '\n'
    local config_path
    for config_path in "${config_paths[@]}"; do
      validate_config "$config_path"
    done
  } | tee "$log_path"

  local config_path
  for config_path in "${config_paths[@]}"; do
    local command=(uv run python -m keyframe.policy_suite_cli --config "$config_path")
    printf 'command=' | tee -a "$log_path"
    printf '%q ' "${command[@]}" | tee -a "$log_path"
    printf '\n' | tee -a "$log_path"
    "${command[@]}" 2>&1 | tee -a "$log_path"
  done
}

main() {
  local mode="--print-screen-command"
  while (($#)); do
    case "$1" in
      --print-screen-command|--preflight|--launch|--run-foreground)
        mode="$1"
        ;;
      --expected-launch-commit)
        shift
        (($#)) || { usage; exit 2; }
        expected_launch_commit="$1"
        ;;
      *)
        usage
        exit 2
        ;;
    esac
    shift
  done

  case "$mode" in
    --print-screen-command)
      require_expected_launch_commit
      print_screen_command
      ;;
    --preflight)
      preflight external
      ;;
    --launch)
      preflight external
      command -v screen >/dev/null || {
        printf 'screen is required to launch the P35 calibration retry suites\n' >&2
        exit 1
      }
      print_screen_command
      screen -L -Logfile "$screen_log_path" -dmS "$screen_name" \
        "$script_path" --run-foreground --expected-launch-commit "$expected_launch_commit"
      ;;
    --run-foreground)
      run_foreground
      ;;
  esac
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  main "$@"
fi
