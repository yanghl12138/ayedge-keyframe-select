#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
script_path="$repo_root/scripts/$(basename "${BASH_SOURCE[0]}")"
uv_command=(/home/kokomi/.local/bin/uv run --no-sync)
suite_key=""
mode="--print-screen-command"

usage() {
  printf 'usage: %s --suite <ua-dev-train|ua-dev-val|ua-test|vid-train|vid-val> [--print-screen-command|--preflight|--launch|--run-foreground]\n' "$(basename "$0")" >&2
}

resolve_suite() {
  case "$suite_key" in
    ua-dev-train)
      config_path="$repo_root/configs/ua_detrac_dev_train_ssim_frame2frame_20260803_policy_suite.json"
      ;;
    ua-dev-val)
      config_path="$repo_root/configs/ua_detrac_dev_val_ssim_frame2frame_20260803_policy_suite.json"
      ;;
    ua-test)
      config_path="$repo_root/configs/ua_detrac_test_ssim_frame2frame_20260803_policy_suite.json"
      ;;
    vid-train)
      config_path="$repo_root/configs/imagenet_vid_train_ssim_frame2frame_20260803_policy_suite.json"
      ;;
    vid-val)
      config_path="$repo_root/configs/imagenet_vid_val_ssim_frame2frame_20260803_policy_suite.json"
      ;;
    *)
      usage
      return 2
      ;;
  esac
  namespace="ssim_f2f_${suite_key}_20260803"
  screen_name="$namespace"
  log_path="$repo_root/logs/${namespace}.log"
  screen_log_path="$repo_root/logs/${namespace}.screen.log"
}

print_screen_command() {
  printf 'screen -L -Logfile %q -dmS %q %q --suite %q --run-foreground\n' \
    "$screen_log_path" "$screen_name" "$script_path" "$suite_key"
}

require_foreground_screen() {
  local sty="${STY:-}"
  if [[ -z "$sty" || "${sty##*.}" != "$screen_name" ]]; then
    printf 'refusing foreground run outside expected screen: expected STY suffix %s, found %s\n' \
      "$screen_name" "${sty:-<unset>}" >&2
    return 1
  fi
}

require_no_screen() {
  command -v screen >/dev/null || return 0
  if screen -ls "$screen_name" >/dev/null 2>&1; then
    printf 'refusing to reuse existing SSIM-F2F screen session: %s\n' "$screen_name" >&2
    return 1
  fi
}

validate_config() {
  "${uv_command[@]}" python - "$config_path" <<'PY'
from pathlib import Path
import sys

from keyframe.input_adapter import ManifestAdapter, sha256_file
from keyframe.policy_suite import FROZEN_SSIM_FRAME2FRAME_POLICY_IDS, load_suite_config
from keyframe.policy_suite_parallel import _validate_manifest_layout

config = load_suite_config(Path(sys.argv[1]))
actual_hash = sha256_file(config.manifest)
if config.expected_manifest_sha256 != actual_hash:
    raise SystemExit(f"manifest SHA256 mismatch for {config.manifest}: {actual_hash}")
spans = _validate_manifest_layout(
    ManifestAdapter(config.manifest, config.image_root, dataset=config.dataset, split=config.split)
)
actual_rows = sum(span.frame_count for span in spans)
if config.expected_row_count != actual_rows:
    raise SystemExit(f"manifest row-count mismatch for {config.manifest}: {actual_rows}")
if config.expected_video_count != len(spans):
    raise SystemExit(f"manifest video-count mismatch for {config.manifest}: {len(spans)}")
if config.parallel_workers != 8:
    raise SystemExit(f"parallel_workers must be 8, found {config.parallel_workers}")
if tuple(spec.policy_id for spec in config.policies) != FROZEN_SSIM_FRAME2FRAME_POLICY_IDS:
    raise SystemExit("SSIM-F2F suite must use exactly 0.5/0.6/0.7 in frozen order")
print(f"config={config.source_config_path}")
print(f"config_sha256={config.source_config_sha256}")
print(f"manifest={config.manifest}")
print(f"manifest_sha256={actual_hash}")
print(f"source_row_count={actual_rows}")
print(f"source_video_count={len(spans)}")
print(f"logical_image_root={config.image_root}")
print(f"output_dir={config.output_dir.resolve()}")
print(f"parallel_workers={config.parallel_workers}")
print(f"policy_ids={','.join(spec.policy_id for spec in config.policies)}")
PY
}

output_dir_from_config() {
  "${uv_command[@]}" python - "$config_path" <<'PY'
from pathlib import Path
import sys
from keyframe.policy_suite import load_suite_config
print(load_suite_config(Path(sys.argv[1])).output_dir.resolve())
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
  if [[ -e "$log_path" ]]; then
    printf 'refusing to overwrite SSIM-F2F log: %s\n' "$log_path" >&2
    return 1
  fi
  if [[ "$context" == "external" && -e "$screen_log_path" ]]; then
    printf 'refusing to overwrite SSIM-F2F screen log: %s\n' "$screen_log_path" >&2
    return 1
  fi
  validate_config
  local output_dir
  output_dir="$(output_dir_from_config)"
  if [[ -e "$output_dir" ]]; then
    printf 'refusing to overwrite SSIM-F2F output: %s\n' "$output_dir" >&2
    return 1
  fi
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
    printf 'git_commit='
    git rev-parse HEAD
    printf 'screen_name=%s\n' "$screen_name"
    printf 'screen_log=%s\n' "$screen_log_path"
    printf 'launch_command='
    printf '%q ' "$script_path" --suite "$suite_key" --run-foreground
    printf '\n'
    validate_config
  } | tee "$log_path"

  local command=("${uv_command[@]}" python -m keyframe.policy_suite_parallel_cli --config "$config_path")
  printf 'command=' | tee -a "$log_path"
  printf '%q ' "${command[@]}" | tee -a "$log_path"
  printf '\n' | tee -a "$log_path"
  "${command[@]}" 2>&1 | tee -a "$log_path"
}

main() {
  while (($#)); do
    case "$1" in
      --suite)
        shift
        (($#)) || { usage; exit 2; }
        suite_key="$1"
        ;;
      --print-screen-command|--preflight|--launch|--run-foreground)
        mode="$1"
        ;;
      *)
        usage
        exit 2
        ;;
    esac
    shift
  done
  resolve_suite

  case "$mode" in
    --print-screen-command)
      print_screen_command
      ;;
    --preflight)
      preflight external
      ;;
    --launch)
      preflight external
      command -v screen >/dev/null || {
        printf 'screen is required to launch the SSIM-F2F suite\n' >&2
        exit 1
      }
      print_screen_command
      screen -L -Logfile "$screen_log_path" -dmS "$screen_name" \
        "$script_path" --suite "$suite_key" --run-foreground
      ;;
    --run-foreground)
      run_foreground
      ;;
  esac
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  main "$@"
fi
