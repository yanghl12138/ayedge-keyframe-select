#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
script_path="$repo_root/scripts/$(basename "${BASH_SOURCE[0]}")"
screen_name="p35_kcal_keyframe_suites"
log_path="$repo_root/logs/p35_training_calibration_policy_suites.log"
config_paths=(
  "$repo_root/configs/ua_detrac_dev_train_p35_training_calibration_policy_suite.json"
  "$repo_root/configs/imagenet_vid_train_p35_training_calibration_policy_suite.json"
)

print_screen_command() {
  printf 'screen -dmS %q %q --run-foreground\n' "$screen_name" "$script_path"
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

preflight() {
  cd "$repo_root"
  if [[ -e "$log_path" ]]; then
    printf 'refusing to overwrite existing P35 calibration log: %s\n' "$log_path" >&2
    return 1
  fi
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
      printf 'refusing to overwrite existing P35 calibration output: %s\n' "$output_dir" >&2
      return 1
    fi
  done
}

run_foreground() {
  preflight
  mkdir -p "$(dirname "$log_path")"
  {
    printf 'started_utc='
    date -u +%Y-%m-%dT%H:%M:%SZ
    printf 'git_commit='
    git rev-parse HEAD
    printf 'screen_name=%s\n' "$screen_name"
    printf 'launch_command='
    printf '%q ' "$script_path" --run-foreground
    printf '\n'
    for config_path in "${config_paths[@]}"; do
      validate_config "$config_path"
    done
  } | tee "$log_path"

  for config_path in "${config_paths[@]}"; do
    command=(uv run python -m keyframe.policy_suite_cli --config "$config_path")
    printf 'command=' | tee -a "$log_path"
    printf '%q ' "${command[@]}" | tee -a "$log_path"
    printf '\n' | tee -a "$log_path"
    "${command[@]}" 2>&1 | tee -a "$log_path"
  done
}

case "${1:---print-screen-command}" in
  --print-screen-command)
    print_screen_command
    ;;
  --launch)
    cd "$repo_root"
    preflight
    command -v screen >/dev/null || {
      printf 'screen is required to launch the P35 calibration suites\n' >&2
      exit 1
    }
    if screen -ls "$screen_name" >/dev/null 2>&1; then
      printf 'refusing to reuse existing screen session: %s\n' "$screen_name" >&2
      exit 1
    fi
    print_screen_command
    screen -dmS "$screen_name" "$script_path" --run-foreground
    ;;
  --run-foreground)
    run_foreground
    ;;
  *)
    printf 'usage: %s [--print-screen-command|--launch|--run-foreground]\n' "$(basename "$0")" >&2
    exit 2
    ;;
esac
