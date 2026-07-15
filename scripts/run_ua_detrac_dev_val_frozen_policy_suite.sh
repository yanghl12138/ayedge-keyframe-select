#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

log_dir="logs"
mkdir -p "$log_dir"
log_path="$log_dir/ua_detrac_dev_val_frozen_policy_suite.log"
command=(uv run python -m keyframe.policy_suite_cli --config configs/ua_detrac_dev_val_frozen_policy_suite.json)

{
  printf 'started_utc='
  date -u +%Y-%m-%dT%H:%M:%SZ
  printf 'git_commit='
  git rev-parse HEAD
  printf 'command='
  printf '%q ' "${command[@]}"
  printf '\n'
} | tee "$log_path"

"${command[@]}" 2>&1 | tee -a "$log_path"
