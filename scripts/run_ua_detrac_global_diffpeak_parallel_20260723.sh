#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
script_path="$repo_root/scripts/$(basename "${BASH_SOURCE[0]}")"

usage() {
  printf 'usage: %s {train|val} {--preflight|--launch|--run-foreground} --expected-launch-commit <40-char-git-commit>\n' "$(basename "$0")" >&2
}

suite="${1:-}"
mode="${2:-}"
shift $(( $# >= 2 ? 2 : $# ))
expected_launch_commit=""

while (($#)); do
  case "$1" in
    --expected-launch-commit)
      shift
      (($#)) || { usage; exit 2; }
      expected_launch_commit="$1"
      ;;
    *) usage; exit 2 ;;
  esac
  shift
done

case "$suite" in
  train)
    config_path="$repo_root/configs/ua_detrac_dev_train_global_diffpeak_policy_suite.json"
    output_name="ua_detrac_dev_train_global_diffpeak_20260723"
    screen_name="dp_global_ua_train_20260723"
    ;;
  val)
    config_path="$repo_root/configs/ua_detrac_dev_val_global_diffpeak_policy_suite.json"
    output_name="ua_detrac_dev_val_global_diffpeak_20260723"
    screen_name="dp_global_ua_val_20260723"
    ;;
  *) usage; exit 2 ;;
esac

case "$mode" in
  --preflight|--launch|--run-foreground) ;;
  *) usage; exit 2 ;;
esac

output_dir="$repo_root/outputs/$output_name"
staging_pattern="$repo_root/outputs/.$output_name.parallel-staging-*"
log_path="$repo_root/logs/$output_name.log"
screen_log_path="$repo_root/logs/$output_name.screen.log"

require_expected_launch_commit() {
  if [[ ! "$expected_launch_commit" =~ ^[0-9a-f]{40}$ ]]; then
    printf 'expected launch commit must be a lowercase 40-character Git commit\n' >&2
    return 2
  fi
  local actual_commit
  actual_commit="$(git -C "$repo_root" rev-parse HEAD)"
  if [[ "$actual_commit" != "$expected_launch_commit" ]]; then
    printf 'refusing launch from unexpected commit: expected %s, found %s\n' "$expected_launch_commit" "$actual_commit" >&2
    return 1
  fi
}

require_clean_worktree() {
  if [[ -n "$(git -C "$repo_root" status --porcelain)" ]]; then
    printf 'refusing launch from dirty worktree\n' >&2
    return 1
  fi
}

screen_exists() {
  screen -ls "$screen_name" >/dev/null 2>&1
}

require_no_staging_dir() {
  shopt -s nullglob
  local matches=( $staging_pattern )
  shopt -u nullglob
  if ((${#matches[@]})); then
    printf 'refusing existing parallel staging directory: %s\n' "${matches[0]}" >&2
    return 1
  fi
}

preflight() {
  local context="$1"
  cd "$repo_root"
  require_expected_launch_commit
  require_clean_worktree
  [[ -f "$config_path" ]] || { printf 'missing config: %s\n' "$config_path" >&2; return 1; }
  [[ ! -e "$output_dir" ]] || { printf 'refusing existing output directory: %s\n' "$output_dir" >&2; return 1; }
  [[ ! -e "$log_path" ]] || { printf 'refusing existing log path: %s\n' "$log_path" >&2; return 1; }
  require_no_staging_dir
  case "$context" in
    external)
      [[ ! -e "$screen_log_path" ]] || { printf 'refusing existing screen log path: %s\n' "$screen_log_path" >&2; return 1; }
      ! screen_exists || { printf 'refusing existing screen session: %s\n' "$screen_name" >&2; return 1; }
      ;;
    foreground)
      [[ -n "${STY:-}" && "${STY##*.}" == "$screen_name" ]] || {
        printf 'refusing foreground run outside expected screen: %s\n' "$screen_name" >&2
        return 1
      }
      ;;
    *) return 2 ;;
  esac
}

run_foreground() {
  trap 'status=$?; printf "launcher_exit_code=%s\\n" "$status" | tee -a "$log_path"; exit "$status"' EXIT
  preflight foreground
  mkdir -p "$repo_root/logs"
  local command=(uv run python -u -m keyframe.policy_suite_parallel_cli --config "$config_path" --workers 8 --progress-log-seconds 30)
  {
    printf 'started_utc='; date -u +%Y-%m-%dT%H:%M:%SZ
    printf 'git_commit=%s\n' "$expected_launch_commit"
    printf 'suite=%s\n' "$suite"
    printf 'screen_name=%s\n' "$screen_name"
    printf 'config=%s\n' "$config_path"
    printf 'output_dir=%s\n' "$output_dir"
    printf 'workers=8\nprogress_log_seconds=30\ncommand='
    printf '%q ' "${command[@]}"
    printf '\n'
  } | tee "$log_path"
  "${command[@]}" 2>&1 | tee -a "$log_path"
}

case "$mode" in
  --preflight) preflight external ;;
  --run-foreground) run_foreground ;;
  --launch)
    preflight external
    command -v screen >/dev/null || { printf 'screen is required\n' >&2; exit 1; }
    screen -L -Logfile "$screen_log_path" -dmS "$screen_name" \
      "$script_path" "$suite" --run-foreground --expected-launch-commit "$expected_launch_commit"
    ;;
esac
