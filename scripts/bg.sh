#!/usr/bin/env bash
# Run a script in the background with nohup, writing its output to logs/<name>.log.
# Usage: bash scripts/bg.sh <name> <command> [args...]
# Example: METHODS=dual_scored RATIOS=0.9 bash scripts/bg.sh lite_accuracy bash scripts/accuracy_qwen_lite.sh
set -euo pipefail
if (( $# < 2 )); then
  echo "Usage: bash scripts/bg.sh <name> <command> [args...]" >&2
  exit 1
fi
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
name="$1"; shift
mkdir -p "$project_dir/logs"
log="$project_dir/logs/$name.log"
if [[ -e "$log" ]]; then
  log="$project_dir/logs/$name-$(date +%Y%m%d-%H%M%S).log"
fi
cd "$project_dir"
nohup "$@" > "$log" 2>&1 < /dev/null &
echo "PID $! -> $log"
