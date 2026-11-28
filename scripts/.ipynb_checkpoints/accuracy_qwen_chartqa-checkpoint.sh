#!/usr/bin/env bash
# ChartQA only. Defaults to all five methods and two prune ratios (0.95, 0.5).
# Example: METHODS=streamingllm RATIOS=0.95 bash scripts/accuracy_qwen_chartqa.sh
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export TASKS=chartqa
export METHODS="${METHODS:-dual_scored compress_evict}"
export RATIOS="${RATIOS:-0.9 0.8}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$project_dir/runs/qwen-chartqa-$(date +%Y%m%d-%H%M%S)}"
exec bash "$project_dir/scripts/accuracy_qwen_local.sh" "$@"
