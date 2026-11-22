#!/usr/bin/env bash
# ChartQA only. Defaults to the full cache, all five methods and two prune ratios (0.95, 0.5),
# 50 samples, 16 generated tokens (ChartQA's max_new_tokens).
# Example: NUM_SAMPLES=5 METHODS="full streamingllm" RATIOS=0.95 bash scripts/profile_qwen_chartqa.sh
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export TASKS=chartqa
export RATIOS="${RATIOS:-0.95 0.5}"
export GEN_TOKENS="${GEN_TOKENS:-16}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$project_dir/runs/qwen-profile-chartqa-$(date +%Y%m%d-%H%M%S)}"
exec bash "$project_dir/scripts/profile_qwen_local.sh" "$@"
