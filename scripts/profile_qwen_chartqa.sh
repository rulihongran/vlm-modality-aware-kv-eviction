#!/usr/bin/env bash
# ChartQA only. Defaults to full, dual_scored and compress_evict at prune ratios 0.9 and 0.8,
# 50 samples, 16 generated tokens (ChartQA's max_new_tokens).
# Example: NUM_SAMPLES=5 METHODS="full streamingllm" RATIOS=0.95 bash scripts/profile_qwen_chartqa.sh
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export TASKS=chartqa
export RATIOS="${RATIOS:-0.9 0.8}"
export GEN_TOKENS="${GEN_TOKENS:-16}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$project_dir/runs/qwen-profile-chartqa-$(date +%Y%m%d-%H%M%S)}"
exec bash "$project_dir/scripts/profile_qwen_local.sh" "$@"
