#!/usr/bin/env bash
# Run this branch's all-token compression through the existing evaluation pipeline.
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
mode="${MODE:-accuracy}"
case "$mode" in
  accuracy|profile) ;;
  *) echo 'MODE must be accuracy or profile' >&2; exit 1 ;;
esac
export METHODS=compress_evict
export RATIOS="${RATIOS:-0.5 0.8 0.9 0.95}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$project_dir/runs/ablation-compress-only-$mode-$(date +%Y%m%d-%H%M%S)}"
printf 'Ablation: compress ALL tokens, no modality selection or eviction; mode=%s\n' "$mode"
bash "$project_dir/scripts/${mode}_qwen_chartqa.sh" "$@"
