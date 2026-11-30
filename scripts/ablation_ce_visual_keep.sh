#!/usr/bin/env bash
# Visual-factor Compress-Evict: vary only the visual keep ratio on ChartQA.
# Default: full accuracy evaluation at prune=0.95, four visual keep ratios.
# MODE=profile measures fixed-length generation instead of answer accuracy.
# Other CE parameters are inherited unchanged; factor attention stays enabled.
# Example: RATIOS="0.5 0.8 0.9 0.95" bash scripts/ablation_ce_visual_keep.sh
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
mode="${MODE:-accuracy}"
case "$mode" in
  accuracy|profile) ;;
  *) echo 'MODE must be accuracy or profile' >&2; exit 1 ;;
esac
ablation_root="${OUTPUT_ROOT:-$project_dir/runs/ce-visual-keep-$mode-$(date +%Y%m%d-%H%M%S)}"
export METHODS=compress_evict
export RATIOS="${RATIOS:-0.9 0.8}"
export CE_FACTOR_ATTENTION=1

for visual_keep in 1 0.75 0.5 0.25; do
  export CE_VISUAL_KEEP_RATIO="$visual_keep"
  export OUTPUT_ROOT="$ablation_root/keep_$visual_keep"
  printf 'Visual keep ablation: keep=%s prune=%s mode=%s output=%s\n' \
    "$CE_VISUAL_KEEP_RATIO" "$RATIOS" "$mode" "$OUTPUT_ROOT"
  bash "$project_dir/scripts/${mode}_qwen_chartqa.sh" "$@"
done
