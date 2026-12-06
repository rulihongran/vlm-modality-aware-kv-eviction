#!/usr/bin/env bash
# Five arms isolate allocator, text policy, visual selection and factor attention. CUDA required.
# MODE=accuracy runs the same arms through lmms-eval; default MODE=profile.
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
mode="${MODE:-profile}"
case "$mode" in
  profile|accuracy) ;;
  *) echo 'MODE must be profile or accuracy' >&2; exit 1 ;;
esac
output_root="${OUTPUT_ROOT:-$project_dir/runs/ce-ab-$(date +%Y%m%d-%H%M%S)}"
export METHODS="${METHODS:-compress_evict}" RATIOS="${RATIOS:-0.95 0.5}"
for arm in baseline allocator text_budget visual_selection all_four; do
  export KV_EMPTY_CACHE_EACH_STEP=0 CE_TEXT_MIN=0 CE_RECENT_FIRST=0
  export CE_VISUAL_KEEP_RATIO=1 CE_FACTOR_ATTENTION=0
  if [[ "$arm" == baseline ]]; then export KV_EMPTY_CACHE_EACH_STEP=1; fi
  if [[ "$arm" != baseline && "$arm" != allocator ]]; then
    export CE_TEXT_MIN=32 CE_RECENT_FIRST=1
  fi
  if [[ "$arm" == visual_selection || "$arm" == all_four ]]; then
    export CE_VISUAL_KEEP_RATIO="${ABLATION_VISUAL_KEEP_RATIO:-0.5}"
  fi
  if [[ "$arm" == all_four ]]; then export CE_FACTOR_ATTENTION=1; fi
  export OUTPUT_ROOT="$output_root/$arm"
  bash "$project_dir/scripts/${mode}_qwen_chartqa.sh" "$@"
done
