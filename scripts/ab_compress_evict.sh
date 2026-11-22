#!/usr/bin/env bash
# Three arms isolate allocator overhead from the text-budget policy. CUDA required.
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
for arm in baseline allocator text_budget; do
  export KV_EMPTY_CACHE_EACH_STEP=0 CE_TEXT_MIN=0 CE_RECENT_FIRST=0
  if [[ "$arm" == baseline ]]; then export KV_EMPTY_CACHE_EACH_STEP=1; fi
  if [[ "$arm" == text_budget ]]; then export CE_TEXT_MIN=32 CE_RECENT_FIRST=1; fi
  export OUTPUT_ROOT="$output_root/$arm"
  bash "$project_dir/scripts/${mode}_qwen_chartqa.sh" "$@"
done
