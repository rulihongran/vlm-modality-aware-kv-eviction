#!/usr/bin/env bash
# 2x2 ablation of dual_scored's two modality-specific signals on ChartQA:
#   full            visual neighbour diversity + text recency (defaults)
#   no_diversity    DS_DIVERSITY=0      (visual = attention + value norm; redundancy r = 0)
#   no_recency      DS_RECENCY_WEIGHT=0 (text = attention only)
#   no_both         both off
# Compare against the existing h2o / streamingllm runs as reference rows.
# MODE=accuracy (default) runs lmms-eval; MODE=profile runs the profiler.
# ARMS selects a subset; RATIOS falls through to the underlying script's default.
# Example: ARMS="full no_both" RATIOS=0.9 bash scripts/ablation_dual_scored.sh
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
mode="${MODE:-accuracy}"
case "$mode" in
  profile|accuracy) ;;
  *) echo 'MODE must be profile or accuracy' >&2; exit 1 ;;
esac
read -r -a arms <<< "${ARMS:-full no_diversity no_recency no_both}"
output_root="${OUTPUT_ROOT:-$project_dir/runs/ds-ablation-$(date +%Y%m%d-%H%M%S)}"
export METHODS=dual_scored

for arm in "${arms[@]}"; do
  # Reset both switches every arm so values never leak from the caller or a previous arm.
  export DS_DIVERSITY=1 DS_RECENCY_WEIGHT="${ABLATION_RECENCY_WEIGHT:-1.0}"
  case "$arm" in
    full) ;;
    no_diversity) export DS_DIVERSITY=0 ;;
    no_recency) export DS_RECENCY_WEIGHT=0 ;;
    no_both) export DS_DIVERSITY=0 DS_RECENCY_WEIGHT=0 ;;
    *) echo "unknown arm: $arm (expected full, no_diversity, no_recency, no_both)" >&2; exit 1 ;;
  esac
  echo "=== arm=$arm DS_DIVERSITY=$DS_DIVERSITY DS_RECENCY_WEIGHT=$DS_RECENCY_WEIGHT ==="
  export OUTPUT_ROOT="$output_root/$arm"
  bash "$project_dir/scripts/${mode}_qwen_chartqa.sh" "$@"
done
