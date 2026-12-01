#!/usr/bin/env bash
# Lite (~500-sample) versions of the four default tasks, from lmms-lab/LMMs-Eval-Lite.
# METHODS / RATIOS / LIMIT behave as in accuracy_qwen_local.sh (LIMIT unset = full lite split).
# Example: LIMIT=100 METHODS=snapkv RATIOS=0.9 bash scripts/accuracy_qwen_lite.sh
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export TASKS="${TASKS:-chartqa_lite,textvqa_val_lite,docvqa_val_lite,vizwiz_vqa_val_lite}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$project_dir/runs/qwen-lite-$(date +%Y%m%d-%H%M%S)}"
exec bash "$project_dir/scripts/accuracy_qwen_local.sh" "$@"
