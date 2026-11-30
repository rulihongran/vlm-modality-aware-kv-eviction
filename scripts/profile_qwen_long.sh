#!/usr/bin/env bash
# Long-context profiling, to show where KV eviction pays off in decode latency and GPU memory.
# ChartQA (~400 prompt tokens, 16 generated) keeps the full KV at ~56 MiB against ~16.7 GB of weights, so
# eviction can only add overhead there. Here: high-resolution DocVQA pages with up to IMAGE_MAX_TOKEN_NUM
# visual tokens and GEN_TOKENS generated tokens, so the KV is hundreds of MiB and grows during decode.
# The vision encoder uses SDPA (its eager attention runs out of memory at this resolution); the LLM stays
# eager for every method, so the comparison is unchanged. On a 32 GB V100, eager prefill fits ~4k tokens.
# Compare decode_peak_gpu_mib / decode_over_weights_mib and tpot_ms / tpot_last_ms in summary.csv;
# full_patched separates the patched generate() loop's overhead from the eviction itself.
# Example: NUM_SAMPLES=5 METHODS="full full_patched snapkv dual_scored" bash scripts/profile_qwen_long.sh
# Operator report only (see profile_qwen.py): bash scripts/profile_qwen_long.sh --torch-profile 2 --torch-profile-only
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export TASKS="${TASKS:-docvqa_val}"
export IMAGE_MAX_TOKEN_NUM="${IMAGE_MAX_TOKEN_NUM:-4096}"
export NUM_SAMPLES="${NUM_SAMPLES:-20}"
export GEN_TOKENS="${GEN_TOKENS:-256}"
export RATIOS="${RATIOS:-0.9 0.8}"
export WARMUP="${WARMUP:-1}"
# 1: re-score and evict after every decode step (as in the accuracy runs). 0: compress once after prefill and
# decode on that cache (SnapKV / DAVID protocol), so decode pays no per-step eviction cost.
export KV_DECODE_EVICT="${KV_DECODE_EVICT:-1}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$project_dir/runs/qwen-profile-long-evict${KV_DECODE_EVICT}-$(date +%Y%m%d-%H%M%S)}"
# One visual token covers a 32x32 patch (16px patches, 2x2 merge).
exec bash "$project_dir/scripts/profile_qwen_local.sh" \
  --max-pixels "$((IMAGE_MAX_TOKEN_NUM * 32 * 32))" --vision-attn sdpa "$@"
