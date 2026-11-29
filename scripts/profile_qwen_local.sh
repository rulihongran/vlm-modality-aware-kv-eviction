#!/usr/bin/env bash
# KV cache memory / latency / throughput profiling on one GPU (see scripts/profile_qwen.py).
# Usage: TASKS=chartqa NUM_SAMPLES=5 METHODS="full snapkv" RATIOS=0.9 bash scripts/profile_qwen_local.sh
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
venv_dir="${VENV_DIR:-$project_dir/.venv-qwen}"
if [[ ! -x "$venv_dir/bin/python" ]]; then
  echo 'Run bash scripts/setup_qwen_local.sh first' >&2
  exit 1
fi
source "$venv_dir/bin/activate"
export PYTHONPATH="$project_dir${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export HF_HOME="${HF_HOME:-/workspace/.hf_home}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export TMPDIR="${TMPDIR:-/workspace/tmp}"
# Timing must not be shared with other work: profile on exactly one GPU.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}"
export MODEL_TYPE="${MODEL_TYPE:-qwen-8B}"
export MODEL_DTYPE="${MODEL_DTYPE:-float16}"
export IMAGE_MAX_TOKEN_NUM="${IMAGE_MAX_TOKEN_NUM:-1024}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OUTPUT_ROOT="${OUTPUT_ROOT:-$project_dir/runs/qwen-profile-$(date +%Y%m%d-%H%M%S)}"
ckpt="${CKPT:-Qwen/Qwen3-VL-8B-Instruct}"
mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE" "$TMPDIR" "$OUTPUT_ROOT"
python scripts/check_qwen_local.py
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
printf 'Checkpoint=%s GPU=%s Output=%s\n' "$ckpt" "$CUDA_VISIBLE_DEVICES" "$OUTPUT_ROOT"
python scripts/profile_qwen.py \
  --ckpt "$ckpt" \
  --task "${TASKS:-chartqa}" \
  --num-samples "${NUM_SAMPLES:-50}" \
  --gen-tokens "${GEN_TOKENS:-16}" \
  --warmup "${WARMUP:-2}" \
  --methods "${METHODS:-full full_patched streamingllm h2o snapkv dual_scored compress_evict}" \
  --ratios "${RATIOS:-0.95 0.9 0.8 0.5}" \
  --dtype "$MODEL_DTYPE" \
  --out "$OUTPUT_ROOT" "$@" 2>&1 | tee "$OUTPUT_ROOT/console.log"
