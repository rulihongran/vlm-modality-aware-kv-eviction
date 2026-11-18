#!/usr/bin/env bash
# Usage: TASKS=chartqa LIMIT=2 METHODS=streamingllm RATIOS=0.9 bash scripts/accuracy_qwen_local.sh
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
# AutoDL persistent data disk
export AUTODL_TMP="${AUTODL_TMP:-/root/autodl-tmp}"

# Hugging Face model cache
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export HF_HOME="${HF_HOME:-$AUTODL_TMP/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"

# Hugging Face datasets cache
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"

# General cache directories
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$AUTODL_TMP/.cache}"
export TORCH_HOME="${TORCH_HOME:-$AUTODL_TMP/torch}"
export TMPDIR="${TMPDIR:-$AUTODL_TMP/tmp}"

# Evaluation output
export OUTPUT_ROOT="${OUTPUT_ROOT:-$AUTODL_TMP/runs/qwen-local-$(date +%Y%m%d-%H%M%S)}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MODEL_TYPE="${MODEL_TYPE:-qwen-8B}"
export MODEL_DTYPE="${MODEL_DTYPE:-float16}"
export IMAGE_MAX_TOKEN_NUM="${IMAGE_MAX_TOKEN_NUM:-1024}"
export MAX_GENERATED_TOKENS="${MAX_GENERATED_TOKENS:-32}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OUTPUT_ROOT="${OUTPUT_ROOT:-$project_dir/runs/qwen-local-$(date +%Y%m%d-%H%M%S)}"
ckpt="${CKPT:-Qwen/Qwen3-VL-8B-Instruct}"
num_processes="${NUM_PROCESSES:-1}"
mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE" "$TMPDIR" "$OUTPUT_ROOT"
python scripts/check_qwen_local.py
visible=$(python -c 'import torch; print(torch.cuda.device_count())')
if (( num_processes < 1 || num_processes > visible )); then
  echo "Invalid NUM_PROCESSES=$num_processes; visible GPUs=$visible" >&2
  exit 1
fi
launch_args=(--num_processes "$num_processes" --num_machines 1 --mixed_precision no --dynamo_backend no --main_process_port "${MAIN_PROCESS_PORT:-29507}")
if (( num_processes > 1 )); then launch_args+=(--multi_gpu); fi
extra_args=()
if [[ -n "${LIMIT:-}" ]]; then extra_args+=(--limit "$LIMIT"); fi
read -r -a methods <<< "${METHODS:-streamingllm h2o snapkv dual_scored compress_evict}"
read -r -a ratios <<< "${RATIOS:-0.95 0.9 0.8 0.5}"
printf 'Checkpoint=%s Processes=%s Output=%s\n' "$ckpt" "$num_processes" "$OUTPUT_ROOT"
for method in "${methods[@]}"; do
  for ratio in "${ratios[@]}"; do
    export KV_CACHE_TYPE="$method" PRUNE_RATIO="$ratio"
    run_dir="$OUTPUT_ROOT/$method/prune_$ratio"
    mkdir -p "$run_dir"
    accelerate launch "${launch_args[@]}" -m lmms_eval --model qwen3_vl \
      --model_args "pretrained=$ckpt,attn_implementation=eager,dtype=$MODEL_DTYPE" \
      --tasks "${TASKS:-chartqa,textvqa_val,docvqa_val,vizwiz_vqa_val}" \
      --verbosity DEBUG --batch_size 1 --log_samples --log_samples_suffix reproduce \
      --output_path "$run_dir" "${extra_args[@]}" "$@" 2>&1 | tee "$run_dir/console.log"
  done
done