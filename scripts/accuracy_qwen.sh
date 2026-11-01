#!/usr/bin/env bash
set -euo pipefail

# Preserve GPU visibility assigned by Slurm.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export MODEL_TYPE="${MODEL_TYPE:-qwen-8B}"
export MODEL_DTYPE="${MODEL_DTYPE:-bfloat16}"
export IMAGE_MAX_TOKEN_NUM="${IMAGE_MAX_TOKEN_NUM:-1024}"
export MAX_GENERATED_TOKENS="${MAX_GENERATED_TOKENS:-32}"

ckpt="${CKPT:-/root/share/Qwen3-VL-8B-Instruct}"
num_processes="${NUM_PROCESSES:-4}"
launch_args=(--num_processes "$num_processes" --main_process_port "${MAIN_PROCESS_PORT:-29507}")
if (( num_processes > 1 )); then
  launch_args+=(--multi_gpu)
fi
if [[ -n "${ACCELERATE_MIXED_PRECISION:-}" ]]; then
  launch_args+=(--mixed_precision "$ACCELERATE_MIXED_PRECISION")
fi


for method in streamingllm h2o snapkv dual_scored compress_evict
do
export KV_CACHE_TYPE=$method
  for ratio in 0.95 0.9 0.8 0.5
  do
  export PRUNE_RATIO=$ratio
  echo ${KV_CACHE_TYPE}
  echo ${PRUNE_RATIO}
  accelerate launch "${launch_args[@]}" -m lmms_eval --model qwen3_vl \
      --model_args "pretrained=$ckpt,attn_implementation=eager,dtype=$MODEL_DTYPE" \
      --tasks "chartqa,textvqa_val,docvqa_val,vizwiz_vqa_val" --batch_size 1 --log_samples \
      --log_samples_suffix reproduce --output_path "${OUTPUT_ROOT:-./logs}/${method}/prune_${ratio}/"
  done
done
