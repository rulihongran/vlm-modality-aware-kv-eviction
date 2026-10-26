#!/usr/bin/env bash
# PSC Bridges-2. Submit from the repository root; the job creates/activates .venv:
#   CKPT=/path/to/Qwen3-VL-8B-Instruct sbatch -A YOUR_CHARGE_ID scripts/accuracy_qwen.slurm
# For 4B, also export MODEL_TYPE=qwen-4B and set CKPT to the 4B checkpoint.
# Optional: export PROJECT_DIR if submitting from outside the repository.
# Optional: export VENV_DIR=/path/to/venv to use a different virtual environment.
# Optional: export VENV_PYTHON=python3.11 to select Python when creating the venv.
# First-time setup downloads and installs dependencies on the compute node.
#SBATCH --job-name=qwen-baselines
#SBATCH --partition=GPU-shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100-80:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=qwen-baselines-%j.out
#SBATCH --error=qwen-baselines-%j.err
#SBATCH --export=ALL

set -euo pipefail

project_dir="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:?Submit with sbatch}}"
cd "$project_dir"
if [[ ! -f scripts/accuracy_qwen.sh || ! -d kv_caches ]]; then
  echo "PROJECT_DIR must point to the repository root: $project_dir" >&2
  exit 1
fi

venv_dir="${VENV_DIR:-$project_dir/.venv}"
setup_pending="$venv_dir/.qwen-baseline-setup-pending"
if [[ ! -f "$venv_dir/bin/activate" || ! -x "$venv_dir/bin/python" ]]; then
  echo "Creating venv at $venv_dir"
  "${VENV_PYTHON:-python3}" -m venv "$venv_dir"
  touch "$setup_pending"
fi
source "$venv_dir/bin/activate"
if [[ -f "$setup_pending" || ! -x "$venv_dir/bin/accelerate" ]]; then
  # Keep the marker on failure so that the next job retries incomplete setup.
  touch "$setup_pending"
  echo "Installing baseline dependencies into $venv_dir"
  "$venv_dir/bin/python" -m pip install --upgrade pip
  "$venv_dir/bin/python" -m pip install \
    -r "$project_dir/requirements.txt" -e "$project_dir/lmms-eval" colorama
  rm -f "$setup_pending"
fi

# This is one Slurm task; Accelerate starts one worker per allocated GPU.
export NUM_PROCESSES="${SLURM_GPUS_ON_NODE:-4}"
export MODEL_TYPE="${MODEL_TYPE:-qwen-8B}"
: "${CKPT:?Set CKPT to your checkpoint directory or Hugging Face model ID before submitting}"
export CKPT
export OUTPUT_ROOT="${OUTPUT_ROOT:-$project_dir/logs/qwen-baselines-${SLURM_JOB_ID}}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Slurm did not set CUDA_VISIBLE_DEVICES; check the GPU allocation." >&2
  exit 1
fi
command -v accelerate >/dev/null
python - "$NUM_PROCESSES" <<'PY'
import sys
import torch
import transformers
import lmms_eval

expected = int(sys.argv[1])
visible = torch.cuda.device_count()
if visible != expected:
    raise SystemExit(f"Expected {expected} GPUs, but PyTorch sees {visible}")
if not torch.cuda.is_bf16_supported():
    raise SystemExit("The Qwen adapter loads BF16 weights; request H100 or L40S GPUs")
print(f"torch={torch.__version__}, transformers={transformers.__version__}, GPUs={visible}", flush=True)
PY

printf 'Job=%s Model=%s Checkpoint=%s GPUs=%s Output=%s\n' \
  "$SLURM_JOB_ID" "$MODEL_TYPE" "$CKPT" "$CUDA_VISIBLE_DEVICES" "$OUTPUT_ROOT"

bash scripts/accuracy_qwen.sh
