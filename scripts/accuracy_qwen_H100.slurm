#!/usr/bin/env bash
# PSC Bridges-2. Submit from the repository root; the job creates/activates .venv-py312-v100:
#   sbatch -A cis260267p --gres=gpu:H100-80:4 --cpus-per-task=16 --mem=128G scripts/accuracy_qwen_H100.slurm
# Checkpoint and cache paths are fixed below; update them here when changing models.
# Optional: export PROJECT_DIR if submitting from outside the repository.
# Optional: export VENV_DIR=/path/to/venv to use a different virtual environment.
# Requires uv on PATH (or installed at ~/.local/bin/uv).
# Uses Python 3.12; uv downloads it if necessary when creating the venv.
# First-time setup downloads and installs dependencies on the compute node.
#SBATCH --job-name=qwen-baselines
#SBATCH --partition=GPU-shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100-80:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=4:00:00
#SBATCH --output=/ocean/projects/cis260267p/houp/qwen-baselines-%j.out
#SBATCH --error=/ocean/projects/cis260267p/houp/qwen-baselines-%j.err
#SBATCH --export=ALL

set -euo pipefail

# Set paths before Python starts so libraries initialize their caches on project storage.
# Keep authentication in the existing home token file while moving HF_HOME.
export HF_HOME="/ocean/projects/cis260267p/houp/cache/huggingface"
export HF_HUB_CACHE="/ocean/projects/cis260267p/houp/cache/huggingface/hub"
export HF_DATASETS_CACHE="/ocean/projects/cis260267p/houp/cache/huggingface/datasets"
export HF_XET_CACHE="/ocean/projects/cis260267p/houp/cache/huggingface/xet"
export HF_TOKEN_PATH="/jet/home/houp/.cache/huggingface/token"
export TMPDIR="/ocean/projects/cis260267p/houp/tmp"
export PIP_CACHE_DIR="/ocean/projects/cis260267p/houp/cache/pip"
export UV_CACHE_DIR="/ocean/projects/cis260267p/houp/cache/uv"
export OUTPUT_ROOT="/ocean/projects/cis260267p/houp/runs/qwen-baselines-${SLURM_JOB_ID}"
mkdir -p "$HF_HOME" "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$HF_XET_CACHE" \
  "$TMPDIR" "$PIP_CACHE_DIR" "$UV_CACHE_DIR" "$OUTPUT_ROOT"
printf 'HF_HOME=%s\nHF_HUB_CACHE=%s\nHF_DATASETS_CACHE=%s\nTMPDIR=%s\nOUTPUT_ROOT=%s\n' \
  "$HF_HOME" "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$TMPDIR" "$OUTPUT_ROOT"

# PyTorch 2.8 provides CUDA 12.6 wheels; the HW2 CUDA 12.4 recipe uses
# different dependencies. Keep the toolkit and selected wheel explicit.
module load cuda/12.6.1

project_dir="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:?Submit with sbatch}}"
cd "$project_dir"
if [[ ! -f scripts/accuracy_qwen.sh || ! -d kv_caches ]]; then
  echo "PROJECT_DIR must point to the repository root: $project_dir" >&2
  exit 1
fi

venv_dir="${VENV_DIR:-$project_dir/.venv-py312-v100}"
setup_pending="$venv_dir/.qwen-baseline-setup-pending"
if [[ ! -f "$venv_dir/bin/activate" || ! -x "$venv_dir/bin/python" ]]; then
  if command -v uv >/dev/null 2>&1; then
    uv_bin="$(command -v uv)"
  elif [[ -x "$HOME/.local/bin/uv" ]]; then
    uv_bin="$HOME/.local/bin/uv"
  else
    echo "uv is required to create the Python 3.12 environment; install uv before submitting." >&2
    exit 1
  fi
  echo "Creating Python 3.12 venv at $venv_dir"
  "$uv_bin" venv --python 3.12 --seed "$venv_dir"
  touch "$setup_pending"
fi
# Never silently reuse an environment created with an older Python.
"$venv_dir/bin/python" - <<'PY'
import sys

if sys.version_info[:2] != (3, 12):
    raise SystemExit(
        f"Expected Python 3.12, found {sys.version.split()[0]} at {sys.executable}. "
        "Set VENV_DIR to a new directory so uv can create a Python 3.12 environment."
    )
print(f"Environment Python: {sys.version.split()[0]}", flush=True)
PY
source "$venv_dir/bin/activate"
if [[ -f "$setup_pending" || ! -x "$venv_dir/bin/accelerate" ]]; then
  # Keep the marker on failure so that the next job retries incomplete setup.
  touch "$setup_pending"
  echo "Installing baseline dependencies into $venv_dir"
  "$venv_dir/bin/python" -m pip install --upgrade pip
  "$venv_dir/bin/python" -m pip install \
    torch==2.8.0+cu126 torchvision==0.23.0+cu126 \
    --index-url https://download.pytorch.org/whl/cu126
  "$venv_dir/bin/python" -m pip install \
    -r "$project_dir/requirements.txt" -e "$project_dir/lmms-eval" colorama
  "$venv_dir/bin/python" -m pip check
  rm -f "$setup_pending"
fi

# H100 80GB configuration.
# NUM_PROCESSES controls Accelerate workers, not necessarily model parallelism.
export NUM_PROCESSES="${SLURM_GPUS_ON_NODE:-4}"
export MODEL_TYPE="${MODEL_TYPE:-qwen-8B}"
# Keep FP16 for baseline consistency; H100 also supports BF16.
export MODEL_DTYPE=float16
export ACCELERATE_MIXED_PRECISION=no
export CKPT="/ocean/projects/cis260018p/houp/models/Qwen3-VL-8B-Instruct"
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
from lmms_eval.models.simple.qwen3_vl import Qwen3_VL

if torch.__version__ != "2.8.0+cu126" or torch.version.cuda != "12.6":
    raise SystemExit(
        f"Expected torch 2.8.0+cu126 (CUDA 12.6), found {torch.__version__} "
        f"(CUDA {torch.version.cuda}). Use a fresh VENV_DIR to reinstall dependencies."
    )
if transformers.__version__ != "4.57.3":
    raise SystemExit(f"Expected transformers 4.57.3, found {transformers.__version__}")

expected = int(sys.argv[1])
visible = torch.cuda.device_count()
if visible != expected:
    raise SystemExit(f"Expected {expected} GPUs, but PyTorch sees {visible}")
for index in range(visible):
    with torch.cuda.device(index):
        x = torch.ones((16, 16), device=f"cuda:{index}", dtype=torch.float16)
        _ = x @ x
        torch.cuda.synchronize()
print(f"torch={torch.__version__}, transformers={transformers.__version__}, GPUs={visible}, dtype=float16", flush=True)
PY

printf 'Job=%s Model=%s Checkpoint=%s GPUs=%s Output=%s\n' \
  "$SLURM_JOB_ID" "$MODEL_TYPE" "$CKPT" "$CUDA_VISIBLE_DEVICES" "$OUTPUT_ROOT"

bash scripts/accuracy_qwen.sh
