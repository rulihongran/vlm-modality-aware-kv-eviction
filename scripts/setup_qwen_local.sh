#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
export VENV_DIR="${VENV_DIR:-$project_dir/.venv-qwen}"
command -v uv >/dev/null
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  uv venv --python 3.12 "$VENV_DIR"
fi
"$VENV_DIR/bin/python" -c 'import sys; assert sys.version_info[:2] == (3, 12), "VENV_DIR must use Python 3.12"'
uv pip install --python "$VENV_DIR/bin/python" torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
uv pip install --python "$VENV_DIR/bin/python" -r requirements.txt -e ./lmms-eval pip==25.2 colorama 'datasets<4' peft==0.17.1 sentence-transformers==5.1.2 pyarrow==19.0.1
uv pip install --python "$VENV_DIR/bin/python" --reinstall decord==0.6.0 --index-url https://pypi.org/simple --no-deps
export PYTHONPATH="$project_dir${PYTHONPATH:+:$PYTHONPATH}"
"$VENV_DIR/bin/python" scripts/patch_qwen_env.py
"$VENV_DIR/bin/python" -m pip check
"$VENV_DIR/bin/python" scripts/check_qwen_local.py
uv pip freeze --python "$VENV_DIR/bin/python" > "$VENV_DIR/installed-packages.txt"
