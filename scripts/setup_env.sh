#!/bin/bash
# One-time setup of the Python environment, run on the Ibex LOGIN node from the repo root:
#     bash scripts/setup_env.sh
# Installs vLLM built for CUDA 12.8 (the A100 driver supports CUDA 12.8 only).
set -euo pipefail
source scripts/env.sh

module load python/3.12.1
unset PYTHONPATH
if [ -d "$VENV" ]; then
    echo "$VENV already exists; delete it first if you want a fresh install."; exit 1
fi
python3 -m venv "$VENV"
source "$VENV/bin/activate"
pip install --upgrade pip uv
uv pip install -r requirements.txt
# vLLM's CUDA 12.8 build (the PyPI one needs CUDA 13); also checks that it loads.
bash scripts/install_vllm_cu128.sh

echo "Done. (The GPU itself is checked at the start of each job; the login node has none.)"
