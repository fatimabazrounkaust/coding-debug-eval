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
# uv picks the torch build that matches CUDA 12.8, so vLLM and torch agree.
uv pip install vllm --torch-backend=cu128
uv pip install -r requirements.txt

python - <<'EOF'
import torch, vllm
print("vLLM", vllm.__version__, "| torch", torch.__version__, "| built for CUDA", torch.version.cuda)
assert torch.version.cuda and torch.version.cuda.startswith("12."), "torch is not a CUDA 12 build: the A100s will not see it"
EOF
echo "Done. (The GPU itself is checked at the start of each job; the login node has none.)"
