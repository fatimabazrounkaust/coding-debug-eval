#!/bin/bash
# Put a CUDA 12 build of vLLM into the debug-eval venv (12.8 if published, otherwise 12.9).
# Why: the normal `pip install vllm` (PyPI) is built for CUDA 13 (needs libcudart.so.13),
# but the A100 driver on Ibex supports CUDA 12.8 only. vLLM publishes "+cu128"
# (or "+cu129") wheels on its GitHub release page; this script finds one and installs it.
# A 12.9 build runs on the 12.8 driver (NVIDIA "minor version compatibility": any 12.x
# build works on a 12.x driver); CUDA 13 does not.
#
#     bash scripts/install_vllm_cu128.sh            # same vLLM version as now (or 0.24.0)
#     VLLM_VERSION=0.23.0 bash scripts/install_vllm_cu128.sh   # a specific version
# Run on the LOGIN node (needs internet), from the repo root.
set -euo pipefail
source scripts/env.sh
activate_python

VLLM_VERSION=${VLLM_VERSION:-$(python -c "import importlib.metadata as m; print(m.version('vllm').split('+')[0])" 2>/dev/null || echo 0.24.0)}
echo "Looking for a CUDA 12.8 or 12.9 wheel of vLLM $VLLM_VERSION ..."

FOUND=$(python - "$VLLM_VERSION" <<'EOF'
import json, sys, urllib.request
version = sys.argv[1]
url = f"https://api.github.com/repos/vllm-project/vllm/releases/tags/v{version}"
try:
    assets = json.load(urllib.request.urlopen(url, timeout=60))["assets"]
except Exception as e:
    sys.exit(f"Could not read {url}: {e}")
names = [a["name"] for a in assets if a["name"].endswith(".whl") and "x86_64" in a["name"]]
for variant in ("cu128", "cu129"):
    for a in assets:
        if a["name"] in names and f"+{variant}" in a["name"]:
            print(variant, a["browser_download_url"]); sys.exit(0)
sys.exit("No +cu128 or +cu129 x86_64 wheel for v" + version + ". Wheels on that release:\n  " + "\n  ".join(names or ["(none)"]))
EOF
)
VARIANT=${FOUND%% *}
WHEEL_URL=${FOUND#* }
echo "Installing $WHEEL_URL"
# --torch-backend keeps torch (and its CUDA libraries) on the same CUDA 12 version as vLLM.
uv pip install --reinstall-package vllm --reinstall-package torch "$WHEEL_URL" --torch-backend="$VARIANT"
# torchvision and torchaudio must use the same CUDA build as torch, or vLLM fails at start
# ("PyTorch and TorchAudio were compiled with different CUDA versions"). Same versions, same CUDA.
TV=$(python -c "import importlib.metadata as m; print(m.version('torchvision').split('+')[0])")
TA=$(python -c "import importlib.metadata as m; print(m.version('torchaudio').split('+')[0])")
uv pip install --reinstall-package torchvision --reinstall-package torchaudio \
    "torchvision==$TV" "torchaudio==$TA" --torch-backend="$VARIANT"

# Check: torch is a CUDA 12 build AND vLLM's compiled CUDA parts load
# (this is the import that failed with libcudart.so.13 in the pilot).
python - <<'EOF'
import importlib, torch, torchvision, torchaudio, vllm
assert torch.version.cuda.startswith("12."), f"torch is built for CUDA {torch.version.cuda}, not 12.x"
for lib in (torchvision, torchaudio):  # their "+cuXXX" tag must match torch's
    tag = lib.__version__.split("+")[-1]
    assert tag == torch.__version__.split("+")[-1], f"{lib.__name__} {lib.__version__} does not match torch {torch.__version__}"
for mod in ("vllm._C", "vllm._C_stable_libtorch"):
    try:
        importlib.import_module(mod)
    except ModuleNotFoundError:
        pass  # this module does not exist in every vLLM version
    except ImportError as e:
        if "libcuda.so" not in str(e):
            raise  # e.g. libcudart.so.13 = wrong CUDA build: a real problem
        # libcuda.so is the GPU driver: only GPU nodes have it, so this check
        # can't finish on the login node. The pilot job checks it on the A100.
        print(f"Note: {mod} needs the GPU driver; not on this node, checked in the GPU job instead")
        break
print("OK: vLLM", vllm.__version__, "| torch", torch.__version__, "| CUDA", torch.version.cuda)
EOF
