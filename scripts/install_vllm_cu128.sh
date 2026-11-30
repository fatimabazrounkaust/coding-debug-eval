#!/bin/bash
# Put the CUDA 12.8 build of vLLM into the debug-eval venv.
# Why: the normal `pip install vllm` (PyPI) is built for CUDA 13 (needs libcudart.so.13),
# but the A100 driver on Ibex supports CUDA 12.8 only. vLLM publishes "+cu128" wheels
# on its GitHub release page; this script finds one and installs it.
#
#     bash scripts/install_vllm_cu128.sh            # same vLLM version as now (or 0.24.0)
#     VLLM_VERSION=0.23.0 bash scripts/install_vllm_cu128.sh   # a specific version
# Run on the LOGIN node (needs internet), from the repo root.
set -euo pipefail
source scripts/env.sh
activate_python

VLLM_VERSION=${VLLM_VERSION:-$(python -c "import importlib.metadata as m; print(m.version('vllm').split('+')[0])" 2>/dev/null || echo 0.24.0)}
echo "Looking for the CUDA 12.8 wheel of vLLM $VLLM_VERSION ..."

WHEEL_URL=$(python - "$VLLM_VERSION" <<'EOF'
import json, sys, urllib.request
version = sys.argv[1]
url = f"https://api.github.com/repos/vllm-project/vllm/releases/tags/v{version}"
try:
    assets = json.load(urllib.request.urlopen(url, timeout=60))["assets"]
except Exception as e:
    sys.exit(f"Could not read {url}: {e}")
names = [a["name"] for a in assets if a["name"].endswith(".whl") and "x86_64" in a["name"]]
for a in assets:
    if a["name"].endswith(".whl") and "x86_64" in a["name"] and "+cu128" in a["name"]:
        print(a["browser_download_url"]); break
else:
    sys.exit("No +cu128 x86_64 wheel for v" + version + ". Wheels on that release:\n  " + "\n  ".join(names or ["(none)"]))
EOF
)
echo "Installing $WHEEL_URL"
# --torch-backend=cu128 keeps torch (and its CUDA libraries) on the CUDA 12.8 build.
uv pip install --reinstall-package vllm "$WHEEL_URL" --torch-backend=cu128

# Check: torch is a CUDA 12 build AND vLLM's compiled CUDA parts load
# (this is the import that failed with libcudart.so.13 in the pilot).
python - <<'EOF'
import importlib, torch, vllm
assert torch.version.cuda.startswith("12."), f"torch is built for CUDA {torch.version.cuda}, not 12.x"
for mod in ("vllm._C", "vllm._C_stable_libtorch"):
    try:
        importlib.import_module(mod)
    except ModuleNotFoundError:
        pass  # this module does not exist in every vLLM version
print("OK: vLLM", vllm.__version__, "| torch", torch.__version__, "| CUDA", torch.version.cuda)
EOF
