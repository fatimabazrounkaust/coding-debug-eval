#!/bin/bash
# Download models to $HF_HOME on the LOGIN node (GPU nodes are for running, not downloading).
#     bash scripts/download_models.sh qwen3.8-27b gpt-oss-120b      # the pilot needs these two
#     bash scripts/download_models.sh all                           # every model + the judge
# Stops at the first name that does not exist on Hugging Face (some names in configs/models.yaml
# are marked check_id: true because I could not confirm them).
# Gated models (Gemma): accept the licence on huggingface.co first, then run `hf auth login`.
set -euo pipefail
source scripts/env.sh
activate_python

if [ "${1:-}" = "all" ]; then
    KEYS=$(python -c "from debug_eval.config import load_config as c; cfg=c(); print(*cfg['models'], cfg['judge']['key'])")
else
    KEYS="$*"
fi
[ -z "$KEYS" ] && { echo "Give model keys or 'all'"; exit 1; }

for key in $KEYS; do
    hf_id=$(setting "$key" hf_id)
    echo "=== $key -> $hf_id"
    if ! hf download "$hf_id" > /dev/null; then
        echo "ERROR: could not download $hf_id. Check the exact name on huggingface.co and fix configs/models.yaml."
        exit 1
    fi
    du -sh "$HF_HOME/hub/models--${hf_id//\//--}" 2>/dev/null || true
done
echo "All downloads done."
