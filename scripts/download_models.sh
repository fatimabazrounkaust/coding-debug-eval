#!/bin/bash
# Download models to $HF_HOME on the LOGIN node (GPU nodes are for running, not downloading).
#     bash scripts/download_models.sh qwen3.8-27b gpt-oss-120b      # the pilot needs these two
#     bash scripts/download_models.sh all                           # every model + the judge
# A model that fails (wrong name, network cut, licence not accepted) is reported and skipped;
# the list of unfinished models is printed at the end. Running again resumes where it stopped.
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

FAILED=""
for key in $KEYS; do
    if [ "$(setting "$key" server)" = "ollama" ]; then
        echo "=== $key: Ollama model (GGUF files in $(setting "$key" gguf_dir)), skipped"; continue
    fi
    if [ "$(setting "$key" weights)" = "local" ]; then
        echo "=== $key: downloaded onto the GPU nodes at the start of each job (weights: local), skipped"; continue
    fi
    hf_id=$(setting "$key" hf_id)
    echo "=== $key -> $hf_id"
    # Run again = resume: files already downloaded are skipped.
    # Skip extra copies some repos ship (gpt-oss: original/ and metal/, ~130 GB vLLM never reads)
    if ! hf download "$hf_id" --exclude "original/*" "metal/*" > /dev/null; then
        echo "ERROR: $hf_id did not finish (see the hf error just above). Moving on to the next model."
        FAILED="$FAILED $key"
    fi
done
if [ -n "$FAILED" ]; then
    echo "Not finished:$FAILED"
    echo "Run again for these:  bash scripts/download_models.sh$FAILED"
    exit 1
fi
echo "All downloads done."
