#!/bin/bash
#SBATCH --job-name=test-dsv4-ollama
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --mail-type=END,FAIL

# Can DeepSeek V4-Flash run on Ibex A100s through Ollama? No Python venv needed.
# Step 1, download only, on a CPU node (no GPU queue):
#     sbatch --gpus=0 --constraint="" --time=04:00:00 --mem=32G --export=ALL,PULL_ONLY=yes \
#            --job-name=pull-dsv4 --mail-user=you@kaust.edu.sa scripts/test_deepseek_ollama.sh
# Step 2, the GPU test (1 hour, 4 A100s on any A100 node):
#     sbatch --mail-user=you@kaust.edu.sa scripts/test_deepseek_ollama.sh
# GGUF files already downloaded yourself? Point at their folder instead of downloading:
#     sbatch --export=ALL,GGUF_DIR=/ibex/user/$USER/models/dsv4/UD-Q4_K_XL --mail-user=... scripts/test_deepseek_ollama.sh
# It: starts Ollama (same container as the KSL experiments), checks it sees the GPUs,
# downloads the model (~170 GB, first time only), asks it to fix two bugs, prints the answers.
# Result at the end of logs/test-dsv4-ollama_<jobid>.out:  PASS or FAIL with the reason.

set -uo pipefail
mkdir -p logs
PULL_ONLY=${PULL_ONLY:-no}
MODEL=${MODEL:-hf.co/unsloth/DeepSeek-V4-Flash-GGUF:UD-Q4_K_XL}
OLLAMA_SIF=/ibex/user/$USER/containers/ollama.sif
export OLLAMA_MODELS_DIR=/ibex/user/$USER/ollama_models_scratch
PORT=$((11000 + RANDOM % 1000))
INSTANCE="ollama_dsv4_${SLURM_JOB_ID:-local}"
OLOG="logs/ollama_dsv4_${SLURM_JOB_ID:-local}.log"

fail() { echo "RESULT: FAIL - $1"; singularity instance stop "$INSTANCE" >/dev/null 2>&1; exit 1; }
trap 'singularity instance stop "$INSTANCE" >/dev/null 2>&1' EXIT

echo "Node: $(hostname)  Date: $(date)  Download only: $PULL_ONLY"
[ "$PULL_ONLY" = "yes" ] || nvidia-smi --query-gpu=name,memory.total --format=csv
module load singularity
[ -f "$OLLAMA_SIF" ] || fail "$OLLAMA_SIF not found"
mkdir -p "$OLLAMA_MODELS_DIR"

export SINGULARITYENV_OLLAMA_HOST=127.0.0.1:$PORT
export SINGULARITYENV_OLLAMA_MODELS=$OLLAMA_MODELS_DIR
export SINGULARITYENV_OLLAMA_KEEP_ALIVE=-1
export SINGULARITYENV_OLLAMA_SCHED_SPREAD=1      # spread the model over all 4 GPUs
export OLLAMA_HOST=127.0.0.1:$PORT
NV="--nv"; [ "$PULL_ONLY" = "yes" ] && NV=""
singularity instance start $NV -B "/ibex/user:/ibex/user" "$OLLAMA_SIF" "$INSTANCE" || fail "could not start the container"
nohup singularity exec instance://"$INSTANCE" ollama serve > "$OLOG" 2>&1 &
for i in $(seq 1 60); do curl -sf "http://127.0.0.1:$PORT/api/version" >/dev/null && break; sleep 2; done
curl -sf "http://127.0.0.1:$PORT/api/version" >/dev/null || fail "Ollama did not start (see $OLOG)"

echo "Ollama version: $(curl -s http://127.0.0.1:$PORT/api/version)"
if [ "$PULL_ONLY" != "yes" ]; then
grep -qi "library=cuda" "$OLOG" || fail "Ollama found no GPU on $(hostname) (see $OLOG); resubmit"
echo "GPUs seen by Ollama: $(grep -ci 'library=cuda' "$OLOG")"
fi

if [ -n "${GGUF_DIR:-}" ]; then
    # Use GGUF files already downloaded (no second download): register them with Ollama.
    FIRST=$(ls "$GGUF_DIR"/*00001-of-*.gguf 2>/dev/null | head -1)
    [ -n "$FIRST" ] || FIRST=$(ls "$GGUF_DIR"/*.gguf | head -1)
    [ -n "$FIRST" ] || fail "no .gguf files in $GGUF_DIR"
    echo "Importing $(ls "$GGUF_DIR"/*.gguf | wc -l) GGUF file(s) from $GGUF_DIR (first: $(basename "$FIRST"))"
    MODEL=deepseek-v4-flash-q4
    # Split GGUF: Ollama needs every shard. A wildcard matching all parts, as its docs say.
    PATTERN="$(dirname "$FIRST")/$(basename "$FIRST" | sed 's/-00001-of-/-*-of-/')"
    printf 'FROM %s\n' "$PATTERN" > "logs/Modelfile_dsv4_${SLURM_JOB_ID:-local}"
    echo "Modelfile: $(cat "logs/Modelfile_dsv4_${SLURM_JOB_ID:-local}")"
    start=$(date +%s)
    singularity exec instance://"$INSTANCE" ollama create "$MODEL" -f "logs/Modelfile_dsv4_${SLURM_JOB_ID:-local}" 2>&1 | tail -5 \
        || fail "ollama create failed (see above)"
    echo "Import took $(( $(date +%s) - start )) s"
else
    echo "Downloading $MODEL (first time ~170 GB) ..."
    start=$(date +%s)
    singularity exec instance://"$INSTANCE" ollama pull "$MODEL" 2>&1 | tail -3
    echo "Download step took $(( $(date +%s) - start )) s"
fi
singularity exec instance://"$INSTANCE" ollama list | grep -i deepseek || fail "model not in ollama list after pull (see output above)"
if [ "$PULL_ONLY" = "yes" ]; then
    echo "RESULT: DOWNLOADED - now submit the GPU test: sbatch scripts/test_deepseek_ollama.sh"
    exit 0
fi

ask() {   # ask "<prompt>": thinking off, temperature 0, prints the answer and the speed
    python3 - "$PORT" "$MODEL" "$1" <<'EOF'
import json, sys, time, urllib.request
port, model, prompt = sys.argv[1], sys.argv[2], sys.argv[3]
body = {"model": model, "stream": False, "think": False, "options": {"temperature": 0, "num_ctx": 8192},
        "messages": [{"role": "user", "content": prompt}]}
req = urllib.request.Request(f"http://127.0.0.1:{port}/api/chat", json.dumps(body).encode(),
                             {"Content-Type": "application/json"})
t = time.time()
try:
    r = json.load(urllib.request.urlopen(req, timeout=1800))
except Exception as e:
    print("ERROR:", e); sys.exit(1)
text = r.get("message", {}).get("content", "")
print(text)
n = r.get("eval_count", 0); d = r.get("eval_duration", 1) / 1e9
print(f"--- {len(text)} chars, {n} tokens, {time.time()-t:.1f} s total, {n/d:.1f} tokens/s")
sys.exit(0 if text.strip() else 2)
EOF
}

echo; echo "=== Test 1: simple bug"
ask "Fix the bug and return only the fixed Python code in a markdown block:
def add(a, b):
    return a - b" || fail "no answer to test 1 (model did not load or crashed; see $OLOG)"

echo; echo "=== Test 2: real DebugBench-style bug (off by one)"
ask "The function should return the k-th factor of n, or -1 if n has fewer than k factors. Fix the bug and return only the fixed Python code in a markdown block:
def kthFactor(n, k):
    j = 0
    for num in range(1, n + 1):
        if n % num == 0:
            j += 1
            if j == k + 1:
                return num
    return -1" || fail "no answer to test 2"

echo; echo "GPU memory in use:"; nvidia-smi --query-gpu=memory.used --format=csv
echo "RESULT: PASS - DeepSeek V4-Flash answered on $(hostname). Check the two fixes above look right."
