# Shared settings and helper functions. Not run directly: other scripts do `source scripts/env.sh`.
USER=${USER:-$(whoami)}

VENV=/ibex/user/$USER/venvs/debug-eval
export HF_HOME=/ibex/user/$USER/hf_cache        # model downloads go here (not the small home quota)
export PYTHONPATH_REPO=src                       # our code; set after `unset PYTHONPATH`

# vLLM's FlashInfer sampler compiles a GPU kernel at start-up and needs nvcc (CUDA compiler).
# Ibex has no CUDA 12.9 module (only up to 12.4) and the venv's nvcc is CUDA 13, so use
# vLLM's built-in PyTorch sampler instead: no compiling, same output at temperature 0.
export VLLM_USE_FLASHINFER_SAMPLER=0

activate_python() {
    module load python/3.12.1
    unset PYTHONPATH                             # Ibex's module overrides the venv otherwise
    if [ ! -f "$VENV/bin/activate" ]; then
        echo "ERROR: $VENV not found. Run: bash scripts/setup_env.sh"; exit 1
    fi
    source "$VENV/bin/activate"
    export PYTHONPATH=$PYTHONPATH_REPO
}

# Read one setting from configs/models.yaml, e.g. $(setting qwen3.8-27b hf_id)
setting() { python -m debug_eval.config "$1" "$2"; }

# Start a vLLM server for one model key and wait until it answers.
#   start_vllm qwen3.8-27b 8000
start_vllm() {
    local key=$1 port=$2
    local hf_id; hf_id=$(setting "$key" hf_id)
    local args; args=$(setting "$key" vllm_args)
    VLLM_LOG=logs/vllm_${key}_${SLURM_JOB_ID:-local}.log
    echo "Starting vLLM: $hf_id on port $port (log: $VLLM_LOG)"
    HF_HUB_OFFLINE=1 vllm serve "$hf_id" --port "$port" --host 127.0.0.1 \
        --gpu-memory-utilization 0.90 $args > "$VLLM_LOG" 2>&1 &
    VLLM_PID=$!
    # Big models take a while to load; wait up to 30 minutes.
    for i in $(seq 1 180); do
        if curl -sf "http://127.0.0.1:$port/health" > /dev/null; then
            echo "vLLM ready after $((i * 10)) s"; return 0
        fi
        if ! kill -0 "$VLLM_PID" 2>/dev/null; then
            echo "ERROR: vLLM stopped while loading. Last lines of $VLLM_LOG:"; tail -30 "$VLLM_LOG"; return 1
        fi
        sleep 10
    done
    echo "ERROR: vLLM not ready after 30 min. Last lines of $VLLM_LOG:"; tail -30 "$VLLM_LOG"; return 1
}

# Stop the vLLM server and wait until the GPU memory is free again.
stop_vllm() {
    if [ -n "${VLLM_PID:-}" ] && kill -0 "$VLLM_PID" 2>/dev/null; then
        echo "Stopping vLLM (pid $VLLM_PID)"
        kill "$VLLM_PID"; wait "$VLLM_PID" 2>/dev/null || true
    fi
    VLLM_PID=""
    sleep 15
}
