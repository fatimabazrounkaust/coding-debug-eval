# Shared settings and helper functions. Not run directly: other scripts do `source scripts/env.sh`.
USER=${USER:-$(whoami)}

VENV=/ibex/user/$USER/venvs/debug-eval
export HF_HOME=/ibex/user/$USER/hf_cache        # model downloads go here (not the small home quota)
export PYTHONPATH_REPO=src                       # our code; set after `unset PYTHONPATH`
OLLAMA_SIF=/ibex/user/$USER/containers/ollama.sif
OLLAMA_MODELS_DIR=/ibex/user/$USER/ollama_models_scratch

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

# Read one setting from configs/models.yaml (defaults filled in), e.g. $(setting glm4.7 nodes)
setting() { python -m debug_eval.config "$1" "$2"; }

# Wait until a URL answers. wait_up <url> <pid-to-watch> <log> <minutes>
wait_up() {
    local url=$1 pid=$2 log=$3 minutes=$4
    for i in $(seq 1 $((minutes * 6))); do
        if curl -sf "$url" > /dev/null; then echo "Ready after $((i * 10)) s"; return 0; fi
        if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then
            echo "ERROR: server stopped while loading. Last lines of $log:"; tail -40 "$log"; return 1
        fi
        sleep 10
    done
    echo "ERROR: not ready after $minutes min. Last lines of $log:"; tail -40 "$log"; return 1
}

# ---------------------------------------------------------------- Ray (vLLM across 2+ nodes)
# The batch script runs on the first node: it becomes the Ray head; every other node joins.
start_ray() {
    local gpus=$1
    RAY_NODES=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
    RAY_HEAD_IP=$(hostname -I | awk '{print $1}')
    export VLLM_HOST_IP=$RAY_HEAD_IP RAY_ADDRESS="$RAY_HEAD_IP:6379"
    echo "Ray: head $(hostname) ($RAY_HEAD_IP), ${#RAY_NODES[@]} nodes x $gpus GPUs"
    ray start --head --node-ip-address="$RAY_HEAD_IP" --port=6379 --num-gpus="$gpus" \
        --disable-usage-stats > "logs/ray_head_${SLURM_JOB_ID}.log" 2>&1 || return 1
    RAY_WORKER_PIDS=()
    for node in "${RAY_NODES[@]:1}"; do
        srun --nodes=1 --ntasks=1 --overlap -w "$node" bash -c "
            cd '$PWD'; source scripts/env.sh; activate_python
            export VLLM_HOST_IP=\$(hostname -I | awk '{print \$1}')
            ray start --address='$RAY_ADDRESS' --node-ip-address=\$VLLM_HOST_IP \
                --num-gpus=$gpus --disable-usage-stats --block" \
            > "logs/ray_worker_${node}_${SLURM_JOB_ID}.log" 2>&1 &
        RAY_WORKER_PIDS+=($!)
    done
    local want=$(( ${#RAY_NODES[@]} * gpus ))
    for i in $(seq 1 60); do
        local have; have=$(python -c "import ray; ray.init(address='auto', logging_level='ERROR'); print(int(ray.cluster_resources().get('GPU', 0)))" 2>/dev/null)
        if [ "${have:-0}" -ge "$want" ]; then echo "Ray ready: $have GPUs"; return 0; fi
        sleep 10
    done
    echo "ERROR: Ray has ${have:-0} of $want GPUs after 10 min (see logs/ray_*_${SLURM_JOB_ID}.log)"; return 1
}

stop_ray() {
    [ -n "${RAY_ADDRESS:-}" ] || return 0
    echo "Stopping Ray"
    for node in "${RAY_NODES[@]:1}"; do
        srun --nodes=1 --ntasks=1 --overlap -w "$node" bash -c "cd '$PWD'; source scripts/env.sh; activate_python; ray stop --force" >/dev/null 2>&1 || true
    done
    ray stop --force > /dev/null 2>&1 || true
    for pid in "${RAY_WORKER_PIDS[@]:-}"; do [ -n "$pid" ] && { kill "$pid" 2>/dev/null || true; }; done
    unset RAY_ADDRESS VLLM_HOST_IP
    RAY_WORKER_PIDS=()
}

# ---------------------------------------------------------------- local weights
# Models with `weights: local` are downloaded at the start of the job onto each node's own drive
# (/local: 5.7 TB on 4-GPU nodes, 12 TB on 8-GPU nodes; not in the /ibex/user quota) and deleted
# when the job ends. Every node of the job gets the same path, which multi-node vLLM needs.
LOCAL_ROOT=/local/scratch/models   # per-job folder Slurm makes on each node (writable, wiped at job end)

local_dir() { echo "$LOCAL_ROOT/$(setting "$1" hf_id | tr '/' '_')"; }

fetch_local() {     # fetch_local <key>: download on every node of the job at once
    local key=$1 hf_id dir need_gb
    hf_id=$(setting "$key" hf_id); dir=$(local_dir "$key"); need_gb=$(setting "$key" local_gb)
    LOCAL_WEIGHTS_DIR=$dir
    echo "Downloading $hf_id to $dir on every node: $(date)"
    srun --nodes="${SLURM_JOB_NUM_NODES:-1}" --ntasks-per-node=1 --overlap bash -c "
        set -e; cd '$PWD'; source scripts/env.sh; activate_python
        avail=\$(df -BG --output=avail /local/scratch | tail -1 | tr -dc 0-9)
        echo \"\$(hostname): \${avail}G free on /local/scratch, need $need_gb G\"
        [ \"\$avail\" -ge $need_gb ] || { echo \"ERROR: not enough space on \$(hostname)\"; exit 1; }
        mkdir -p '$dir'
        hf download '$hf_id' --local-dir '$dir' --exclude 'original/*' 'metal/*' > /dev/null
        echo \"\$(hostname): done, \$(du -sh '$dir' | cut -f1)\"" \
        || { echo "ERROR: download of $hf_id failed on at least one node"; return 1; }
    echo "Download finished: $(date)"
}

clean_local() {     # delete the local copy on every node (also runs if the job fails)
    [ -n "${LOCAL_WEIGHTS_DIR:-}" ] || return 0
    echo "Deleting $LOCAL_WEIGHTS_DIR on every node"
    srun --nodes="${SLURM_JOB_NUM_NODES:-1}" --ntasks-per-node=1 --overlap \
        rm -rf "$LOCAL_WEIGHTS_DIR" > /dev/null 2>&1 || true
    LOCAL_WEIGHTS_DIR=""
}

# ---------------------------------------------------------------- vLLM
# start_vllm <key> <port>: tensor parallel = gpus_per_node, pipeline parallel = nodes.
# The judge always gets one GPU (the first of this node), even in a multi-GPU job.
start_vllm() {
    local key=$1 port=$2
    local hf_id args nodes gpus
    hf_id=$(setting "$key" hf_id); args=$(setting "$key" vllm_args)
    nodes=$(setting "$key" nodes); gpus=$(setting "$key" gpus_per_node)
    local parallel="--tensor-parallel-size $gpus"
    local visible=${CUDA_VISIBLE_DEVICES:-0}
    if [ "$nodes" -gt 1 ]; then
        start_ray "$gpus" || return 1
        parallel="$parallel --pipeline-parallel-size $nodes --distributed-executor-backend ray"
    elif [ "$gpus" -eq 1 ]; then
        visible=$(echo "$visible" | cut -d, -f1)      # one GPU: the first one
    fi
    VLLM_LOG=logs/vllm_${key}_${SLURM_JOB_ID:-local}.log
    # Serve the downloaded folder itself, not the repo name: offline, huggingface_hub refuses a
    # repo whose cache is missing files vLLM never reads (e.g. gpt-oss original/ and metal/).
    # --served-model-name keeps the name our client asks for.
    local snap
    if [ "$(setting "$key" weights)" = "local" ]; then
        snap=$(local_dir "$key")
        [ -f "$snap/config.json" ] || { echo "ERROR: $snap has no config.json (run fetch_local first)"; return 1; }
    else
        snap=$(ls -d "$HF_HOME/hub/models--${hf_id//\//--}/snapshots/"*/ 2>/dev/null | head -1)
        [ -n "$snap" ] || { echo "ERROR: $hf_id is not downloaded (no $HF_HOME/hub/models--${hf_id//\//--})"; return 1; }
    fi
    echo "Starting vLLM: $hf_id from $snap on port $port, $nodes node(s) x $gpus GPU(s) (log: $VLLM_LOG)"
    CUDA_VISIBLE_DEVICES=$visible HF_HUB_OFFLINE=1 vllm serve "$snap" --served-model-name "$hf_id" \
        --port "$port" --host 127.0.0.1 \
        --gpu-memory-utilization 0.90 $parallel $args > "$VLLM_LOG" 2>&1 &
    VLLM_PID=$!
    # Big models take a while to load; multi-GPU ones up to an hour.
    wait_up "http://127.0.0.1:$port/health" "$VLLM_PID" "$VLLM_LOG" 60
}

stop_vllm() {
    if [ -n "${VLLM_PID:-}" ] && kill -0 "$VLLM_PID" 2>/dev/null; then
        echo "Stopping vLLM (pid $VLLM_PID)"
        kill "$VLLM_PID"; wait "$VLLM_PID" 2>/dev/null || true
    fi
    VLLM_PID=""
    stop_ray
    sleep 15
}

# ---------------------------------------------------------------- Ollama
# start_ollama <key> <port>: same container as the KSL experiments; imports the GGUF once.
start_ollama() {
    local key=$1 port=$2
    local name gguf_dir parallel
    name=$(setting "$key" ollama_name); gguf_dir=$(setting "$key" gguf_dir); parallel=$(setting "$key" num_parallel)
    module load singularity
    [ -f "$OLLAMA_SIF" ] || { echo "ERROR: $OLLAMA_SIF not found"; return 1; }
    mkdir -p "$OLLAMA_MODELS_DIR"
    OLLAMA_INSTANCE="ollama_${key//./_}_${SLURM_JOB_ID:-local}"
    OLLAMA_LOG=logs/ollama_${key}_${SLURM_JOB_ID:-local}.log
    export SINGULARITYENV_OLLAMA_HOST=127.0.0.1:$port
    export SINGULARITYENV_OLLAMA_MODELS=$OLLAMA_MODELS_DIR
    export SINGULARITYENV_OLLAMA_KEEP_ALIVE=-1
    export SINGULARITYENV_OLLAMA_SCHED_SPREAD=1          # use every GPU of the job
    export SINGULARITYENV_OLLAMA_NUM_PARALLEL=$parallel  # answers at once
    export SINGULARITYENV_OLLAMA_CONTEXT_LENGTH=16384
    echo "Starting Ollama for $key ($name), $parallel answers at once (log: $OLLAMA_LOG)"
    singularity instance start --nv -B "/ibex/user:/ibex/user" "$OLLAMA_SIF" "$OLLAMA_INSTANCE" || return 1
    singularity exec instance://"$OLLAMA_INSTANCE" ollama serve > "$OLLAMA_LOG" 2>&1 &
    OLLAMA_PID=$!
    wait_up "http://127.0.0.1:$port/api/version" "$OLLAMA_PID" "$OLLAMA_LOG" 5 || return 1
    grep -qi "library=cuda" "$OLLAMA_LOG" || { echo "ERROR: Ollama found no GPU on $(hostname)"; return 1; }
    if ! singularity exec instance://"$OLLAMA_INSTANCE" ollama list | grep -q "^$name"; then
        local first; first=$(ls "$gguf_dir"/*00001-of-*.gguf 2>/dev/null | head -1)
        local from=${first:+$(dirname "$first")/$(basename "$first" | sed 's/-00001-of-/-*-of-/')}
        [ -n "$from" ] || from=$(ls "$gguf_dir"/*.gguf | head -1)
        printf 'FROM %s\n' "$from" > "logs/Modelfile_${key}"
        echo "Importing $from into Ollama as $name"
        singularity exec instance://"$OLLAMA_INSTANCE" ollama create "$name" -f "logs/Modelfile_${key}" || return 1
    fi
    # Load the model now (first answer took ~40 s in the test), so timings start after loading.
    curl -sf "http://127.0.0.1:$port/api/generate" -d "{\"model\":\"$name\",\"prompt\":\"\",\"keep_alive\":-1}" \
        -o /dev/null --max-time 1800 || { echo "ERROR: Ollama could not load $name (see $OLLAMA_LOG)"; return 1; }
    echo "Ollama ready with $name"
}

stop_ollama() {
    if [ -n "${OLLAMA_INSTANCE:-}" ]; then
        echo "Stopping Ollama"
        singularity instance stop "$OLLAMA_INSTANCE" > /dev/null 2>&1 || true
        [ -n "${OLLAMA_PID:-}" ] && { wait "$OLLAMA_PID" 2>/dev/null || true; }
        sleep 10
    fi
    OLLAMA_INSTANCE=""; OLLAMA_PID=""
}

# ---------------------------------------------------------------- any model
start_server() {   # start_server <key> <port>: vLLM or Ollama, as configs/models.yaml says
    if [ "$(setting "$1" server)" = "ollama" ]; then start_ollama "$1" "$2"; else start_vllm "$1" "$2"; fi
}
stop_server() { stop_ollama; stop_vllm; }
