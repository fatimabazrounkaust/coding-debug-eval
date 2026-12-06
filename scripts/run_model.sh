#!/bin/bash
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --mail-type=END,FAIL
# One model, start to finish: answers -> stop model -> MdEval tests -> judge -> stop.
# Don't sbatch this directly: scripts/submit.sh asks Slurm for the right GPUs and nodes
# for each model (from configs/models.yaml) and passes MODEL (and SMOKE) to this script.
#
# Tasks (same for every model):
#   MdEval: all 1,305 tasks (20 languages; Python ones also run their tests)
#   DebugBench: balanced sample, 300 per language (C++, Java, Python), spread over the bug types
# SMOKE=yes: 1 MdEval task per language + 2 DebugBench per language (26 tasks), run "smoke".
# Resumable: resubmit the same model; finished tasks are skipped.
# JUDGE_ONLY=yes (in the environment when you run submit.sh): skip the answers step.

set -euo pipefail
mkdir -p logs
source scripts/env.sh
activate_python
trap 'stop_server; clean_local' EXIT

MODEL=${MODEL:?MODEL is not set; use scripts/submit.sh}
SMOKE=${SMOKE:-no}
if [ "$SMOKE" = "yes" ]; then
    RUN=${RUN:-smoke}; MD_SAMPLE="--sample-per-language 1"; DB_SAMPLE="--sample-per-language 2"
else
    RUN=${RUN:-full};  MD_SAMPLE="";                         DB_SAMPLE="--sample-per-language 300"
fi
JUDGE=gpt-oss-120b
PORT=$((8000 + RANDOM % 1000))
SERVER=$(setting "$MODEL" server)
# Requests at once: vLLM batches 16; Ollama answers num_parallel at a time.
if [ "$SERVER" = "ollama" ]; then WORKERS=$(setting "$MODEL" num_parallel); else WORKERS=${WORKERS:-16}; fi

echo "Run '$RUN' (smoke: $SMOKE): model $MODEL via $SERVER, judge $JUDGE, $WORKERS requests at once"
echo "Date: $(date)  Nodes: ${SLURM_JOB_NODELIST:-$(hostname)}"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch; assert torch.cuda.is_available(), 'torch cannot see the GPU'; print('GPUs on this node:', torch.cuda.device_count())"

# ---- 1. answers (JUDGE_ONLY=yes: answers are already there, skip to tests + judge) ----
if [ "${JUDGE_ONLY:-no}" != "yes" ]; then
    [ "$(setting "$MODEL" weights)" = "local" ] && fetch_local "$MODEL"
    start_server "$MODEL" "$PORT"
    python -m debug_eval.generate --model-key "$MODEL" --dataset mdeval     $MD_SAMPLE --run-name "$RUN" --port "$PORT" --workers "$WORKERS"
    python -m debug_eval.generate --model-key "$MODEL" --dataset debugbench $DB_SAMPLE --run-name "$RUN" --port "$PORT" --workers "$WORKERS"
    stop_server
    clean_local          # weights not needed any more: free the node drives before judging
fi

# ---- 2. tests (MdEval Python; other languages are marked not_run) ----
rm -f "results/$RUN/tests/mdeval/${MODEL}_gold.jsonl" "results/$RUN/tests/mdeval/${MODEL}.jsonl"
python -m debug_eval.run_tests --run-name "$RUN" --dataset mdeval --model-key "$MODEL" --gold
python -m debug_eval.run_tests --run-name "$RUN" --dataset mdeval --model-key "$MODEL"

# ---- 3. judge (one GPU of the first node) ----
start_vllm "$JUDGE" "$PORT"
python -m debug_eval.judge --run-name "$RUN" --dataset mdeval     --model-key "$MODEL" --port "$PORT" --workers 16
python -m debug_eval.judge --run-name "$RUN" --dataset debugbench --model-key "$MODEL" --port "$PORT" --workers 16
stop_vllm

echo "Finished $MODEL: $(date)"
echo "Tables (login node):  bash scripts/summary.sh $RUN"
