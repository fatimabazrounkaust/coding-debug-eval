#!/bin/bash
#SBATCH --job-name=debug-eval-rejudge
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --array=0-8
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --mail-type=END,FAIL

# Judge again only the verdicts the judge could not read the first time, with a
# longer answer limit (32k tokens). One job per model (array index = position in models.yaml).
#     sbatch --mail-user=you@kaust.edu.sa scripts/rejudge.sh
# The old judged files are kept as results/<run>/judged/<dataset>/<model>.jsonl.before_rejudge

set -euo pipefail
mkdir -p logs
source scripts/env.sh
activate_python
trap stop_vllm EXIT

RUN=${RUN:-full}
WORKERS=${WORKERS:-16}
PORT=$((8000 + RANDOM % 1000))
IDX=${SLURM_ARRAY_TASK_ID:-0}
MODEL=$(python -c "from debug_eval.config import load_config; print(list(load_config()['models'])[$IDX])")
echo "Re-judging unreadable verdicts: run '$RUN', model $MODEL  ($(date), $(hostname))"

start_vllm gpt-oss-120b "$PORT"
for ds in mdeval debugbench; do
    python -m debug_eval.judge --run-name "$RUN" --dataset "$ds" --model-key "$MODEL" \
        --port "$PORT" --workers "$WORKERS" --max-tokens 32768 --rejudge-failed
done
stop_vllm
echo "Finished $MODEL: $(date)"
