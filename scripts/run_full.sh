#!/bin/bash
#SBATCH --job-name=debug-eval-full
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --array=0-8
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --mail-type=END,FAIL

# Full run: one GPU job per model (Slurm array 0-8 = the 9 models in configs/models.yaml).
# Each job: model answers -> stop model -> MdEval tests -> judge (gpt-oss-120b) on the same GPU.
#
# Tasks (same for every model):
#   MdEval: all 1,305 tasks (20 languages; Python ones also run their tests)
#   DebugBench: balanced sample, 300 per language (C++, Java, Python), spread over the bug types
#
# First a smoke test (2-3 minutes of answers per model, checks every model loads and answers):
#     sbatch --mail-user=you@kaust.edu.sa --export=ALL,SMOKE=yes scripts/run_full.sh
# Then the real run:
#     sbatch --mail-user=you@kaust.edu.sa scripts/run_full.sh
# Only some models (array index = position in models.yaml, starting at 0):
#     sbatch --array=3,5 --mail-user=... scripts/run_full.sh
# Resumable: resubmit the same command; finished tasks are skipped.

set -euo pipefail
mkdir -p logs
source scripts/env.sh
activate_python
trap stop_vllm EXIT

SMOKE=${SMOKE:-no}
if [ "$SMOKE" = "yes" ]; then
    RUN=${RUN:-smoke}; MD_SAMPLE="--sample-per-language 1"; DB_SAMPLE="--sample-per-language 2"
else
    RUN=${RUN:-full};  MD_SAMPLE="";                         DB_SAMPLE="--sample-per-language 300"
fi
WORKERS=${WORKERS:-16}                    # requests sent to vLLM at the same time
JUDGE=gpt-oss-120b
PORT=$((8000 + RANDOM % 1000))
IDX=${SLURM_ARRAY_TASK_ID:-0}
MODEL=$(python -c "from debug_eval.config import load_config; print(list(load_config()['models'])[$IDX])")

echo "Run '$RUN' (smoke: $SMOKE): model #$IDX $MODEL, judge $JUDGE, $WORKERS parallel requests"
echo "Date: $(date)  Node: $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch; assert torch.cuda.is_available(), 'torch cannot see the GPU'; print('GPU OK:', torch.cuda.get_device_name(0))"

# ---- 1. answers ----
start_vllm "$MODEL" "$PORT"
python -m debug_eval.generate --model-key "$MODEL" --dataset mdeval     $MD_SAMPLE --run-name "$RUN" --port "$PORT" --workers "$WORKERS"
python -m debug_eval.generate --model-key "$MODEL" --dataset debugbench $DB_SAMPLE --run-name "$RUN" --port "$PORT" --workers "$WORKERS"
stop_vllm

# ---- 2. tests (MdEval Python; other languages are marked not_run) ----
rm -f "results/$RUN/tests/mdeval/${MODEL}_gold.jsonl" "results/$RUN/tests/mdeval/${MODEL}.jsonl"
python -m debug_eval.run_tests --run-name "$RUN" --dataset mdeval --model-key "$MODEL" --gold
python -m debug_eval.run_tests --run-name "$RUN" --dataset mdeval --model-key "$MODEL"

# ---- 3. judge ----
start_vllm "$JUDGE" "$PORT"
python -m debug_eval.judge --run-name "$RUN" --dataset mdeval     --model-key "$MODEL" --port "$PORT" --workers "$WORKERS"
python -m debug_eval.judge --run-name "$RUN" --dataset debugbench --model-key "$MODEL" --port "$PORT" --workers "$WORKERS"
stop_vllm

echo "Finished $MODEL: $(date)"
echo "When all 9 jobs are done, on the login node:  python -m debug_eval.summarize --run-name $RUN"
