#!/bin/bash
#SBATCH --job-name=debug-eval-pilot
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Pilot: one model end to end, to check everything works before the full runs.
#   1. Qwen3.8-27B answers 10 MdEval Python tasks + 8 DebugBench Python tasks (2 per bug type)
#   2. stop it; run the MdEval tests (gold check first)
#   3. start gpt-oss-120b on the same GPU; judge correctness, then best practice on passing fixes
#   4. summary table
# Submit from the repo root:
#     sbatch scripts/run_pilot.sh
# Other model or run name:
#     sbatch --export=ALL,MODEL=gemma4-31b,RUN=pilot_gemma scripts/run_pilot.sh
# Resumable: if it hits the time limit, submit again with the same RUN.

set -euo pipefail
mkdir -p logs
MODEL=${MODEL:-qwen3.8-27b}
RUN=${RUN:-pilot}
JUDGE=gpt-oss-120b
PORT=$((8000 + RANDOM % 1000))   # shared nodes: avoid a port someone else is using

source scripts/env.sh
activate_python
trap stop_vllm EXIT

echo "Pilot run '$RUN': model $MODEL, judge $JUDGE"
echo "Date: $(date)  Node: $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch; assert torch.cuda.is_available(), 'torch cannot see the GPU'; print('GPU OK:', torch.cuda.get_device_name(0))"

# ---- 1. answers ----
start_vllm "$MODEL" "$PORT"
python -m debug_eval.generate --model-key "$MODEL" --dataset mdeval     --languages Python --per-category 2 --run-name "$RUN" --port "$PORT"
python -m debug_eval.generate --model-key "$MODEL" --dataset debugbench --languages Python --per-category 2 --run-name "$RUN" --port "$PORT"
stop_vllm

# ---- 2. tests (CPU; MdEval only, DebugBench has no local tests) ----
rm -f "results/$RUN/tests/mdeval/${MODEL}_gold.jsonl" "results/$RUN/tests/mdeval/${MODEL}.jsonl"
python -m debug_eval.run_tests --run-name "$RUN" --dataset mdeval --model-key "$MODEL" --gold
python -m debug_eval.run_tests --run-name "$RUN" --dataset mdeval --model-key "$MODEL"

# ---- 3. judge ----
start_vllm "$JUDGE" "$PORT"
python -m debug_eval.judge --run-name "$RUN" --dataset mdeval     --model-key "$MODEL" --port "$PORT"
python -m debug_eval.judge --run-name "$RUN" --dataset debugbench --model-key "$MODEL" --port "$PORT"
stop_vllm

# ---- 4. summary ----
python -m debug_eval.summarize --run-name "$RUN"
echo "Finished: $(date)"
