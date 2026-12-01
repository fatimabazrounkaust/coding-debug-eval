#!/bin/bash
#SBATCH --job-name=debug-eval-setup
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Everything needed before the pilot, in one go. CPU only (no GPU needed). From the repo root:
#     sbatch scripts/setup_all.sh
# Safe to run again: finished steps are skipped (venv exists, datasets cloned, models cached).
# Everything is also written to logs/setup.log.
set -euo pipefail
mkdir -p logs
exec > >(tee -a logs/setup.log) 2>&1
source scripts/env.sh

echo "===== Setup started: $(date)"

echo "===== 1/3 Python environment"
if [ -f "$VENV/bin/activate" ] && (module load python/3.12.1; unset PYTHONPATH; source "$VENV/bin/activate"; \
        python -c "import vllm, vllm._C, torch, yaml, tqdm") > /dev/null 2>&1; then
    echo "$VENV is complete, skipping"
else
    if [ -d "$VENV" ]; then
        echo "$VENV is incomplete (an earlier install was cut short): deleting and reinstalling"
        rm -rf "$VENV"
    fi
    bash scripts/setup_env.sh
fi

echo "===== 2/3 Datasets"
bash scripts/download_data.sh

echo "===== 3/3 Models for the pilot (about 120 GB)"
bash scripts/download_models.sh qwen3.8-27b gpt-oss-120b

echo "===== All done: $(date)"
echo "Next: sbatch scripts/run_pilot.sh"
