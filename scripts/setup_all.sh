#!/bin/bash
# Everything needed before the pilot, in one go (login node, repo root):
#     tmux new -s setup
#     bash scripts/setup_all.sh
#     (detach: Ctrl-b d   |   come back: tmux attach -t setup)
# Safe to run again: finished steps are skipped (venv exists, datasets cloned, models cached).
# Everything is also written to logs/setup.log.
set -euo pipefail
mkdir -p logs
exec > >(tee -a logs/setup.log) 2>&1
source scripts/env.sh

echo "===== Setup started: $(date)"

echo "===== 1/3 Python environment"
if [ -f "$VENV/bin/activate" ]; then
    echo "$VENV already exists, skipping"
else
    bash scripts/setup_env.sh
fi

echo "===== 2/3 Datasets"
bash scripts/download_data.sh

echo "===== 3/3 Models for the pilot (about 120 GB)"
bash scripts/download_models.sh qwen3.8-27b gpt-oss-120b

echo "===== All done: $(date)"
echo "Next: sbatch scripts/run_pilot.sh"
