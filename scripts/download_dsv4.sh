#!/bin/bash
#SBATCH --job-name=dl-dsv4
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
module load python/3.12.1
unset PYTHONPATH
source /ibex/user/$USER/venvs/vllm-cu12/bin/activate
DEST=/ibex/user/$USER/models/dsv4
mkdir -p "$DEST"
hf download unsloth/DeepSeek-V4-Flash-GGUF --include "*UD-Q4_K_XL*" --local-dir "$DEST" \
  || huggingface-cli download unsloth/DeepSeek-V4-Flash-GGUF --include "*UD-Q4_K_XL*" --local-dir "$DEST"
find "$DEST" -name "*.gguf" -exec ls -lh {} \;
echo "Done: $(date)"