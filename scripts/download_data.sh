#!/bin/bash
# Download the debugging datasets into data/ (run once, login node, repo root):
#     bash scripts/download_data.sh
# data/ is in .gitignore, so the datasets never go into git.
set -euo pipefail
mkdir -p data
cd data

clone() {  # clone <url> <folder>
    if [ -d "$2" ]; then echo "$2 already there, skipping"; else git clone --depth 1 "$1" "$2"; fi
}
clone https://github.com/PGCodeLLM/MDEVAL.git MDEVAL
clone https://github.com/thunlp/DebugBench.git DebugBench
clone https://github.com/UMN-APEX-Lab/CUDABeaver.git CUDABeaver   # not used in the pilot yet

# Quick check that the files the code reads are there
ls MDEVAL/data/merged_data/bug.jsonl
ls DebugBench/benchmark/*.json | head -3
echo "Datasets ready."
