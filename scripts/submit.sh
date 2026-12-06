#!/bin/bash
# Submit evaluation jobs, one per model, each with the GPUs and nodes it needs
# (nodes, gpus_per_node, constraint, time from configs/models.yaml). From the repo root:
#
#     bash scripts/submit.sh smoke all                 # smoke test, every model (26 tasks each)
#     bash scripts/submit.sh full all                  # full run, every model
#     bash scripts/submit.sh full glm4.7 kimi-k2.6     # only these models
#     bash scripts/submit.sh list                      # show models and what each asks for
#     JUDGE_ONLY=yes bash scripts/submit.sh full qwen3.8-27b   # answers done: only tests + judge
#
# Emails go to MAIL_USER (set it once: export MAIL_USER=you@kaust.edu.sa).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
activate_python

MODE=${1:-}; shift || true
ALL=$(python -c "from debug_eval.config import load_config as c; print(*c()['models'])")
if [ "$MODE" = "list" ]; then
    printf "%-24s %-7s %-6s %-5s %-11s %s\n" model server nodes gpus constraint time
    for m in $ALL; do
        printf "%-24s %-7s %-6s %-5s %-11s %s\n" "$m" "$(setting $m server)" "$(setting $m nodes)" \
            "$(setting $m gpus_per_node)" "$(setting $m constraint)" "$(setting $m time)"
    done
    exit 0
fi
[ "$MODE" = "smoke" ] || [ "$MODE" = "full" ] || { echo "Usage: bash scripts/submit.sh smoke|full|list all|<model> ..."; exit 1; }
[ $# -gt 0 ] || { echo "Name the models, or 'all'"; exit 1; }
[ "$1" = "all" ] && set -- $ALL
SMOKE=no; [ "$MODE" = "smoke" ] && SMOKE=yes
MAIL=${MAIL_USER:+--mail-user=$MAIL_USER}

for m in "$@"; do
    nodes=$(setting "$m" nodes); gpus=$(setting "$m" gpus_per_node)
    constraint=$(setting "$m" constraint); time=$(setting "$m" time)
    # Smoke tests are short, except models that first download onto the nodes (weights: local)
    [ "$SMOKE" = "yes" ] && [ "$(setting "$m" weights)" != "local" ] && time="02:00:00"
    # Host RAM per node, GB: Ibex allows max 120 GB per A100, and its 4-GPU nodes have ~457 GB,
    # so 110 GB per GPU, capped at 440 GB (fits every A100 node; vLLM keeps the model on the GPUs)
    mem=$(( 110 * gpus )); [ $mem -gt 440 ] && mem=440
    cpus=$(( 8 * gpus )); [ $cpus -gt 64 ] && cpus=64
    echo -n "$m: $nodes node(s) x $gpus GPU(s), $constraint, $time -> "
    sbatch --job-name="eval-$MODE-$m" --nodes="$nodes" --ntasks-per-node=1 --gpus-per-node="$gpus" \
        --constraint="$constraint" --time="$time" --mem="${mem}G" --cpus-per-task="$cpus" \
        $MAIL --export=ALL,MODEL="$m",SMOKE="$SMOKE",JUDGE_ONLY="${JUDGE_ONLY:-no}" scripts/run_model.sh
done
echo "Watch: squeue -u \$USER --start"
