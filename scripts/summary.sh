#!/bin/bash
# Print the result tables without setting up Python by hand. From the repo root:
#     bash scripts/summary.sh            # run "full"
#     bash scripts/summary.sh smoke      # another run
#     bash scripts/summary.sh full --all # include models no longer in configs/models.yaml
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
activate_python
python -m debug_eval.summarize --run-name "${1:-full}" "${@:2}"
