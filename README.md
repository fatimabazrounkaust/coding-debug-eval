# coding-debug-eval

How well do big vs small open models **debug code**? Each model gets buggy code and must return the fixed code.
Answers are checked two ways:
- **Tests**: the dataset's own tests, where they can run locally (MdEval Python for now).
- **A judge model**: gpt-oss-120b with high reasoning, using two separate prompts.

All models are served with **vLLM on 1 A100 80 GB** on Ibex.

## Pipeline

| Step | Script | Output (`results/<run>/…`) |
|---|---|---|
| 1. Answers | `python -m debug_eval.generate` | `answers/<dataset>/<model>.jsonl` |
| 2. Tests | `python -m debug_eval.run_tests` | `tests/<dataset>/<model>.jsonl` |
| 3. Judge | `python -m debug_eval.judge` | `judged/<dataset>/<model>.jsonl` |
| 4. Summary | `python -m debug_eval.summarize` | `summary.csv`, `summary_by_category.csv` |

Judge prompts are in `prompts/`:
- **Correctness**, run on every answer. Fields: `syntax_ok`, `bug_found`, `bug_fixed` (yes/partly/no), `new_bugs`, `rewrote_code`, `issues`.
- **Best practice**, run only on passing fixes. Fields: `idiomatic`, `readable`, `robust`, `no_hacks`, `issues`, `overall` (good/ok/poor).

A fix **passes** when `syntax_ok` and `bug_fixed == "yes"` and not `new_bugs`.
The `issues` lists are what we review by hand.

Each step is resumable: re-running skips the tasks it has already done, and nothing is overwritten.

## Datasets
| Dataset | What | Checked by |
|---|---|---|
| MdEval (`data/MDEVAL`) | buggy code in many languages, with bug type | tests (Python now) + judge |
| DebugBench (`data/DebugBench`) | LeetCode bugs in Python/C++/Java, 4 bug categories | judge only (its tests need LeetCode) |
| CUDABeaver (`data/CUDABeaver`) | CUDA kernel bugs | later (needs the A100 arch setting) |

## Models
See `configs/models.yaml`: 6 big, 3 small, plus the judge.
- Names marked `check_id: true` must be confirmed on Hugging Face before downloading.
- Qwen3-Coder-Next and Kimi-Dev-72B need a 4-bit checkpoint to fit on 1 GPU. That repo is not chosen yet.

## On Ibex (first time)
Run these on the **login node**, from the repo root:
```bash
bash scripts/setup_env.sh                                 # venv /ibex/user/$USER/venvs/debug-eval with vLLM (CUDA 12.8)
bash scripts/download_data.sh                             # datasets into data/
bash scripts/download_models.sh qwen3.8-27b gpt-oss-120b  # models for the pilot, into $HF_HOME
```
Then submit the pilot:
```bash
sbatch scripts/run_pilot.sh
```

The pilot asks Qwen3.8-27B to fix 18 Python tasks: 10 from MdEval and 8 from DebugBench, 2 per bug type. It then:
1. runs the tests,
2. scores the answers with the judge,
3. prints the summary.

Logs are in `logs/` (`debug-eval-pilot_<jobid>.out` and `vllm_<model>_<jobid>.log`).

## Test without a GPU
`--dry-run` answers with the reference code and gives a fake judge verdict, so the whole flow can be checked anywhere:
```bash
export PYTHONPATH=src
python -m debug_eval.generate --model-key qwen3.8-27b --dataset mdeval --languages Python --per-category 2 --run-name dry --dry-run
python -m debug_eval.run_tests --run-name dry --dataset mdeval --model-key qwen3.8-27b --gold
python -m debug_eval.judge --run-name dry --dataset mdeval --model-key qwen3.8-27b --dry-run
python -m debug_eval.summarize --run-name dry
```
