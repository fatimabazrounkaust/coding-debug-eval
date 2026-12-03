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
`configs/models.yaml`: 7 models + the judge (gpt-oss-120b).
| Group | Models | Server | GPUs |
|---|---|---|---|
| single_gpu | Qwen3.8-27B (comparison), Gemma 4 31B, Nemotron 3.5 Lightning, Qwen3-Coder-Next (4-bit) | vLLM | 1 |
| multi_gpu | DeepSeek V4-Flash (4-bit GGUF) | Ollama | 3 |
| multi_gpu | GLM-4.7 (FP8) | vLLM | 8 (one 8-GPU node) |
| multi_gpu | Kimi K2.6 (INT4) | vLLM + Ray | 3 nodes x 4 |

Thinking is off for every model. DeepSeek V4 runs through Ollama because vLLM has no A100 support for its attention.

## Running the evaluation
```bash
export MAIL_USER=you@kaust.edu.sa
bash scripts/submit.sh list                 # what each model asks Slurm for
bash scripts/submit.sh smoke all            # 26 tasks per model, to check every model loads
bash scripts/submit.sh full all             # the real run
bash scripts/submit.sh full glm4.7          # one model (resubmit = continue where it stopped)
bash scripts/summary.sh full                # tables
```

## On Ibex (first time)
Run these on the **login node**, from the repo root:
```bash
bash scripts/setup_env.sh                                 # venv /ibex/user/$USER/venvs/debug-eval with vLLM (CUDA 12.8)
bash scripts/download_data.sh                             # datasets into data/
bash scripts/download_models.sh qwen3.8-27b gpt-oss-120b  # models for the pilot, into $HF_HOME
```
Then submit the pilot:
```bash
bash scripts/submit.sh smoke all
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
