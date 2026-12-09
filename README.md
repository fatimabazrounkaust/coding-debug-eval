# coding-debug-eval

How well do open LLMs **debug code**? Each model gets a buggy program and must return the fixed code.
Every answer is checked two ways:

- **Tests**: the dataset's own unit tests, where they can run on Ibex (MdEval Python).
- **A judge model**: gpt-oss-120b (reasoning effort **medium**) with two separate prompts, one for
  correctness and one for best practice.

The same models are used later for phase 2 (HPC / GPU error diagnosis), so they are set up once and kept.

---

## Contents
1. [Results so far](#results-so-far)
2. [How it works](#how-it-works)
3. [Datasets](#datasets)
4. [Models](#models)
5. [Repository layout](#repository-layout)
6. [First-time setup on Ibex](#first-time-setup-on-ibex)
7. [Running the evaluation](#running-the-evaluation)
8. [Outputs and metrics](#outputs-and-metrics)
9. [Running steps by hand](#running-steps-by-hand)
10. [Test without a GPU](#test-without-a-gpu)
11. [Ibex notes and troubleshooting](#ibex-notes-and-troubleshooting)
12. [Design decisions](#design-decisions)

---

## Results so far

Run `full`, judge gpt-oss-120b at medium, every answer has a verdict (0 unreadable).

| Model | Group | Overall fix rate |
|---|---|---|
| DeepSeek V4-Flash (4-bit GGUF) | multi_gpu | **82.5%** |
| Gemma 4 31B | single_gpu | 76.3% |
| Qwen3-Coder-Next (AWQ 4-bit) | single_gpu | 76.1% |
| Qwen3.8-27B (comparison) | single_gpu | 75.1% |
| Nemotron 3.5 Lightning | single_gpu | 66.1% |
| GLM-4.7 (FP8) | multi_gpu | pending |
| Kimi K2.6 (INT4) | multi_gpu | pending |

Judge vs tests agreement (MdEval Python, where both exist): 92–97% per model.
Full tables: `bash scripts/summary.sh full`.

---

## How it works

```
             ┌─────────────┐   answers    ┌──────────┐   tests    ┌────────┐  verdicts  ┌───────────┐
 dataset ──▶ │ model (vLLM │ ───────────▶ │ extract  │ ─────────▶ │ judge  │ ─────────▶ │ summarize │
 (buggy code)│  or Ollama) │  .jsonl      │ fixed    │ (MdEval    │ gpt-oss│  .jsonl    │  CSVs     │
             └─────────────┘              │ code     │  Python)   │ -120b  │            └───────────┘
                                          └──────────┘            └────────┘
```

One Slurm job per model (`scripts/run_model.sh`) does all of it:

1. **Answers**: start the model's server, send every task (16 at once for vLLM, `num_parallel` for
   Ollama), save the raw answer, then stop the server. Models with `weights: local` are first
   downloaded to every node's own drive and deleted right after.
2. **Tests**: run the reference ("gold") code first, so broken tests are spotted, then the model's
   fixes. Only MdEval Python runs locally; other languages are marked `not_run`.
3. **Judge**: start gpt-oss-120b on one GPU of the same job and judge every answer.
4. **Summary**: done on the login node with `scripts/summary.sh`.

| Step | Module | Output (`results/<run>/…`) |
|---|---|---|
| 1. Answers | `debug_eval.generate` | `answers/<dataset>/<model>.jsonl` |
| 2. Tests | `debug_eval.run_tests` | `tests/<dataset>/<model>.jsonl` (+ `<model>_gold.jsonl`) |
| 3. Judge | `debug_eval.judge` | `judged/<dataset>/<model>.jsonl` |
| 4. Summary | `debug_eval.summarize` | `summary*.csv` |

Every step is **resumable**: re-running skips tasks already done and never overwrites them.
Resubmitting a model after a crash or time-out continues where it stopped.

### Answer extraction
`extract.py` takes the fixed code from the answer's code block (or `<code>` tags, depending on the prompt format). Thinking blocks
(`<think>…</think>`, `◁think▷…◁/think▷`, unclosed or closing-tag-only) are stripped first, so
models that think despite the setting are still scored on their final answer.

### Judge prompts (`prompts/`)
- **Correctness** (`judge_correctness_v1.txt`), on every answer. Fields: `syntax_ok`, `bug_found`,
  `bug_fixed` (yes / partly / no), `new_bugs`, `rewrote_code`, `issues`.
- **Best practice** (`judge_best_practice_v1.txt`), only on passing fixes. Fields: `idiomatic`,
  `readable`, `robust`, `no_hacks`, `issues`, `overall` (good / ok / poor).

A fix **passes** when `syntax_ok` and `bug_fixed == "yes"` and not `new_bugs`.
The `issues` lists are what we review by hand.

Judge settings: reasoning effort **medium only** for every model (fair comparison), up to 32,768
output tokens, a retry at the same effort if the verdict can't be read, no lower-effort fallback.

---

## Datasets

| Dataset | Source | What | Checked by |
|---|---|---|---|
| **MdEval** | [PGCodeLLM/MDEVAL](https://github.com/PGCodeLLM/MDEVAL) | ~3.9K buggy programs in 20 languages, generic and language-specific bug types | tests (Python) + judge |
| **DebugBench** | [thunlp/DebugBench](https://github.com/thunlp/DebugBench), [HF data](https://huggingface.co/datasets/Rtian/DebugBench) | 4,253 LeetCode solutions in Python / C++ / Java with implanted bugs, 4 categories, 18 types | judge only (its tests need LeetCode) |
| CUDABeaver | `data/CUDABeaver` | CUDA kernel bugs | phase 2 (needs the A100 arch setting) |

Sampling:
- **full**: all of MdEval; DebugBench 300 per language, spread evenly over bug types (`--sample-per-language 300`, seed 0).
- **smoke**: 1 MdEval task per language + 2 DebugBench per language (~26 tasks), only to check a model loads and answers.

`bash scripts/download_data.sh` puts them in `data/` (not in git).

---

## Models

All settings are in `configs/models.yaml`. Missing fields take the defaults in
`src/debug_eval/config.py` (`server: vllm`, 1 node, 1 GPU, `a100`, 8 h, `weights: hf_cache`).

| Key | Model | Group | Server | GPUs | Weights |
|---|---|---|---|---|---|
| `qwen3.8-27b` | Qwen3.8-27B (comparison, KSL assistant) | single_gpu | vLLM | 1 | hf_cache |
| `gemma4-31b` | Gemma 4 31B | single_gpu | vLLM | 1 | hf_cache |
| `nemotron3.5-lightning` | Nemotron 3.5 Lightning | single_gpu | vLLM | 1 | hf_cache |
| `qwen3-coder-next` | Qwen3-Coder-Next (AWQ 4-bit) | single_gpu | vLLM | 1 | hf_cache |
| `deepseek-v4-flash` | DeepSeek V4-Flash (UD-Q4_K_XL GGUF) | multi_gpu | Ollama | 3 | Ollama store |
| `glm4.7` | GLM-4.7 (official FP8, ~360 GB) | multi_gpu | vLLM | 1 node × 8 | local (400 GB) |
| `kimi-k2.6` | Kimi K2.6 (native INT4, ~595 GB) | multi_gpu | vLLM + Ray | 3 nodes × 4 | local (650 GB) |
| `gpt-oss-120b` | judge | — | vLLM | 1 | hf_cache |

Fields per model:

| Field | Meaning |
|---|---|
| `hf_id` | Hugging Face repo |
| `server` | `vllm` or `ollama` |
| `nodes`, `gpus_per_node` | tensor parallel = `gpus_per_node`, pipeline parallel = `nodes` |
| `constraint`, `time` | passed to `sbatch` |
| `size` | `single_gpu` / `multi_gpu`, used for the group tables |
| `chat_kwargs` | chat template switches; thinking is **off** for every model |
| `vllm_args` | extra `vllm serve` flags (vision models: `--limit-mm-per-prompt '{"image":0,"video":0}'`) |
| `weights` | `hf_cache` = kept in `/ibex/user/$USER/hf_cache`; `local` = downloaded per job to `/local/scratch` |
| `local_gb` | free space needed on each node for `local` weights, checked before downloading |
| `gguf_dir`, `ollama_name`, `num_parallel` | Ollama models only |

Why some models are served differently:
- **DeepSeek V4** uses DSA sparse attention, which vLLM supports only on H100-class GPUs (SM90+).
  Ibex has A100s (SM80), so it runs through Ollama (llama.cpp) with the 4-bit GGUF.
- **GLM-4.7 / Kimi K2.6** don't fit in the 627 GB left in `/ibex/user`, so each job downloads them to
  the nodes' own drives (`weights: local`) and deletes them when the answers are done.
- **Kimi K2.6** needs 3 nodes; vLLM uses Ray (head on the first node, workers via `srun --overlap`).

---

## Repository layout

```
configs/models.yaml          models, judge and their Slurm settings
prompts/                     judge prompts (correctness, best practice)
src/debug_eval/
  config.py                  reads models.yaml (+ defaults); `python -m debug_eval.config <key> <field>`
  datasets.py                loads MdEval / DebugBench, balanced sampling
  llm.py                     vLLM, Ollama and dry-run clients
  extract.py                 pulls the fixed code out of an answer, strips thinking
  generate.py                step 1: answers
  run_tests.py               step 2: tests
  judge.py                   step 3: judge
  summarize.py               step 4: tables
scripts/
  env.sh                     shared shell functions (python env, vLLM/Ollama/Ray start-stop, local weights)
  submit.sh                  submit one job per model (smoke / full / list)
  run_model.sh               the job itself: answers → tests → judge
  summary.sh                 all tables in one command
  run_pilot.sh               original one-model pilot (quick check of a fresh install)
  setup_all.sh               everything before the first run, as one CPU job
  setup_env.sh               venv + vLLM
  install_vllm_cu128.sh      vLLM built for CUDA 12.x (called by setup_env.sh)
  download_data.sh           datasets into data/
  download_models.sh         hf_cache models into $HF_HOME
data/  results/  logs/       on Ibex only (in .gitignore)
```

---

## First-time setup on Ibex

On the **login node**, from the repo root (`/ibex/user/$USER/coding-debug-eval`):

```bash
hf auth login                                   # free HF token, needed for gated models
bash scripts/setup_env.sh                       # venv /ibex/user/$USER/venvs/debug-eval with vLLM
bash scripts/download_data.sh                   # MdEval + DebugBench into data/
sbatch --mem=32G scripts/download_models.sh     # every hf_cache model (skips Ollama and local ones)
```

Or all of it as one job: `sbatch scripts/setup_all.sh` (log in `logs/setup.log`).

Environment that works on Ibex A100 (driver CUDA 12.8):
- vLLM 0.24.0 **+cu129** wheel with torch / torchvision / torchaudio all **+cu129**
  (CUDA 12 minor-version compatibility lets cu129 run on the 12.8 driver)
- `transformers<5.15` (5.15 breaks Gemma 4 in vLLM 0.24)
- `VLLM_USE_FLASHINFER_SAMPLER=0` (set in `env.sh`; Ibex has no nvcc 12.9)

---

## Running the evaluation

```bash
export MAIL_USER=you@kaust.edu.sa               # Slurm emails when jobs end
bash scripts/submit.sh list                     # models and what each asks Slurm for
bash scripts/submit.sh smoke all                # ~26 tasks per model: does every model load?
bash scripts/submit.sh full all                 # the real run
bash scripts/submit.sh full glm4.7 kimi-k2.6    # only some models
JUDGE_ONLY=yes bash scripts/submit.sh full qwen3.8-27b   # answers exist: tests + judge only
squeue --me --start                             # queue and estimated start times
bash scripts/summary.sh full                    # tables, on the login node
```

Resources asked per job (`submit.sh`): memory = 110 GB × GPUs (max 440 GB),
CPUs = 8 × GPUs (max 64). Smoke runs are capped at 2 h except for `local`-weights models
(their download alone takes hours).

Logs: `logs/eval-<run>-<model>_<jobid>.out/.err`, plus the server logs `vllm_<model>_<jobid>.log`,
`ollama_<model>_<jobid>.log` and, for multi-node runs, `ray_head_<jobid>.log` / `ray_worker_<node>_<jobid>.log`.

---

## Outputs and metrics

`bash scripts/summary.sh <run>` writes to `results/<run>/`:

| File | What |
|---|---|
| `summary.csv` | per model × dataset: fix rate, tests, agreement, best practice, speed, fix size |
| `summary_overall.csv` | per model, both datasets together, with size group and rank |
| `summary_groups.csv` | per size group (single_gpu / multi_gpu) |
| `summary_agreement.csv` | MdEval Python, judge vs tests: both pass / both fail / judge stricter / judge softer |
| `summary_by_category.csv` | per bug type |
| `summary_by_language.csv` | per language |
| `summary_by_difficulty.csv` | per difficulty (DebugBench) |

Judge columns:
- **fix rate**: passes / tasks with a readable verdict
- **judge_unreadable**: judged, but no verdict could be read (should be 0)
- **not_judged_yet**: answers the judge hasn't reached (job still running or stopped)
- **verdict_at_lower_effort**: verdicts from an older lower-effort run (should be 0 now)

Only models in `models.yaml` are shown; `--all` includes old ones still in `results/`.

---

## Running steps by hand

With a server already running on `$PORT` (see `start_server` in `env.sh`):

```bash
export PYTHONPATH=src
python -m debug_eval.generate  --model-key gemma4-31b --dataset debugbench --sample-per-language 300 \
                               --run-name full --port $PORT --workers 16
python -m debug_eval.run_tests --run-name full --dataset mdeval --model-key gemma4-31b [--gold]
python -m debug_eval.judge     --run-name full --dataset mdeval --model-key gemma4-31b --port $PORT \
                               --workers 16 [--rejudge-failed]
python -m debug_eval.summarize --run-name full [--all]
```

Useful flags: `--languages Python C++`, `--limit N`, `--per-category N` (generate);
`--rejudge-failed` re-asks the judge only for rows with no readable verdict.

---

## Test without a GPU

`--dry-run` answers with the reference code and gives a fake judge verdict, so the whole flow
can be checked anywhere:

```bash
export PYTHONPATH=src
python -m debug_eval.generate  --model-key qwen3.8-27b --dataset mdeval --languages Python --per-category 2 --run-name dry --dry-run
python -m debug_eval.run_tests --run-name dry --dataset mdeval --model-key qwen3.8-27b --gold
python -m debug_eval.judge     --run-name dry --dataset mdeval --model-key qwen3.8-27b --dry-run
python -m debug_eval.summarize --run-name dry
```

---

## Ibex notes and troubleshooting

| Symptom | Cause / fix |
|---|---|
| Pending with `BadConstraints` or `PartitionNodeLimit` | Usually cosmetic: the job is listed in several partitions and shows one partition's reason. Check `squeue --me --start`; a start time means it will run. Users can't set `-p`. |
| `sbatch: … memory` error | Max ~120 GB RAM per A100; 4-GPU nodes have ~457 GB, 8-GPU nodes 992 GB. `submit.sh` already caps it. |
| `mkdir: cannot create directory '/local/…'` | Only `/local/scratch` (made by Slurm per job) is writable. `LOCAL_ROOT` in `env.sh` uses it. |
| `ERROR: not enough space on <node>` | The node's `/local/scratch` is smaller than `local_gb`. Resubmit (another node) or lower the model's footprint. |
| `libcudart.so.13` | A CUDA 13 vLLM wheel was installed; reinstall with `install_vllm_cu128.sh` (cu129). |
| torchaudio / torchvision CUDA mismatch | All torch packages must have the same `+cu129` tag. |
| `nvcc` not found (FlashInfer) | `VLLM_USE_FLASHINFER_SAMPLER=0`. |
| Qwen3-VL processor crash on a dummy image | `--limit-mm-per-prompt '{"image":0,"video":0}'`. |
| `IncompleteSnapshotError` offline | vLLM serves the local snapshot folder with `--served-model-name <hf_id>`; don't delete files from a snapshot. |
| Job killed at "Stopping Ollama" (exit 137) | `wait` on the killed server under `set -e`; fixed with `|| true` in `stop_ollama` / `stop_ray`. |
| Judge verdict unreadable | Usually the token limit was hit. `--rejudge-failed` after fixing; check `judge_unreadable`. |

Storage: `/ibex/user/$USER` has a fixed quota (~627 GB free after cleanup). Keep big models
`weights: local`; delete anything in `hf_cache` not in `models.yaml`.

---

## Design decisions

- **Thinking off** for every model: we score the fix, and thinking makes runs much longer and
  answers harder to parse. Any thinking that leaks through is stripped before scoring.
- **One judge, one effort (medium)** for all models: a fair comparison matters more than the last
  few points of judge accuracy. High effort ran out of tokens on long answers.
- **Tests where possible, judge everywhere**: tests are the ground truth but only run for MdEval
  Python; their agreement with the judge (92–97%) is how we trust the judge elsewhere.
- **Same models for phase 2** (HPC errors), so they are downloaded once and kept.
- **DeepSeek at 4-bit** for now (fits, runs on A100 through Ollama); higher precision only if needed.
