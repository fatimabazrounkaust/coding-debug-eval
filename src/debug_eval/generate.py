"""Step 1: ask one model to fix every buggy-code task and save its answers.

Run from the repo root while a vLLM server for the model is running, e.g.
    python -m debug_eval.generate --model-key qwen3.8-27b --dataset mdeval \
        --languages Python --limit 10 --run-name pilot

Output: results/<run-name>/answers/<dataset>/<model-key>.jsonl (one line per task).
Nothing is overwritten: if the file exists, tasks already answered are skipped,
so a job that times out can simply be resubmitted.
--dry-run answers with the reference code (no GPU needed), to test the pipeline.
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from .config import load_config, model_settings
from .datasets import balanced_sample, load_tasks
from .extract import extract_explanation, extract_fixed_code, strip_thinking
from .llm import DryRunClient, OllamaClient, VLLMClient


def answers_path(run_name, dataset, model_key):
    return Path("results") / run_name / "answers" / dataset / f"{model_key}.jsonl"


def done_ids(path):
    if not path.exists():
        return set()
    with open(path, encoding="utf-8") as f:
        return {json.loads(line)["task_id"] for line in f if line.strip()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--dataset", required=True, choices=["mdeval", "debugbench"])
    ap.add_argument("--languages", nargs="*", help="e.g. Python C++ (default: all)")
    ap.add_argument("--limit", type=int, help="first N tasks only")
    ap.add_argument("--per-category", type=int, help="first N tasks of each bug category (pilot)")
    ap.add_argument("--sample-per-language", type=int,
                    help="balanced sample: N tasks per language, spread over bug types (same for every model)")
    ap.add_argument("--workers", type=int, default=1, help="requests sent to vLLM at the same time")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    settings = model_settings(args.model_key)
    gen = cfg["generation"]

    tasks = load_tasks(args.dataset, languages=args.languages, limit=args.limit)
    if args.per_category:
        picked, count = [], {}
        for t in tasks:
            if count.get(t["category"], 0) < args.per_category:
                picked.append(t)
                count[t["category"]] = count.get(t["category"], 0) + 1
        tasks = picked
    if args.sample_per_language:
        tasks = balanced_sample(tasks, args.sample_per_language)
    out = answers_path(args.run_name, args.dataset, args.model_key)
    out.parent.mkdir(parents=True, exist_ok=True)
    skip = done_ids(out)
    todo = [t for t in tasks if t["task_id"] not in skip]
    print(f"{args.model_key} on {args.dataset}: {len(tasks)} tasks, "
          f"{len(skip)} already answered, {len(todo)} to do -> {out}")

    if args.dry_run:
        by_buggy = {t["buggy_code"]: t for t in tasks}

        def fake(messages):
            task = next(t for b, t in by_buggy.items() if b in messages[-1]["content"])
            code = task["reference_code"]
            return (f"```\n{code}\n```" if task["answer_format"] == "markdown_code"
                    else f"<code>\n{code}\n</code>\n<exp>\ndry run\n</exp>")
        client = DryRunClient(fake)
    elif settings["server"] == "ollama":
        client = OllamaClient(f"http://127.0.0.1:{args.port}", model=settings["ollama_name"],
                              temperature=gen["temperature"], max_tokens=gen["max_tokens"])
    else:
        client = VLLMClient(f"http://127.0.0.1:{args.port}/v1", model=settings["hf_id"],
                            temperature=gen["temperature"], max_tokens=gen["max_tokens"],
                            chat_kwargs=settings.get("chat_kwargs"))

    def answer_one(task):
        try:
            answer, seconds, usage = client.chat(task["messages"])
        except Exception as e:  # keep going; the failed task is retried on resubmission
            print(f"  ERROR on {task['task_id']}: {e}")
            return None
        row = {k: v for k, v in task.items() if k != "messages"}
        row.update({
            "model_key": args.model_key,
            "hf_id": settings.get("hf_id") or settings.get("gguf_dir", ""),
            "server": settings["server"],
            "precision": settings.get("precision", ""),
            "prompt": task["messages"],
            "answer": answer,                  # raw, including any thinking
            "thinking_chars": len(answer or "") - len(strip_thinking(answer)),
            "fixed_code": extract_fixed_code(answer, task["answer_format"]),
            "model_explanation": extract_explanation(answer),
            "seconds": round(seconds, 3),      # includes waiting in vLLM's queue when --workers > 1
            "workers": args.workers,
            "output_tokens": usage.get("completion_tokens"),
            "error": "",
        })
        return row

    # Several requests at once: vLLM batches them on the GPU. Rows are written as they finish
    # (one writer, so lines never mix); the order in the file does not matter.
    with open(out, "a", encoding="utf-8") as f, ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(answer_one, t) for t in todo]
        for fut in tqdm(as_completed(futures), total=len(futures), desc=args.model_key):
            row = fut.result()
            if row is not None:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
    print("Done.")


if __name__ == "__main__":
    main()
