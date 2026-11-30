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
from pathlib import Path

from tqdm import tqdm

from .config import load_config, model_settings
from .datasets import load_tasks
from .extract import extract_explanation, extract_fixed_code
from .llm import DryRunClient, VLLMClient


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
    else:
        client = VLLMClient(f"http://127.0.0.1:{args.port}/v1", model=settings["hf_id"],
                            temperature=gen["temperature"], max_tokens=gen["max_tokens"],
                            chat_kwargs=settings.get("chat_kwargs"))

    with open(out, "a", encoding="utf-8") as f:
        for task in tqdm(todo, desc=args.model_key):
            try:
                answer, seconds, usage = client.chat(task["messages"])
                error = ""
            except Exception as e:  # keep going; the failed task is retried on resubmission
                print(f"  ERROR on {task['task_id']}: {e}")
                continue
            row = {k: v for k, v in task.items() if k != "messages"}
            row.update({
                "model_key": args.model_key,
                "hf_id": settings["hf_id"],
                "precision": settings.get("precision", ""),
                "prompt": task["messages"],
                "answer": answer,
                "fixed_code": extract_fixed_code(answer, task["answer_format"]),
                "model_explanation": extract_explanation(answer),
                "seconds": round(seconds, 3),
                "output_tokens": usage.get("completion_tokens"),
                "error": error,
            })
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
    print("Done.")


if __name__ == "__main__":
    main()
