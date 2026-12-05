"""Step 3: the judge (gpt-oss-120b, reasoning effort from configs/models.yaml) scores the answers.

Two separate prompts:
  1. correctness   -> every answer      (syntax_ok, bug_found, bug_fixed, new_bugs, rewrote_code, issues)
  2. best practice -> passing fixes only (idiomatic, readable, robust, no_hacks, issues, overall)
     pass = syntax_ok and bug_fixed == "yes" and not new_bugs

Run while the gpt-oss-120b vLLM server is running:
    python -m debug_eval.judge --run-name pilot --dataset mdeval --model-key qwen3.8-27b
--dry-run gives a fake "everything fine" verdict (no GPU), to test the pipeline.

Output: results/<run-name>/judged/<dataset>/<model-key>.jsonl
Resumable: tasks already judged are skipped.
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from .config import load_config
from .extract import extract_json, strip_thinking
from .generate import answers_path, done_ids
from .llm import DryRunClient, VLLMClient

JUDGE_MAX_TOKENS = 32768  # room to reason before the JSON (at high, 16k cut off ~1-4% of verdicts)


def fill(template, values):
    """Put the values into the {PLACEHOLDERS}. str.replace, so the JSON braces in the prompt are safe."""
    for key, value in values.items():
        template = template.replace("{" + key + "}", value or "(none)")
    return template


def is_pass(verdict):
    return (verdict.get("syntax_ok") is True and verdict.get("bug_fixed") == "yes"
            and verdict.get("new_bugs") is False)


# Every answer must get a verdict. The judge runs at the effort in configs/models.yaml (medium);
# if it gives no readable verdict (usually: it reasoned until the token limit and never wrote the
# JSON), it tries once more, then at the next lower effort, which reasons for less time and almost
# always finishes. The effort that produced each verdict is saved, so the report can say how many.
EFFORTS = ["high", "medium", "low"]


def effort_ladder(configured):
    lower = EFFORTS[EFFORTS.index(configured) + 1:]
    return [configured, configured] + lower


def ask(client, prompt, required_key, ladder):
    """Ask the judge until a verdict can be read.
    Returns (verdict or None, raw text of the last try, seconds, effort that gave the verdict)."""
    raw, total = "", 0.0
    for effort in ladder:
        raw, seconds, _ = client.chat([{"role": "user", "content": prompt}], reasoning_effort=effort)
        total += seconds
        verdict = extract_json(raw, required_key=required_key)
        if verdict is not None:
            return verdict, raw, total, effort
    return None, raw, total, None


DRY_CORRECT = {"syntax_ok": True, "bug_found": True, "bug_fixed": "yes", "new_bugs": False,
               "rewrote_code": False, "issues": [], "reason": "dry run"}
DRY_BEST = {"idiomatic": True, "readable": True, "robust": True, "no_hacks": True,
            "issues": [], "overall": "good", "reason": "dry run"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model-key", required=True, help="the model whose answers are judged")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--workers", type=int, default=1, help="requests sent to vLLM at the same time")
    ap.add_argument("--max-tokens", type=int, default=JUDGE_MAX_TOKENS,
                    help="judge's answer limit (its reasoning counts too)")
    ap.add_argument("--rejudge-failed", action="store_true",
                    help="judge again only the answers whose verdict could not be read "
                         "(old rows are kept in <model>.jsonl.before_rejudge)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    judge_cfg = load_config()["judge"]
    ladder = effort_ladder(judge_cfg["reasoning_effort"])
    prompt_correct = Path(judge_cfg["prompts"]["correctness"]).read_text(encoding="utf-8")
    prompt_best = Path(judge_cfg["prompts"]["best_practice"]).read_text(encoding="utf-8")

    if args.dry_run:
        client = DryRunClient(lambda m: json.dumps(
            DRY_BEST if "idiomatic" in m[0]["content"] else DRY_CORRECT))
    else:
        client = VLLMClient(f"http://127.0.0.1:{args.port}/v1", model=judge_cfg["hf_id"],
                            temperature=0.0, max_tokens=args.max_tokens,
                            reasoning_effort=judge_cfg["reasoning_effort"])

    src = answers_path(args.run_name, args.dataset, args.model_key)
    rows = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]
    out = Path("results") / args.run_name / "judged" / args.dataset / f"{args.model_key}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.rejudge_failed and out.exists():
        old = [json.loads(l) for l in open(out, encoding="utf-8") if l.strip()]
        unreadable = lambda r: r["correctness"] is None or (r["judge_pass"] and r["best_practice"] is None)
        keep = [r for r in old if not unreadable(r)]
        backup = out.with_name(out.name + ".before_rejudge")
        if not backup.exists():
            backup.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in old), encoding="utf-8")
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep), encoding="utf-8")
        print(f"Re-judging {len(old) - len(keep)} unreadable verdicts (old file kept as {backup.name})")
    skip = done_ids(out)
    todo = [r for r in rows if r["task_id"] not in skip]
    print(f"Judging {args.model_key} on {args.dataset}: {len(todo)} to do -> {out}")

    def judge_one(row):
        try:
            p1 = fill(prompt_correct, {
                "LANGUAGE": row["language"], "TASK_DESCRIPTION": row["task_description"],
                "BUGGY_CODE": row["buggy_code"], "REFERENCE_CODE": row["reference_code"],
                "BUG_EXPLANATION": row["bug_explanation"], "MODEL_ANSWER": strip_thinking(row["answer"])})
            correct, raw1, s1, effort1 = ask(client, p1, "bug_fixed", ladder)

            best, raw2, s2, effort2 = None, "", 0.0, None
            if correct and is_pass(correct):
                p2 = fill(prompt_best, {
                    "LANGUAGE": row["language"], "TASK_DESCRIPTION": row["task_description"],
                    "BUGGY_CODE": row["buggy_code"], "MODEL_FIX": row["fixed_code"]})
                best, raw2, s2, effort2 = ask(client, p2, "overall", ladder)
        except Exception as e:  # server error: skip, retried when the job is resubmitted
            print(f"  ERROR on {row['task_id']}: {e}")
            return None
        return {
            "task_id": row["task_id"], "model_key": args.model_key,
            "judge": judge_cfg["hf_id"],
            "judge_prompts": [judge_cfg["prompts"]["correctness"], judge_cfg["prompts"]["best_practice"]],
            "correctness": correct,            # None = judge JSON unreadable twice
            "judge_pass": bool(correct and is_pass(correct)),
            "best_practice": best,             # None if not a pass (or unreadable)
            "raw_correctness": raw1 if correct is None else "",
            "raw_best_practice": raw2 if (raw2 and best is None) else "",
            "judge_seconds": round(s1 + s2, 2),
            "judge_effort": effort1,           # reasoning effort that gave the correctness verdict
            "judge_effort_best_practice": effort2,
        }

    with open(out, "a", encoding="utf-8") as f, ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(judge_one, r) for r in todo]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="judge"):
            result = fut.result()
            if result is not None:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
                f.flush()
    print("Done.")


if __name__ == "__main__":
    main()
