"""Step 4: one table per run from answers + tests + judge.

    python -m debug_eval.summarize --run-name pilot

Per model and dataset:
  tasks, judge fix rate, test pass rate (where tests exist), judge-test agreement,
  best practice "good" %, mean latency (s), mean fix size (changed lines vs the buggy code),
  judge JSON failures.
Also a fix-rate table by bug category.
Writes results/<run-name>/summary.csv and summary_by_category.csv and prints both.
"""
import argparse
import csv
import difflib
import json
from collections import defaultdict
from pathlib import Path


def read_jsonl(path):
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return {r["task_id"]: r for r in (json.loads(l) for l in f if l.strip())}


def changed_lines(before, after):
    diff = difflib.unified_diff((before or "").splitlines(), (after or "").splitlines(), lineterm="", n=0)
    return sum(1 for d in diff if d[:1] in "+-" and not d.startswith(("+++", "---")))


def pct(n, d):
    return f"{100 * n / d:.1f}" if d else "-"


def print_table(rows):
    if not rows:
        return
    keys = list(rows[0])
    widths = {k: max(len(k), *(len(str(r[k])) for r in rows)) for k in keys}
    print("  ".join(k.ljust(widths[k]) for k in keys))
    for r in rows:
        print("  ".join(str(r[k]).ljust(widths[k]) for k in keys))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    args = ap.parse_args()
    run = Path("results") / args.run_name

    summary, by_cat = [], []
    for ans_file in sorted(run.glob("answers/*/*.jsonl")):
        dataset, model = ans_file.parent.name, ans_file.stem
        answers = read_jsonl(ans_file)
        tests = read_jsonl(run / "tests" / dataset / f"{model}.jsonl")
        judged = read_jsonl(run / "judged" / dataset / f"{model}.jsonl")

        n = len(answers)
        j_pass = sum(1 for t in answers if judged.get(t, {}).get("judge_pass"))
        j_fail_json = sum(1 for t in answers if t in judged and judged[t]["correctness"] is None)
        ran = [t for t in answers if tests.get(t, {}).get("test_status") in ("passed", "failed", "timeout")]
        t_pass = sum(1 for t in ran if tests[t]["test_status"] == "passed")
        both = [t for t in ran if t in judged and judged[t]["correctness"] is not None]
        agree = sum(1 for t in both if judged[t]["judge_pass"] == (tests[t]["test_status"] == "passed"))
        bp = [judged[t]["best_practice"] for t in answers if judged.get(t, {}).get("best_practice")]
        good = sum(1 for b in bp if b.get("overall") == "good")
        secs = [a["seconds"] for a in answers.values()]
        sizes = [changed_lines(a["buggy_code"], a["fixed_code"]) for a in answers.values()]

        summary.append({
            "dataset": dataset, "model": model, "tasks": n,
            "judge_fix_%": pct(j_pass, len(judged) - j_fail_json if judged else 0),
            "tests_run": len(ran), "test_pass_%": pct(t_pass, len(ran)),
            "judge_test_agree_%": pct(agree, len(both)),
            "best_practice_good_%": pct(good, len(bp)),
            "mean_seconds": f"{sum(secs) / n:.2f}" if n else "-",
            "mean_changed_lines": f"{sum(sizes) / n:.1f}" if n else "-",
            "judge_json_failed": j_fail_json,
        })

        cats = defaultdict(lambda: [0, 0])
        for t, a in answers.items():
            cats[a.get("category") or "?"][0] += 1
            cats[a.get("category") or "?"][1] += int(bool(judged.get(t, {}).get("judge_pass")))
        for cat, (total, ok) in sorted(cats.items()):
            by_cat.append({"dataset": dataset, "model": model, "category": cat,
                           "tasks": total, "judge_fix_%": pct(ok, total)})

    if not summary:
        raise SystemExit(f"No answers found under {run}/answers")
    for name, rows in (("summary.csv", summary), ("summary_by_category.csv", by_cat)):
        with open(run / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print_table(summary)
    print()
    print_table(by_cat)
    print(f"\nSaved {run / 'summary.csv'} and {run / 'summary_by_category.csv'}")


if __name__ == "__main__":
    main()
