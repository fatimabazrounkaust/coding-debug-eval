"""Step 4: tables for the report, from answers + tests + judge.

    python -m debug_eval.summarize --run-name full

Fix rate everywhere = judge passes ÷ answers with a readable verdict. verdict_at_lower_effort = verdicts the
judge only reached at a lower effort than configured (the fallback when it gives none) (unreadable verdicts are
left out and counted in their own column, so they never pass silently as failures or fixes).

Files written to results/<run-name>/:
  summary.csv              per dataset × model: fix rate, tests, agreement, best practice, speed, fix size
  summary_overall.csv      per model, both datasets together, with size group and rank
  summary_groups.csv       per size group (single_gpu / multi_gpu): mean fix rate per dataset and bug category
  summary_by_category.csv  per dataset × model × bug category
  summary_by_language.csv  per dataset × model × language (MdEval Python also has test pass)
  summary_by_difficulty.csv  DebugBench: per model × easy/medium/hard
  summary_agreement.csv    MdEval Python: judge vs tests, both pass / both fail / judge stricter / softer
"""
import argparse
import csv
import difflib
import json
import statistics
from collections import defaultdict
from pathlib import Path

from .config import load_config


def read_jsonl(path):
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return {r["task_id"]: r for r in (json.loads(l) for l in f if l.strip())}


def changed_lines(before, after):
    diff = difflib.unified_diff((before or "").splitlines(), (after or "").splitlines(), lineterm="", n=0)
    return sum(1 for d in diff if d[:1] in "+-" and not d.startswith(("+++", "---")))


def pct(n, d):
    return round(100 * n / d, 1) if d else None


def fmt(v):
    return "-" if v is None else v


def readable(judged, t):
    return t in judged and judged[t]["correctness"] is not None


def fix_stats(task_ids, judged):
    """(readable verdicts, passes, unreadable) for a set of tasks.
    Unreadable = judged, but the judge gave no readable verdict. Not judged yet is counted apart."""
    ok = [t for t in task_ids if readable(judged, t)]
    passes = sum(1 for t in ok if judged[t]["judge_pass"])
    unreadable = sum(1 for t in task_ids if t in judged and judged[t]["correctness"] is None)
    return len(ok), passes, unreadable


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows([{k: fmt(v) for k, v in r.items()} for r in rows])


def print_table(title, rows):
    if not rows:
        return
    print(f"\n== {title}")
    keys = list(rows[0])
    cells = [[str(fmt(r[k])) for k in keys] for r in rows]
    widths = [max(len(k), *(len(c[i]) for c in cells)) for i, k in enumerate(keys)]
    print("  ".join(k.ljust(w) for k, w in zip(keys, widths)))
    for c in cells:
        print("  ".join(v.ljust(w) for v, w in zip(c, widths)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--all", action="store_true",
                    help="include models no longer in configs/models.yaml (their results are kept)")
    args = ap.parse_args()
    run = Path("results") / args.run_name
    cfg_models = load_config()["models"]
    judge_effort = load_config()["judge"]["reasoning_effort"]
    size_of = lambda m: cfg_models.get(m, {}).get("size", "?")

    summary, by_cat, by_lang, by_diff, agreement = [], [], [], [], []
    overall = defaultdict(lambda: {"tasks": 0, "readable": 0, "passes": 0, "unreadable": 0})

    for ans_file in sorted(run.glob("answers/*/*.jsonl")):
        dataset, model = ans_file.parent.name, ans_file.stem
        if model not in cfg_models and not args.all:
            continue
        answers = read_jsonl(ans_file)
        tests = read_jsonl(run / "tests" / dataset / f"{model}.jsonl")
        judged = read_jsonl(run / "judged" / dataset / f"{model}.jsonl")
        ids = list(answers)
        n = len(ids)

        n_ok, passes, unread = fix_stats(ids, judged)
        not_judged = sum(1 for t in ids if t not in judged)
        lower = sum(1 for t in ids if readable(judged, t) and judged[t].get("judge_effort") not in (None, judge_effort))
        o = overall[model]
        o["tasks"] += n; o["readable"] += n_ok; o["passes"] += passes; o["unreadable"] += unread
        o["not_judged"] = o.get("not_judged", 0) + not_judged

        ran = [t for t in ids if tests.get(t, {}).get("test_status") in ("passed", "failed", "timeout")]
        t_pass = sum(1 for t in ran if tests[t]["test_status"] == "passed")
        both = [t for t in ran if readable(judged, t)]
        cnt = {"both_pass": 0, "both_fail": 0, "judge_stricter": 0, "judge_softer": 0}
        for t in both:
            test_ok, judge_ok = tests[t]["test_status"] == "passed", judged[t]["judge_pass"]
            key = ("both_pass" if judge_ok else "judge_stricter") if test_ok else \
                  ("judge_softer" if judge_ok else "both_fail")
            cnt[key] += 1
        if both:
            agreement.append({"dataset": dataset, "model": model, "size": size_of(model), "tasks": len(both),
                              "agree_%": pct(cnt["both_pass"] + cnt["both_fail"], len(both)), **cnt})

        bp = [judged[t]["best_practice"] for t in ids if readable(judged, t) and judged[t].get("best_practice")]
        good = sum(1 for b in bp if b.get("overall") == "good")
        secs = [answers[t]["seconds"] for t in ids]
        sizes = [changed_lines(answers[t]["buggy_code"], answers[t]["fixed_code"]) for t in ids]
        summary.append({
            "dataset": dataset, "model": model, "size": size_of(model), "tasks": n,
            "judge_fix_%": pct(passes, n_ok), "judge_unreadable": unread, "not_judged_yet": not_judged,
            "verdict_at_lower_effort": lower,
            "tests_run": len(ran), "test_pass_%": pct(t_pass, len(ran)),
            "judge_test_agree_%": pct(cnt["both_pass"] + cnt["both_fail"], len(both)),
            "best_practice_good_%": pct(good, len(bp)),
            "mean_seconds": round(statistics.mean(secs), 2) if secs else None,
            "mean_changed_lines": round(statistics.mean(sizes), 1) if sizes else None,
        })

        for field, out_rows in (("category", by_cat), ("language", by_lang), ("difficulty", by_diff)):
            if field == "difficulty" and dataset != "debugbench":
                continue
            groups = defaultdict(list)
            for t in ids:
                groups[answers[t].get(field) or "?"].append(t)
            for g, g_ids in sorted(groups.items()):
                g_ok, g_pass, g_unread = fix_stats(g_ids, judged)
                row = {"dataset": dataset, "model": model, "size": size_of(model), field: g,
                       "tasks": len(g_ids), "judge_fix_%": pct(g_pass, g_ok), "judge_unreadable": g_unread}
                if field == "language":
                    g_ran = [t for t in g_ids if t in ran]
                    row["test_pass_%"] = pct(sum(1 for t in g_ran if tests[t]["test_status"] == "passed"), len(g_ran))
                out_rows.append(row)

    if not summary:
        raise SystemExit(f"No answers found under {run}/answers")

    overall_rows = sorted(({
        "model": m, "size": size_of(m), "tasks": o["tasks"],
        "judge_fix_%": pct(o["passes"], o["readable"]),
        "fix_%_if_unreadable_failed": pct(o["passes"], o["readable"] + o["unreadable"]),
        "judge_unreadable": o["unreadable"], "unreadable_%": pct(o["unreadable"], o["tasks"]),
        "not_judged_yet": o.get("not_judged", 0),
    } for m, o in overall.items()), key=lambda r: -(r["judge_fix_%"] or 0))
    for i, r in enumerate(overall_rows, 1):
        r["rank"] = i

    # Per size group (single_gpu vs multi_gpu): mean of the models' fix rates (each model counts once)
    groups = []
    def add_group(label, rows, key=None):
        for size in sorted({r["size"] for r in rows}):
            vals = [r["judge_fix_%"] for r in rows if r["size"] == size and r["judge_fix_%"] is not None]
            if vals:
                groups.append({"scope": label, "size": size, "models": len(vals),
                               "mean_fix_%": round(statistics.mean(vals), 1),
                               "best_%": max(vals), "worst_%": min(vals)})
    add_group("overall", overall_rows)
    for ds in sorted({r["dataset"] for r in summary}):
        add_group(ds, [r for r in summary if r["dataset"] == ds])
        for cat in sorted({r["category"] for r in by_cat if r["dataset"] == ds}):
            add_group(f"{ds} · {cat}", [r for r in by_cat if r["dataset"] == ds and r["category"] == cat])

    outputs = [("summary.csv", "Per dataset and model", summary),
               ("summary_overall.csv", "Overall (both datasets)", overall_rows),
               ("summary_groups.csv", "By size group", groups),
               ("summary_agreement.csv", "Judge vs tests (MdEval Python)", agreement),
               ("summary_by_category.csv", "By bug category", by_cat),
               ("summary_by_difficulty.csv", "DebugBench by difficulty", by_diff),
               ("summary_by_language.csv", "By language", by_lang)]
    for name, title, rows in outputs:
        write_csv(run / name, rows)
    for name, title, rows in outputs[:4]:
        print_table(title, rows)
    print(f"\nSaved to {run}/: " + ", ".join(n for n, _, r in outputs if r))
    print("(by category / difficulty / language: open the CSVs)")


if __name__ == "__main__":
    main()
