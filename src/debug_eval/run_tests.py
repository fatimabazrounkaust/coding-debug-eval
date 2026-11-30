"""Step 2: run the dataset's own tests on each fixed code (only where tests exist).

For now: MdEval Python (fixed code + MdEval's test, run with python3, 10 s limit).
Other languages and CUDABeaver will be added later; their answers are marked "not_run".
DebugBench has no local tests, so it is skipped here (judge only).

    python -m debug_eval.run_tests --run-name pilot --dataset mdeval --model-key qwen3.8-27b
    python -m debug_eval.run_tests --run-name pilot --dataset mdeval --model-key qwen3.8-27b --gold
--gold runs the tests on the REFERENCE code instead, to check the tests themselves work
(every reference should pass).

Output: results/<run-name>/tests/<dataset>/<model-key>.jsonl (or <model-key>_gold.jsonl)
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from .generate import answers_path

TIMEOUT_SECONDS = 10


def run_python(code, test):
    """Run code + test in a fresh python3 process. Returns (status, output)."""
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "run.py"
        script.write_text(code + "\n\n" + test + "\n", encoding="utf-8")
        try:
            proc = subprocess.run([sys.executable, str(script)], cwd=tmp, capture_output=True,
                                  text=True, timeout=TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            return "timeout", f"no result after {TIMEOUT_SECONDS} s"
        if proc.returncode == 0:
            return "passed", ""
        return "failed", (proc.stderr or proc.stdout)[-1500:]


RUNNERS = {("mdeval", "Python"): run_python}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--gold", action="store_true", help="test the reference code instead")
    args = ap.parse_args()

    src = answers_path(args.run_name, args.dataset, args.model_key)
    name = f"{args.model_key}_gold.jsonl" if args.gold else f"{args.model_key}.jsonl"
    out = Path("results") / args.run_name / "tests" / args.dataset / name
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise SystemExit(f"{out} already exists; not overwriting. Delete or rename it first.")

    rows = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]
    counts = {}
    with open(out, "w", encoding="utf-8") as f:
        for row in rows:
            runner = RUNNERS.get((row["dataset"], row["language"]))
            if runner is None or not row.get("test"):
                status, output = "not_run", "no local test runner for this dataset/language yet"
            else:
                code = row["reference_code"] if args.gold else row["fixed_code"]
                status, output = runner(code, row["test"])
            counts[status] = counts.get(status, 0) + 1
            f.write(json.dumps({"task_id": row["task_id"], "model_key": args.model_key,
                                "gold": args.gold, "test_status": status,
                                "test_output": output}, ensure_ascii=False) + "\n")
    print(f"{'Gold check' if args.gold else 'Tests'} for {args.model_key}: {counts} -> {out}")


if __name__ == "__main__":
    main()
