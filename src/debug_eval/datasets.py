"""Load debugging tasks from MdEval and DebugBench into one common format.

Every task becomes a dict with the same keys, so the rest of the pipeline
does not care which dataset it came from:

    task_id, dataset, language, category, subtype, difficulty,
    task_description, buggy_code, reference_code, bug_explanation,
    prompt (system/user messages the model sees), test (or None)

The datasets are cloned into data/ by scripts/download_data.sh.
"""
import json
from pathlib import Path

DATA_DIR = Path("data")

# ---------------- MdEval (repair task) ----------------
# Source: data/MDEVAL/data/merged_data/bug.jsonl  (the "bug" = automated program repair task)
# Categories in the file: Syntax, Reference, Logic, Multiple, Special.
# The prompt is MdEval's own "instruction" field, unchanged.


def load_mdeval(languages=None, limit=None, data_dir=DATA_DIR):
    path = Path(data_dir) / "MDEVAL" / "data" / "merged_data" / "bug.jsonl"
    tasks = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if languages and row["language"] not in languages:
                continue
            tasks.append({
                "task_id": f"mdeval/{row['question_id']}",
                "dataset": "mdeval",
                "language": row["language"],
                "category": row["category"],
                "subtype": row.get("subtype", ""),
                "difficulty": row.get("level", ""),
                "task_description": row.get("docstring", ""),
                "buggy_code": row["buggy_code"],
                "reference_code": row["canonical_solution"],
                "bug_explanation": "",
                "messages": [{"role": "user", "content": row["instruction"]}],
                "answer_format": "markdown_code",   # fixed code is returned in a ```lang``` block
                "test": row.get("test"),
            })
    return tasks[:limit] if limit else tasks


# ---------------- DebugBench ----------------
# Source: data/DebugBench/benchmark/<lang>_<bug type>.json  (lang = cpp, java, python3)
# The prompt is DebugBench's own base prompt (evaluation/debugger/prompt.py, IO_BASE_PROMPT):
# the model sees only the buggy code and must answer in <code></code> and <exp></exp> tags.
# DebugBench has no local tests (the authors submit fixes to LeetCode), so it is judged only.

DEBUGBENCH_PROMPT = (
    "Observe the following {LANG} faulty code which is complete with no extra context. "
    "Your task is to fix up the code and explain on the modification in less than 20 words.\n"
    "You have to write the fixed code again. You should put <code></code> and <exp></exp> on "
    "the boundary of the code and the explanation. Do not write anything else in your response. "
    "Your reply should be like this:\n<code>\nfixed code\n</code>\n<exp>\n"
    "short explanation about the bug\n</exp>\n"
)
DEBUGBENCH_LANG = {"python3": "Python", "cpp": "C++", "java": "Java"}

# DebugBench file names -> major category (Syntax / Reference / Logic / Multiple), from the paper's taxonomy.
DEBUGBENCH_CATEGORY = {
    "illegal comment": "Syntax", "illegal indentation": "Syntax", "illegal separation": "Syntax",
    "missing colons": "Syntax", "misused == or =": "Syntax", "unclosed parentheses": "Syntax",
    "unclosed string": "Syntax",
    "faulty indexing": "Reference", "illegal keywords": "Reference", "undefined methods": "Reference",
    "undefined objects": "Reference",
    "condition error": "Logic", "operation error": "Logic", "other error": "Logic",
    "variable error": "Logic",
    "double": "Multiple", "triple": "Multiple", "quadruple": "Multiple",
}


def load_debugbench(languages=None, limit=None, data_dir=DATA_DIR):
    bench = Path(data_dir) / "DebugBench" / "benchmark"
    tasks = []
    for path in sorted(bench.glob("*.json")):
        lang_key, bug_type = path.stem.split("_", 1)
        language = DEBUGBENCH_LANG[lang_key]
        if languages and language not in languages:
            continue
        for i, row in enumerate(json.load(open(path, encoding="utf-8"))):
            system = DEBUGBENCH_PROMPT.replace("{LANG}", language)
            tasks.append({
                "task_id": f"debugbench/{lang_key}/{bug_type}/{row['slug']}/{i}",
                "dataset": "debugbench",
                "language": language,
                "category": DEBUGBENCH_CATEGORY.get(bug_type, "Other"),
                "subtype": bug_type,
                "difficulty": row.get("level", ""),
                "task_description": row.get("description", ""),
                "buggy_code": row["buggy_code"].strip(),
                "reference_code": row["oracle_code"],
                "bug_explanation": (row.get("explanations") or "").strip(),
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": row["buggy_code"].strip()}],
                "answer_format": "code_tags",       # fixed code is returned in <code></code>
                "test": None,
            })
    return tasks[:limit] if limit else tasks


def load_tasks(dataset, languages=None, limit=None, data_dir=DATA_DIR):
    loaders = {"mdeval": load_mdeval, "debugbench": load_debugbench}
    return loaders[dataset](languages=languages, limit=limit, data_dir=data_dir)


def balanced_sample(tasks, per_language, seed=0):
    """Pick up to `per_language` tasks per language, spread evenly over the bug types (subtype).

    Takes one task from each bug type in turn (round robin) until the language has enough,
    so rare bug types are not drowned out by common ones. Same seed = same tasks every run,
    so every model gets exactly the same sample.
    """
    import random
    rng = random.Random(seed)
    by_lang = {}
    for t in tasks:
        by_lang.setdefault(t["language"], {}).setdefault(t["subtype"] or t["category"], []).append(t)
    picked = []
    for lang in sorted(by_lang):
        groups = [sorted(g, key=lambda t: t["task_id"]) for _, g in sorted(by_lang[lang].items())]
        for g in groups:
            rng.shuffle(g)
        chosen = []
        while len(chosen) < per_language and any(groups):
            for g in groups:
                if g and len(chosen) < per_language:
                    chosen.append(g.pop())
        picked += sorted(chosen, key=lambda t: t["task_id"])
    return picked
