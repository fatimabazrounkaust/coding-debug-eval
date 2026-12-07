"""Read configs/models.yaml."""
from pathlib import Path

import yaml

CONFIG_PATH = Path("configs/models.yaml")


def load_config(path=CONFIG_PATH):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


DEFAULTS = {"server": "vllm", "nodes": 1, "gpus_per_node": 1, "constraint": "a100",
            "time": "08:00:00", "num_parallel": 1, "weights": "hf_cache",
            "local_gb": 0}


def model_settings(key, path=CONFIG_PATH):
    """A model's (or the judge's) settings, with defaults filled in."""
    cfg = load_config(path)
    if key == cfg["judge"]["key"]:
        return {**DEFAULTS, **cfg["judge"]}
    if key not in cfg["models"]:
        raise SystemExit(f"Unknown model key '{key}'. Known: {', '.join(cfg['models'])}")
    return {**DEFAULTS, **cfg["models"][key]}


if __name__ == "__main__":
    # Used by the shell scripts:  python -m debug_eval.config <model-key> <field>
    #   e.g. python -m debug_eval.config qwen3.8-27b hf_id
    import sys
    value = model_settings(sys.argv[1]).get(sys.argv[2], "")
    print(value if value is not None else "")
