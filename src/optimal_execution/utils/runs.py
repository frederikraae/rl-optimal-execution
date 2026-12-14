import json
import subprocess
from datetime import datetime
from pathlib import Path

import yaml

SEED_TRAIN_EVAL = 12_000
SEED_TEST = 23_000

def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def make_run_dir(out, env_name, algo, seed):
    base = Path("runs") / out / env_name / algo
    if out == "final":
        run_dir = base / f"seed_{seed}"
        run_dir.mkdir(parents=True, exist_ok=False)
    else:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        run_dir = base / f"seed_{seed}_{stamp}"
        run_dir.mkdir(parents=True)
    return run_dir

def save_metadata(run_dir, **cfg):
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()

    except FileNotFoundError:
        commit = ""
    (run_dir / "config.json").write_text(
        json.dumps({**cfg, "git_commit": commit}, indent=2))


def config_names(folder):
    return sorted(p.stem for p in Path("configs", folder).glob("*.yaml"))