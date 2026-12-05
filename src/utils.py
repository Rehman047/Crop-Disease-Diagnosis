"""Small helpers shared by every module: seeding, config loading, paths, JSON saving.

Kept deliberately tiny and dependency-light so it is easy to explain in a viva.
"""
import copy
import hashlib
import json
import os
import random
import subprocess
from pathlib import Path

import numpy as np
import torch
import yaml


def set_seed(seed: int) -> None:
    """Seed python, numpy and torch, and ask cuDNN for deterministic kernels.

    WHY: ablations are only meaningful if two runs differ in the thing we changed,
    not in luck. Note: some CUDA ops (and AMP) can still be non-deterministic
    at the last decimal place; the seeds make runs *repeatable in practice*, and
    the 3-seed mean +/- std quantifies the remaining noise.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True   # same kernels every time
    torch.backends.cudnn.benchmark = False      # benchmark mode picks kernels non-deterministically


def seed_worker(worker_id: int) -> None:
    """DataLoader workers get their own RNGs; derive them from the torch seed so augmentation is repeatable."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _deep_merge(base: dict, child: dict) -> dict:
    """Recursively merge child into base. Dicts merge key by key; any other value (including lists) is replaced.

    WHY lists are replaced, not appended: a variant that changes the high-cost class list must mean exactly
    that list, not the base list plus extras.
    """
    out = copy.deepcopy(base)
    for k, v in child.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def set_dotted(cfg: dict, dotted_key: str, value) -> None:
    """Set cfg['a']['b'] from the string 'a.b'. The key MUST already exist.

    WHY the existence check: a typo such as 'model.fusoin' would otherwise silently create a new key that the
    code never reads, and the ablation would quietly run the control model. Failing loudly prevents that.
    """
    parts = dotted_key.split(".")
    node = cfg
    for p in parts[:-1]:
        if not isinstance(node.get(p), dict):
            raise KeyError(f"Override {dotted_key!r}: no section {p!r} in config")
        node = node[p]
    if parts[-1] not in node:
        raise KeyError(f"Override {dotted_key!r}: key {parts[-1]!r} does not exist (typo?)")
    node[parts[-1]] = value


def load_config(path: str, overrides: dict = None) -> dict:
    """Read a YAML config. Supports two Phase 2 features, both plain Python (no config framework):

    * `extends: other.yaml` at the top: load that file first (path relative to this file), then merge this
      file over it. Lets ablation_base.yaml say "the baseline, but ..." without copying it.
    * `overrides={"model.fusion": "late", ...}`: dotted-key overrides applied last, used by the ablation plan.
    """
    path = Path(path)
    with open(path, "r") as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("extends", None)
    if parent is not None:
        cfg = _deep_merge(load_config(path.parent / parent), cfg)
    for k, v in (overrides or {}).items():
        set_dotted(cfg, k, v)
    return cfg


def git_commit() -> str:
    """Short hash of the current git commit, written into the shifted-access log for traceability.

    Returns 'unknown' when not in a git checkout (e.g. a Kaggle copy of the code).
    """
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             cwd=Path(__file__).resolve().parent, timeout=10)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def merge_into_json(path: Path, updates: dict) -> dict:
    """Update a metrics JSON in place: read it if present, add/replace the given keys, write it back.

    WHY: the ID evaluation and the (later, separate) shifted evaluation both write to metrics.json. Merging
    stops the second write from erasing the first.
    """
    data = load_json(path) if Path(path).exists() else {}
    data.update(updates)
    save_json(data, path)
    return data


def apply_smoke_overrides(cfg: dict) -> dict:
    """Return a COPY of cfg shrunk for a fast CPU pipeline check.

    Results go to <results_dir>/smoke so they can never be confused with real runs.
    """
    cfg = copy.deepcopy(cfg)
    s = cfg["smoke"]
    s["enabled"] = True
    cfg["train"]["epochs"] = s["epochs"]
    cfg["train"]["early_stop_patience"] = max(cfg["train"]["early_stop_patience"], s["epochs"])
    cfg["data"]["image_size"] = s["image_size"]
    cfg["data"]["batch_size"] = s["batch_size"]
    cfg["data"]["num_workers"] = s["num_workers"]
    cfg["eval"]["latency_runs"] = 5
    cfg["eval"]["latency_warmup"] = 2
    cfg["paths"]["results_dir"] = str(Path(cfg["paths"]["results_dir"]) / "smoke")
    return cfg


def results_dir(cfg: dict) -> Path:
    """Top-level results folder (created on demand)."""
    p = Path(cfg["paths"]["results_dir"])
    p.mkdir(parents=True, exist_ok=True)
    return p


def run_dir(cfg: dict, seed: int) -> Path:
    """Folder for one (experiment, seed) run: checkpoint, curves, metrics, config copy."""
    p = results_dir(cfg) / "runs" / cfg["experiment_name"] / f"seed_{seed}"
    p.mkdir(parents=True, exist_ok=True)
    return p


def config_hash(cfg: dict) -> str:
    """Short hash of the EXPERIMENT settings, stored in every metrics file.

    WHY paths and seeds are excluded: the same experiment run on Kaggle and locally has different dataset paths,
    and adding a seed must not change the identity of the existing runs. Everything else (model, loss, text,
    training, eval, split settings) is included, so any real change gives a new hash.
    """
    relevant = {k: v for k, v in cfg.items() if k not in ("paths", "seeds")}
    # eval.min_effect only changes how tables are READ (Phase 3 `verdict_practical`), never how a model is trained or
    # scored. Leaving it out keeps the hashes of the Phase 1-2 runs identical to the ones already stored in results.
    relevant["eval"] = {k: v for k, v in cfg.get("eval", {}).items() if k != "min_effect"}
    blob = json.dumps(relevant, sort_keys=True, default=str).encode()
    return hashlib.sha1(blob).hexdigest()[:10]


def runs_root(cfg: dict, experiment: str = None) -> Path:
    """Where the metrics/checkpoints of an experiment live.

    Local results win. If they are missing (a fresh Kaggle session), fall back to paths.previous_results,
    which points at an uploaded copy of the Phase 1 results. Used for reading control runs only.
    """
    exp = experiment or cfg["experiment_name"]
    local = results_dir(cfg) / "runs" / exp
    prev = cfg.get("paths", {}).get("previous_results")
    if not local.exists() and prev and (Path(prev) / "runs" / exp).exists():
        return Path(prev) / "runs" / exp
    return local


def save_json(obj, path) -> None:
    """Write JSON (pretty, so it is human-readable and diff-able)."""
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
