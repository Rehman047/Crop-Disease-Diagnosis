"""Ablation plan: which experiments exist, which groups use them, and the selection budgets.

configs/ablations.yaml lists every experiment once, as dotted-key overrides on configs/ablation_base.yaml.
A group (A1..A4) names its experiments and its control. An experiment shared by two groups (for example the
default fused model, a1_image_text_full) is trained ONCE and reused, which keeps the compute budget honest.
"""
import copy

import yaml

from .utils import apply_smoke_overrides, load_config

PLAN_PATH = "configs/ablations.yaml"
BASE_PATH = "configs/ablation_base.yaml"
NEW_BLOCKS = ("distill", "augment")
AUGMENT_PATH = "configs/augment_strong.yaml"


def load_plan(path: str = PLAN_PATH) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def groups_to_run(plan: dict, which: str) -> list:
    """'all' -> every group in the priority order from the plan; otherwise the single named group."""
    if which == "all":
        return list(plan["priority"])
    if which in plan.get("aliases", {}):
        return list(plan["aliases"][which])                  # e.g. A5 -> [A5a, A5b]
    if which not in plan["groups"]:
        raise KeyError(f"Unknown ablation group {which!r}; choose one of {sorted(plan['groups'])} or 'all'")
    return [which]


def experiments_to_run(plan: dict, groups: list) -> list:
    """Unique experiments for the given groups, in first-seen order (shared experiments appear once)."""
    seen = []
    for g in groups:
        for exp in plan["groups"][g]["experiments"]:
            if exp not in seen:
                seen.append(exp)
    return seen


def experiment_config(base_path: str, plan: dict, experiment: str, smoke: bool = False,
                      previous_results: str = None, pretrained: bool = True) -> dict:
    """The full config for one experiment: base file + that experiment's overrides (+ smoke, paths, flags)."""
    if experiment not in plan["experiments"]:
        raise KeyError(f"Experiment {experiment!r} is not defined in the plan")
    overrides = dict(plan["experiments"][experiment] or {})
    overrides["experiment_name"] = experiment
    # A whole new config block (Phase 3: `distill`) cannot be set by a dotted key, because dotted keys must already
    # exist. Only the names in NEW_BLOCKS may be added this way, and only to the experiments that list them, so the
    # config (and therefore the hash) of every Phase 2 experiment stays exactly as it was.
    blocks = {k: overrides.pop(k) for k in NEW_BLOCKS if k in overrides}
    if previous_results:
        overrides["paths.previous_results"] = previous_results
    if not pretrained:
        overrides["model.pretrained"] = False
    cfg = load_config(base_path, overrides)
    cfg.update(copy.deepcopy(blocks))
    if "augment" in cfg:
        # Copy the PRE-REGISTERED strengths into the config, so config_used.json shows them and the config hash changes
        # if they ever change. Experiments without an `augment` block are untouched (their hashes stay as they were).
        with open(AUGMENT_PATH, "r") as f:
            cfg["augment"]["settings"] = yaml.safe_load(f)
    if smoke:
        cfg = apply_smoke_overrides(cfg)
    return cfg
