"""Ablation plan: which experiments exist, which groups use them, and the selection budgets.

configs/ablations.yaml lists every experiment once, as dotted-key overrides on configs/ablation_base.yaml.
A group (A1..A4) names its experiments and its control. An experiment shared by two groups (for example the
default fused model, a1_image_text_full) is trained ONCE and reused, which keeps the compute budget honest.
"""
import yaml

from .utils import apply_smoke_overrides, load_config

PLAN_PATH = "configs/ablations.yaml"
BASE_PATH = "configs/ablation_base.yaml"


def load_plan(path: str = PLAN_PATH) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def groups_to_run(plan: dict, which: str) -> list:
    """'all' -> every group in the priority order from the plan; otherwise the single named group."""
    if which == "all":
        return list(plan["priority"])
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
    if previous_results:
        overrides["paths.previous_results"] = previous_results
    if not pretrained:
        overrides["model.pretrained"] = False
    cfg = load_config(base_path, overrides)
    if smoke:
        cfg = apply_smoke_overrides(cfg)
    return cfg
