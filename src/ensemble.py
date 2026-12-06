"""Ensembles, flip test-time augmentation (TTA), their cost, and selection rule v3 (Phase 4B). SAVED LOGITS only.

Pre-registered in configs/final_plan_rules.yaml:
  * a member's probabilities = softmax(logits / T_member); with flip TTA the plain and the flipped view are averaged AFTER T;
  * an ensemble averages its members' probabilities;
  * cost: parameters = sum over members; latency = sum over members (sequential), doubled with flip TTA;
  * feasible = params <= 25M, 1-thread latency <= 100 ms, clean ID-val macro F1 >= 0.9;
  * rule v3: among feasible candidates keep those within `tolerance` of the best macro F1 on the CHECK halves of dval and hval
    (pooled, after T, no rejection), then the lowest latency; ties -> lowest ECE after T, then listing order.
"""
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn

from .calibrate import ece, load_logits, softmax


# ----------------------------------------------------------------------------------------------
# Probabilities
# ----------------------------------------------------------------------------------------------
def member_probs(plain: np.ndarray, flip: np.ndarray, T: float, tta: bool) -> np.ndarray:
    p = softmax(plain, T)
    return (p + softmax(flip, T)) / 2.0 if tta else p


def combine(probs: list) -> np.ndarray:
    return np.mean(probs, axis=0)


# ----------------------------------------------------------------------------------------------
# Candidates
# ----------------------------------------------------------------------------------------------
@dataclass
class Candidate:
    name: str
    kind: str                                  # single | ensemble
    replicates: list = field(default_factory=list)     # each replicate = list of (design, seed) members
    tta: bool = False
    int8: bool = False

    @property
    def designs(self) -> list:
        """Designs of the first replicate (cost is design-level, from the benchmark)."""
        return [d for d, _ in self.replicates[0]]


def _parse(member: str, s=None) -> tuple:
    d, seed = member.split("@")
    return d, int(s if seed == "s" else seed)


def build_candidates(rules: dict, available: set, with_tta: bool = True) -> list:
    """Expand the rule file into candidates. `available` = {(design, seed)} that have a complete logits set.
    A candidate is dropped if any member is missing (conditional INT8 designs), and the dropped names are returned too."""
    out, dropped = [], []

    def add(name, kind, reps, int8):
        ok = all((d, s) in available for r in reps for d, s in r)
        for tta in ([False, True] if with_tta else [False]):
            nm = name + ("+flip" if tta else "")
            (out if ok else dropped).append(Candidate(nm, kind, reps, tta, int8) if ok else nm)
    for d in rules["singles"]:
        add(d, "single", [[(d, s)] for s in (42, 123, 456)], "int8" in d)
    for name, spec in rules["ensembles"].items():
        if "for_seeds" in spec:
            reps = [[_parse(m, s) for m in spec["members"]] for s in spec["for_seeds"]]
        else:
            reps = [[_parse(m) for m in spec["members"]]]
        add(name, "ensemble", reps, all("int8" in m for m in spec["members"]))
    return out, dropped


def cost(cand: Candidate, bench: dict, ens_bench: dict = None) -> dict:
    """{params_m, latency_ms}. bench: {design: dict(params_m, cpu_ms)}. If the ensemble was timed directly (sequential members,
    two passes with flip), that measurement wins; otherwise the sum of the members' single-model latencies."""
    base = cand.name.replace("+flip", "")
    if ens_bench and cand.name in ens_bench:
        return dict(params_m=sum(bench[d]["params_m"] for d in cand.designs), latency_ms=ens_bench[cand.name]["cpu_ms"], measured=True)
    lat = sum(bench[d]["cpu_ms"] for d in cand.designs) * (2 if cand.tta else 1)
    return dict(params_m=sum(bench[d]["params_m"] for d in cand.designs), latency_ms=lat, measured=False, base=base)


class SeqEnsemble(nn.Module):
    """Members run one after the other (what a one-CPU deployment would do); with `flip` every member runs twice.
    Used only to TIME the cost of an ensemble; probabilities for evaluation come from saved logits."""

    def __init__(self, members: list, flip: bool = False):
        super().__init__()
        self.members = nn.ModuleList(members)
        self.flip = flip

    def forward(self, x, ids, mask, return_extras=False):
        outs = []
        for m in self.members:
            for xi in ([x, torch.flip(x, dims=[3])] if self.flip else [x]):
                o = m(xi, ids, mask)
                outs.append(torch.softmax((o[0] if isinstance(o, tuple) else o).float(), 1))
        return torch.stack(outs).mean(0), {}


# ----------------------------------------------------------------------------------------------
# Evaluation of a candidate on saved logits
# ----------------------------------------------------------------------------------------------
def replicate_probs(results, replicate: list, tag: str, temps: dict, tta: bool) -> tuple:
    """(probs [N, C], labels, member_prob_list) of one replicate on one logits set."""
    ps, labels = [], None
    for d, s in replicate:
        a = load_logits(results, d, s, tag)
        f = load_logits(results, d, s, tag, flip=True) if tta else a
        ps.append(member_probs(a["logits"], f["logits"], temps[f"{d}@{s}"], tta))
        labels = a["labels"]
    return combine(ps), labels, ps


def evaluate_candidate(results, cand: Candidate, temps: dict, is_cal: np.ndarray, hc_idx=None) -> dict:
    """Mean over replicates of: macro F1 and ECE on the pooled CHECK halves of dval + hval, and clean ID-val macro F1."""
    from .metrics import macro_f1
    f1s, eces, cleans = [], [], []
    for rep in cand.replicates:
        P, Y = [], []
        for tag in ("val_distorted", "val_hard"):
            p, y, _ = replicate_probs(results, rep, tag, temps, cand.tta)
            P.append(p[~is_cal]), Y.append(y[~is_cal])
        P, Y = np.concatenate(P), np.concatenate(Y)
        f1s.append(macro_f1(Y, P.argmax(1))), eces.append(ece(P, Y))
        p, y, _ = replicate_probs(results, rep, "id_val", temps, cand.tta)
        cleans.append(macro_f1(y, p.argmax(1)))
    return dict(check_f1=float(np.mean(f1s)), check_f1_std=float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0,
                check_ece=float(np.mean(eces)), clean_val_f1=float(np.mean(cleans)), n_replicates=len(f1s))


# ----------------------------------------------------------------------------------------------
# Selection rule v3
# ----------------------------------------------------------------------------------------------
def feasible(row: dict, feas: dict) -> bool:
    return bool(row["params_m"] <= feas["params_m_max"] and row["latency_ms"] <= feas["cpu_latency_ms_max"]
                and row["clean_val_f1"] >= feas["clean_id_val_macro_f1_min"])


def select_v3(rows: list, rules: dict, tol: float = None) -> dict:
    """rows: dicts with name, check_f1, check_ece, params_m, latency_ms, clean_val_f1 (+ anything else, ignored).
    Returns winner, runners-up (the other candidates within tol, by latency) and the best on clean ID-val F1 for the record."""
    sel = rules["selection_v3"]
    tol = sel["tolerance"] if tol is None else tol
    order = {}
    for i, r in enumerate(rows):
        order.setdefault(r["name"], i)
    feas = [r for r in rows if feasible(r, rules["feasibility"])]
    best_clean = max(rows, key=lambda r: r["clean_val_f1"])["name"] if rows else None
    if not feas:
        return dict(winner=None, candidates=[], best_clean_val=best_clean, tol=tol)
    top = max(r["check_f1"] for r in feas)
    cands = [r for r in feas if r["check_f1"] >= top - tol - 1e-12]
    cands.sort(key=lambda r: (r["latency_ms"], r["check_ece"], order[r["name"]]))
    return dict(winner=cands[0]["name"], candidates=[c["name"] for c in cands], best_check_f1=top, best_clean_val=best_clean, tol=tol)
