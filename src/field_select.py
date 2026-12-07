"""Selection rule v4, field calibration and the final field design (Phase 4C, a DISCLOSED EXTENSION).

Everything here works on the field VALIDATION slice (saved logits `logits_field_val[_flip].npz` written by src.field_train). It never
imports src.shifted and cannot load the field TEST slice. Rules: configs/field_adapt.yaml, configs/field_calibration.yaml.

  python -m src.field_select grid     # the 10-run table + winner (needs a one-session latency measurement)
  python -m src.field_select final    # temperature per seed, cross-fitting, ensemble/TTA choice, tau, bias
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .calibrate import ece, fit_temperature, softmax
from .ensemble import combine, member_probs
from .hc_adjust import apply_bias, choose_b, hc_report
from .selective import answered_mask, choose_tau, confidence_scores, disagreement_score, selective_metrics

CAL_PATH = "configs/field_calibration.yaml"


def load_cal(path: str = CAL_PATH) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)["field_calibration"]


def recipe_number(r: str) -> int:
    return int(r.lstrip("R"))


# ----------------------------------------------------------------------------------------------
# Selection rule v4 (pure function of a table)
# ----------------------------------------------------------------------------------------------
def select_v4(rows: list, params_max: float = 25.0, latency_max: float = 100.0, tol: float = 0.01) -> dict:
    """rows: dicts with init, recipe, val_f1, params_m, latency_ms. Feasible -> best val F1 -> within `tol` -> lowest latency
    (ties: lower recipe number, then FA_img before FA_fused)."""
    for r in rows:
        r["feasible"] = bool(r["params_m"] <= params_max and r["latency_ms"] <= latency_max)
    ok = [r for r in rows if r["feasible"]]
    if not ok:
        return dict(winner=None, within_tolerance=[], best_val_f1=None)
    best = max(r["val_f1"] for r in ok)
    near = [r for r in ok if r["val_f1"] >= best - tol - 1e-12]
    near.sort(key=lambda r: (r["latency_ms"], recipe_number(r["recipe"]), 0 if r["init"] == "FA_img" else 1))
    return dict(winner=dict(init=near[0]["init"], recipe=near[0]["recipe"]), within_tolerance=[(r["init"], r["recipe"]) for r in near],
                best_val_f1=float(best))


def select_design(rows: list, params_max: float = 25.0, latency_max: float = 100.0, tol: float = 0.002) -> dict:
    """Final field design among single / single+flip / ens3 / ens3+flip: feasible, best val macro F1 after T, within tol, lowest latency."""
    for r in rows:
        r["feasible"] = bool(r["params_m"] <= params_max and r["latency_ms"] <= latency_max)
    ok = [r for r in rows if r["feasible"]]
    if not ok:
        return dict(winner=None, within_tolerance=[])
    best = max(r["val_f1"] for r in ok)
    near = sorted((r for r in ok if r["val_f1"] >= best - tol - 1e-12), key=lambda r: (r["latency_ms"], r["name"]))
    return dict(winner=near[0]["name"], within_tolerance=[r["name"] for r in near], best_val_f1=float(best))


# ----------------------------------------------------------------------------------------------
# Cross-fitted calibration estimate (folds = clusters, stratified by class)
# ----------------------------------------------------------------------------------------------
def cluster_folds(clusters: np.ndarray, labels: np.ndarray, folds: int, seed: int) -> np.ndarray:
    """Fold id per image. A cluster is never split; clusters of one class are spread over the folds in hash order."""
    fold_of = {}
    for cls in np.unique(labels):
        cl = sorted({c for c in clusters[labels == cls] if c not in fold_of},
                    key=lambda c: hashlib.sha1(f"{seed}:{c}".encode()).hexdigest())
        for i, c in enumerate(cl):
            fold_of[c] = i % folds
    return np.array([fold_of[c] for c in clusters])


def crossfit_ece(logits: np.ndarray, labels: np.ndarray, clusters: np.ndarray, folds: int = 5, seed: int = 0,
                 bounds=(0.05, 20.0), bins: int = 15) -> dict:
    """Fit T on 4 folds, ECE on the 5th; mean and spread over folds, plus the pooled ECE of all held-out predictions."""
    f = cluster_folds(clusters, labels, folds, seed)
    per, pooled = [], np.zeros_like(logits)
    for k in range(folds):
        te, tr = f == k, f != k
        if not te.any() or not tr.any():
            continue
        T = fit_temperature(logits[tr], labels[tr], bounds)
        pooled[te] = logits[te] / T
        per.append(ece(softmax(logits[te], T), labels[te], bins))
    return dict(mean=float(np.mean(per)), std=float(np.std(per)), folds=len(per),
                pooled=float(ece(softmax(pooled, 1.0), labels, bins)))


# ----------------------------------------------------------------------------------------------
# Candidates from saved validation logits
# ----------------------------------------------------------------------------------------------
def load_val(results, exp: str, seed: int, flip: bool = False) -> dict:
    z = np.load(Path(results) / "runs" / exp / f"seed_{seed}" / f"logits_field_val{'_flip' if flip else ''}.npz", allow_pickle=True)
    return dict(logits=z["logits"].astype(np.float64), labels=z["labels"].astype(int), paths=z["paths"].astype(str))


def candidate_probs(plain: dict, flip: dict, temps: dict, seeds: list, kind: str, tta: bool) -> tuple:
    """(list of per-replicate probabilities, member lists). single -> one replicate per seed; ens3 -> one replicate of all seeds."""
    mem = {s: member_probs(plain[s]["logits"], flip[s]["logits"], temps[s], tta) for s in seeds}
    if kind == "single":
        return [mem[s] for s in seeds], [[mem[s]] for s in seeds]
    return [combine([mem[s] for s in seeds])], [[mem[s] for s in seeds]]


def val_row(name, probs_list, labels, hc_idx) -> dict:
    """Mean over replicates of the strict validation metrics."""
    rows = []
    for p in probs_list:
        h = hc_report(p, labels, hc_idx)
        rows.append(dict(val_f1=h["macro_f1"], hc_recall=h["high_cost_recall"], ece_after=ece(p, labels, 15), accuracy=float((p.argmax(1) == labels).mean())))
    return dict(name=name, **{k: float(np.mean([r[k] for r in rows])) for k in rows[0]})


def design_names() -> list:
    return ["single", "single+flip", "ens3", "ens3+flip"]


def fit_operating_point(probs_list, member_lists, labels, hc_idx, cal: dict) -> list:
    """Per replicate: bias b (grid, rule of field_calibration.yaml), then tau for every score. Strict metrics at tau, with coverage."""
    sel, hcc = cal["selective"], cal["high_cost_adjustment"]
    out = []
    for k, (p, mem) in enumerate(zip(probs_list, member_lists)):
        b, _ = choose_b(p, labels, hc_idx, hcc["grid_b"], 0.005)
        pb = apply_bias(p, hc_idx, b)
        taus, rows = {}, []
        acc_target = float(sel["rule"].split(">=")[-1].strip())
        for sname in sel["scores"]:
            if sname == "member_disagreement":
                if len(mem) < 2:
                    continue
                s = disagreement_score(mem)
            else:
                s = confidence_scores(pb)[sname]
            tau, rule = choose_tau(s, pb.argmax(1) == labels, acc_target, 0.60)
            taus[sname] = dict(tau=float(tau), rule=rule)
            rows.append(dict(replicate=k, score=sname, tau=float(tau), rule=rule,
                             **selective_metrics(labels, pb.argmax(1), answered_mask(s, tau), hc_idx)))
        out.append(dict(replicate=k, b=float(b), taus=taus, table=rows))
    return out


def select_final(results, winner: dict, seeds=(42, 123, 456), bench=None) -> dict:
    """Temperature per seed, cross-fitting, the four candidates, the rule, then b and tau for the winner."""
    from .field_train import run_name
    from .logits_inventory import hc_indices
    cal = load_cal()
    tb = (0.05, 20.0)                                  # bounds fixed in configs/field_calibration.yaml (same as calibration.yaml)
    exp = run_name(winner["init"], winner["recipe"])
    plain = {s: load_val(results, exp, s) for s in seeds}
    flip = {s: load_val(results, exp, s, True) for s in seeds}
    labels = plain[seeds[0]]["labels"]
    for s in seeds:
        assert np.array_equal(plain[s]["labels"], labels) and np.array_equal(plain[s]["paths"], plain[seeds[0]]["paths"]), "validation rows differ between seeds"
    split = pd.read_csv(Path(results) / "field_split.csv").set_index("image_id")
    clusters = split.loc[plain[seeds[0]]["paths"], "cluster_id"].to_numpy()
    hc_idx = hc_indices(results)
    temps = {s: fit_temperature(plain[s]["logits"], labels, tb) for s in seeds}
    cf = {s: crossfit_ece(plain[s]["logits"], labels, clusters, cal["honest_estimate"]["folds"], cal["honest_estimate"]["seed"], tb) for s in seeds}
    rows, parts = [], {}
    for name in design_names():
        kind, tta = ("single" if name.startswith("single") else "ens3"), name.endswith("+flip")
        pl, mem = candidate_probs(plain, flip, temps, list(seeds), kind, tta)
        parts[name] = (pl, mem)
        r = val_row(name, pl, labels, hc_idx)
        if bench:
            r.update(params_m=bench[name]["params_m"], latency_ms=bench[name]["latency_ms"])
        else:
            r.update(params_m=0.0, latency_ms=0.0)
        rows.append(r)
    pick = select_design(rows)
    final = pick["winner"]
    op = fit_operating_point(*parts[final], labels, hc_idx, cal) if final else []
    return dict(experiment=exp, winner_recipe=winner, temperatures={str(s): float(t) for s, t in temps.items()},
                crossfit_ece={str(s): v for s, v in cf.items()}, ece_before={str(s): float(ece(softmax(plain[s]["logits"], 1.0), labels, 15)) for s in seeds},
                candidates=rows, final_design=final, within_tolerance=pick.get("within_tolerance"), operating_point=op,
                n_val_images=int(len(labels)), note="validation numbers are optimistic: the recipe, the temperature, b and tau share this slice")


# ----------------------------------------------------------------------------------------------
# Timing (one session)
# ----------------------------------------------------------------------------------------------
def time_models(base: str, plan: dict, runs: list, smoke=False, previous_results=None, one_session_note="") -> dict:
    """{(init, recipe): dict(params_m, latency_ms)} measured at 1 CPU thread at the recipe's own image size, in this one process."""
    from .benchmark import cpu_latency
    from .field_train import field_config, load_field_adapt
    from .model import build_model
    from .quantize import EFFICIENCY_PATH, load_efficiency
    fa, eff = load_field_adapt(), load_efficiency(EFFICIENCY_PATH)
    bench = eff["benchmark"]
    out = {}
    for init, recipe in runs:
        cfg = field_config(base, plan, init, recipe, fa, smoke, previous_results)
        n_classes = len(pd.read_csv(Path(cfg["paths"]["results_dir"]) / "class_mapping.csv"))
        m = build_model(cfg, n_classes).eval()
        r = cpu_latency(m, cfg["data"]["image_size"], cfg["text"], 1, bench["repeats"], bench["warmup"], bench["runs"])
        out[(init, recipe)] = dict(params_m=sum(p.numel() for p in m.parameters()) / 1e6, latency_ms=r["mean"], latency_std=r["std"])
    return out


def main():
    from .field_train import field_config, load_field_adapt, run_name
    from .plan import BASE_PATH, PLAN_PATH, load_plan
    from .utils import results_dir
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["grid", "final"])
    ap.add_argument("--base", default=BASE_PATH)
    ap.add_argument("--plan", default=PLAN_PATH)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="*", default=[42, 123, 456])
    ap.add_argument("--previous-results", default=None)
    a = ap.parse_args()
    plan, fa = load_plan(PLAN_PATH if a.plan is None else a.plan), load_field_adapt()
    res = results_dir(field_config(a.base, plan, "FA_img", "R1", fa, a.smoke, a.previous_results))
    out = res / "field"
    out.mkdir(exist_ok=True)
    if a.what == "grid":
        grid = [(i, r) for i in fa["inits"] for r in fa["recipes"]]
        lat = time_models(a.base, plan, grid, a.smoke, a.previous_results)
        rows = []
        for i, r in grid:
            f = res / "runs" / run_name(i, r) / "seed_42" / "train_summary.json"
            if not f.exists():
                continue
            s = json.loads(f.read_text())
            rows.append(dict(init=i, recipe=r, image_size=s["image_size"], val_f1=s["best_field_val_macro_f1"], best_epoch=s["best_epoch"],
                             **lat[(i, r)]))
        sel = select_v4(rows)
        pd.DataFrame(rows).to_csv(out / "grid_table.csv", index=False)
        (out / "grid_winner.json").write_text(json.dumps(sel, indent=1))
        print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        print("\nWINNER (rule v4):", sel["winner"], "| within 0.01 of the best:", sel["within_tolerance"])
    else:
        win = json.loads((out / "grid_winner.json").read_text())["winner"]
        lat = time_models(a.base, plan, [(win["init"], win["recipe"])], a.smoke, a.previous_results)[(win["init"], win["recipe"])]
        from .benchmark import cpu_latency
        from .ensemble import SeqEnsemble
        from .model import build_model
        from .quantize import EFFICIENCY_PATH, load_efficiency
        bench = load_efficiency(EFFICIENCY_PATH)["benchmark"]
        cfg = field_config(a.base, plan, win["init"], win["recipe"], fa, a.smoke, a.previous_results)
        n_classes = len(pd.read_csv(res / "class_mapping.csv"))
        mk = lambda n, flip: SeqEnsemble([build_model(cfg, n_classes).eval() for _ in range(n)], flip=flip)
        cost = {}
        for name in design_names():
            n, flip = (1 if name.startswith("single") else 3), name.endswith("+flip")
            t = cpu_latency(mk(n, flip), cfg["data"]["image_size"], cfg["text"], 1, bench["repeats"], bench["warmup"], bench["runs"])
            cost[name] = dict(params_m=lat["params_m"] * n, latency_ms=t["mean"])
        sel = select_final(res, win, tuple(a.seeds), cost)
        (out / "final_field_design.json").write_text(json.dumps(sel, indent=1))
        pd.DataFrame(sel["candidates"]).to_csv(out / "field_validation_candidates.csv", index=False)
        print(pd.DataFrame(sel["candidates"]).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        print("temperatures:", sel["temperatures"], "| cross-fitted ECE:", {k: round(v["mean"], 4) for k, v in sel["crossfit_ece"].items()})
        print("FINAL FIELD DESIGN:", sel["final_design"])


if __name__ == "__main__":
    main()
