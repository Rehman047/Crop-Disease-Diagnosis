"""Field report: turns the SAVED PlantDoc outputs of one controlled scoring pass into tables (Phase 4B). It performs NO inference,
trains nothing, and loads no model or image: it reads `logits_shifted.npz` / `logits_shifted_flip.npz` (written once by
src.shifted at scoring time) and the FROZEN plan (configs/frozen_final.yaml: temperatures, bias b, thresholds tau, members, TTA).
It refuses to run unless that plan exists and still matches its stored hash.

It reports EVERY design and seed that was scored, not only the best one, and says how many were scored:
  "Designs and seeds scored on PlantDoc: N; each scored once."
Per design / candidate: macro F1, high-cost recall, ECE before and after the frozen temperature, strict (abstention = miss) and
selective numbers with coverage, risk-coverage curve, per-class table, top confusion pairs, bootstrap 95% confidence intervals
(images resampled, 2000 draws) and a comparison with the five targets. Ensembles are computed from their members' saved logits
(no new look at PlantDoc). Round-two field results: label them as such wherever they are shown.

Usage: python -m src.field_report [--results results] [--frozen configs/frozen_final.yaml]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .calibrate import ece, nll, softmax
from .ensemble import build_candidates, combine, member_probs
from .freeze import FROZEN_PATH, HASH_PATH, require_frozen
from .hc_adjust import apply_bias
from .selective import confidence_scores, risk_coverage, selective_metrics

TARGETS = dict(high_cost_recall=0.90, shifted_macro_f1=0.75, params_m=25.0, latency_ms=100.0, ece=0.10)
SEEDS = (42, 123, 456)


def shifted_path(results, design, seed, flip=False) -> Path:
    return Path(results) / "runs" / design / f"seed_{seed}" / f"logits_shifted{'_flip' if flip else ''}.npz"


def scored_pairs(results) -> list:
    """[(design, seed)] with saved PlantDoc logits."""
    out = []
    for f in sorted((Path(results) / "runs").glob("*/seed_*/logits_shifted.npz")):
        out.append((f.parent.parent.name, int(f.parent.name.split("_")[1])))
    return out


def load_shifted(results, design, seed, flip=False) -> dict:
    z = np.load(shifted_path(results, design, seed, flip), allow_pickle=False)
    return dict(logits=z["logits"].astype(np.float64), labels=z["labels"].astype(int), paths=z["paths"].astype(str))


def fast_macro_f1(y, p, n_classes: int) -> float:
    """Macro F1 over classes present in y (same definition as src.metrics.macro_f1), from counts: fast enough to bootstrap."""
    tp = np.bincount(y[y == p], minlength=n_classes).astype(float)
    sup, pred = np.bincount(y, minlength=n_classes).astype(float), np.bincount(p, minlength=n_classes).astype(float)
    present = sup > 0
    f1 = np.where(sup + pred > 0, 2 * tp / np.maximum(sup + pred, 1), 0.0)
    return float(f1[present].mean())


def hc_recall(y, p, hc_idx) -> float:
    rec = [(p[y == c] == c).mean() for c in np.unique(y) if c in set(hc_idx)]
    return float(np.mean(rec)) if rec else float("nan")


def bootstrap_ci(probs, y, hc_idx, n_classes, draws: int = 2000, seed: int = 0) -> dict:
    """95% percentile intervals of macro F1, high-cost recall and ECE, resampling IMAGES with replacement."""
    rng = np.random.RandomState(seed)
    pred = probs.argmax(1)
    vals = {"macro_f1": [], "high_cost_recall": [], "ece": []}
    for _ in range(draws):
        i = rng.randint(0, len(y), len(y))
        vals["macro_f1"].append(fast_macro_f1(y[i], pred[i], n_classes))
        vals["high_cost_recall"].append(hc_recall(y[i], pred[i], hc_idx))
        vals["ece"].append(ece(probs[i], y[i]))
    return {k: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) for k, v in vals.items()}


def candidate_replicate_probs(results, rep, temps, tta, use_t: bool = True):
    ps, labels, paths = [], None, None
    for d, s in rep:
        a = load_shifted(results, d, s)
        f = load_shifted(results, d, s, flip=True) if tta else a
        T = temps[f"{d}@{s}"] if use_t else 1.0
        ps.append(member_probs(a["logits"], f["logits"], T, tta))
        labels, paths = a["labels"], a["paths"]
    return combine(ps), ps, labels, paths


def evaluate_replicate(probs, y, hc_idx, n_classes, tau=None, b=0.0, draws=2000) -> dict:
    p = apply_bias(probs, hc_idx, b)
    pred = p.argmax(1)
    out = dict(n=len(y), macro_f1=fast_macro_f1(y, pred, n_classes), high_cost_recall=hc_recall(y, pred, hc_idx),
               accuracy=float((pred == y).mean()), ece=ece(p, y), nll=nll(p, y))
    if draws:                                                    # intervals only for the frozen-plan numbers (the "after" rows)
        for k, (lo, hi) in bootstrap_ci(p, y, hc_idx, n_classes, draws).items():
            out[f"{k}_ci_lo"], out[f"{k}_ci_hi"] = lo, hi
    if tau is not None:
        ans = confidence_scores(p)["max_softmax"] >= tau
        out.update({f"sel_{k}": v for k, v in selective_metrics(y, pred, ans, hc_idx).items()})
        out["tau"] = tau
    return out


def per_class_and_confusions(probs, y, class_names, top: int = 10):
    pred = probs.argmax(1)
    rows = [dict(class_name=class_names[c], support=int((y == c).sum()), recall=float((pred[y == c] == c).mean()),
                 precision=float((y[pred == c] == c).mean()) if (pred == c).any() else float("nan")) for c in np.unique(y)]
    pairs = pd.Series([(class_names[a], class_names[b]) for a, b in zip(y[pred != y], pred[pred != y])]).value_counts().head(top)
    return pd.DataFrame(rows), pd.DataFrame([dict(true=a, predicted=b, count=int(n)) for (a, b), n in pairs.items()])


def main():
    from .logits_inventory import class_names, hc_indices
    ap = argparse.ArgumentParser(description="Field (PlantDoc) report from saved logits and the frozen plan. No inference.")
    ap.add_argument("--results", default="results")
    ap.add_argument("--frozen", default=FROZEN_PATH)
    ap.add_argument("--hash", default=HASH_PATH)
    ap.add_argument("--draws", type=int, default=2000)
    a = ap.parse_args()
    plan = require_frozen(a.frozen, a.hash)["frozen_plan"]
    res = Path(a.results)
    names, hc = class_names(res), hc_indices(res)
    C = len(names)
    scored = scored_pairs(res)
    out = res / "field_report"
    out.mkdir(exist_ok=True)
    line = f"Designs and seeds scored on PlantDoc: {len(scored)}; each scored once."
    temps, taus, bs = plan["temperatures"], plan["thresholds_tau"], plan["high_cost_bias_b"]
    rows = []
    rules = yaml.safe_load(open("configs/final_plan_rules.yaml"))["final_plan_rules"]
    cands, _ = build_candidates(rules, set(scored))
    wanted = {plan["final"]["name"] if plan.get("final") else None} | {v["name"] for v in plan["alternatives"].values() if v}
    wanted |= {"a0_image_only", "a1_image_text_full"}
    covered = {d for c in cands for rep in c.replicates for d, _ in rep}
    pcs, confs = [], []
    for c in cands:                                   # every single (plain and +flip) and every ensemble whose members were scored
        for k, rep in enumerate(c.replicates):
            for when, use_t in (("before_T", False), ("after_frozen_T", True)):
                P, _, y, _ = candidate_replicate_probs(res, rep, temps, c.tta, use_t)
                key = f"{c.name}#{k}"
                b = bs.get(key, 0.0) if use_t else 0.0
                tau = taus.get(f"{key}#max_softmax", {}).get("tau") if use_t else None
                rows.append(dict(kind=c.kind, name=c.name, replicate=k, when=when, b=b,
                                 **evaluate_replicate(P, y, hc, C, tau, b, a.draws if use_t else 0)))
                if use_t and k == 0 and (c.name in wanted or c.kind == "ensemble"):
                    Pb = apply_bias(P, hc, b)
                    pc, cf = per_class_and_confusions(Pb, y, names)
                    pcs.append(pc.assign(candidate=c.name)), confs.append(cf.assign(candidate=c.name))
                    cov, risk = risk_coverage(confidence_scores(Pb)["max_softmax"], Pb.argmax(1) == y)
                    pd.DataFrame(dict(coverage=cov[::10], risk=risk[::10])).to_csv(out / f"risk_coverage_{c.name}.csv", index=False)
    for d, s in scored:                               # scored models that no candidate covers (for example an extra INT8 copy)
        if d not in covered:
            r = load_shifted(res, d, s)
            for when, T in (("before_T", 1.0), ("after_frozen_T", temps.get(f"{d}@{s}", 1.0))):
                rows.append(dict(kind="single", name=d, replicate=s, when=when, b=0.0,
                                 **evaluate_replicate(softmax(r["logits"], T), r["labels"], hc, C, None, 0.0, a.draws if T != 1.0 else 0)))
    table = pd.DataFrame(rows)
    table.to_csv(out / "field_metrics.csv", index=False)
    if pcs:
        pd.concat(pcs).to_csv(out / "per_class.csv", index=False)
        pd.concat(confs).to_csv(out / "top_confusions.csv", index=False)
    # targets: achieved value of each, met or not (params / latency come from the frozen plan, i.e. the lab-side benchmark)
    cost = {x["name"]: x for x in [plan.get("final"), *plan["alternatives"].values()] if x}
    tgt = []
    for (n, w), g in table[table["when"] == "after_frozen_T"].groupby(["name", "when"]):
        c = cost.get(n, {})
        row = dict(name=n, n_replicates=len(g), shifted_macro_f1=g["macro_f1"].mean(), high_cost_recall=g["high_cost_recall"].mean(),
                   ece=g["ece"].mean(), params_m=c.get("params_m", np.nan), latency_ms=c.get("latency_ms", np.nan))
        row.update({f"meets_{k}": (row[k] >= v if k in ("high_cost_recall", "shifted_macro_f1") else row[k] <= v) for k, v in TARGETS.items()})
        tgt.append(row)
    pd.DataFrame(tgt).to_csv(out / "targets.csv", index=False)
    (out / "SCORED.txt").write_text(line + "\n" + json.dumps([f"{d}@{s}" for d, s in scored]) + "\n")
    print(line)
    print(pd.DataFrame(tgt).to_string(index=False, float_format=lambda x: f"{x:.4f}") if tgt else "no candidates scored")
    print("\nRound-two field results (PlantDoc, scored once per design and seed). Not used for any choice.")


if __name__ == "__main__":
    main()
