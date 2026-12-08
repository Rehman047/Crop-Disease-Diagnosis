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
    z = np.load(shifted_path(results, design, seed, flip), allow_pickle=True)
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


# ----------------------------------------------------------------------------------------------
# Phase 4C extension: field-adapted designs next to lab-only designs, on the SAME held-out test-slice images
# ----------------------------------------------------------------------------------------------
EXTENSION_LINE = ("Rows labelled field-adapted were trained on a slice of the field photos. This goes beyond the brief's rule and is "
                  "reported as an extension.")


def read_split(results) -> pd.DataFrame:
    return pd.read_csv(Path(results) / "field_split.csv")


def small_class_list(path: str = "configs/field_split_small_classes.txt") -> list:
    p = Path(path)
    return [ln.split("\t")[0] for ln in p.read_text().splitlines() if ln.strip()] if p.exists() else []


def align_to(paths: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """Row positions in `paths` of every id in `wanted` (in the order of `wanted`). Raises if one is missing."""
    pos = {p: i for i, p in enumerate(paths)}
    missing = [w for w in wanted if w not in pos]
    if missing:
        raise KeyError(f"{len(missing)} test-slice images are missing from the saved logits, e.g. {missing[:2]}")
    return np.array([pos[w] for w in wanted])


def fa_replicates(results, fp: dict, test_ids: np.ndarray, use_t: bool = True) -> list:
    """[(probs on the test slice, labels, replicate index)] of the field-adapted final design, from saved logits and the FROZEN plan."""
    d = fp["final_design"]
    tta, kind = bool(d["tta_flip"]), d["kind"]
    mems, y = [], None
    for m in d["members"]:
        a = load_shifted(results, m["experiment"], int(m["seed"]))
        f = load_shifted(results, m["experiment"], int(m["seed"]), flip=True) if tta else a
        T = fp["temperatures"][f"{m['experiment']}@{m['seed']}"] if use_t else 1.0
        idx = align_to(a["paths"], test_ids)
        mems.append(member_probs(a["logits"][idx], f["logits"][idx], T, tta))
        y = a["labels"][idx]
    return [(mems[k], y, k) for k in range(len(mems))] if kind == "single" else [(combine(mems), y, 0)]


def lab_replicates(results, lab_plan: dict, test_ids: np.ndarray, names: set, use_t: bool = True) -> list:
    """[(candidate name, replicate, probs on the test slice, labels)] of lab-only candidates (Phase 4B frozen plan), same images."""
    rules = yaml.safe_load(open("configs/final_plan_rules.yaml"))["final_plan_rules"]
    scored = {pair for pair in scored_pairs(results) if not pair[0].startswith("fa_")}
    cands, _ = build_candidates(rules, scored)
    out = []
    for c in cands:
        if c.name not in names:
            continue
        for k, rep in enumerate(c.replicates):
            P, _, y, paths = candidate_replicate_probs(results, rep, lab_plan["temperatures"], c.tta, use_t)
            idx = align_to(paths, test_ids)
            out.append((c.name, k, P[idx], y[idx], lab_plan["high_cost_bias_b"].get(f"{c.name}#{k}", 0.0),
                        lab_plan["thresholds_tau"].get(f"{c.name}#{k}#max_softmax", {}).get("tau")))
    return out


def paired_bootstrap(pa, pb, y, hc_idx, n_classes, draws=2000, seed=0) -> dict:
    """95% interval of (A - B) for macro F1 and high-cost recall on the SAME resampled images."""
    rng = np.random.RandomState(seed)
    ya, yb = pa.argmax(1), pb.argmax(1)
    d = {"macro_f1": [], "high_cost_recall": []}
    for _ in range(draws):
        i = rng.randint(0, len(y), len(y))
        d["macro_f1"].append(fast_macro_f1(y[i], ya[i], n_classes) - fast_macro_f1(y[i], yb[i], n_classes))
        d["high_cost_recall"].append(hc_recall(y[i], ya[i], hc_idx) - hc_recall(y[i], yb[i], hc_idx))
    return {k: dict(mean=float(np.nanmean(v)), lo=float(np.nanpercentile(v, 2.5)), hi=float(np.nanpercentile(v, 97.5))) for k, v in d.items()}


def failure_grid(images_root, paths, y, pred, conf, class_names, out: Path, n: int = 12):
    """Most confident WRONG test images as a grid (reads the saved ids and the images only; no model)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    order = [i for i in np.argsort(-conf) if pred[i] != y[i]][:n]
    if not order:
        return
    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, i in zip(axes.ravel(), order):
        ax.imshow(Image.open(Path(images_root) / paths[i]).convert("RGB"))
        ax.set_title(f"true: {class_names[y[i]]}\npred: {class_names[pred[i]]} ({conf[i]:.2f})", fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def extension_report(res, lab_plan: dict, fp: dict, names, hc, draws: int = 2000, images_root=None) -> dict:
    """Table A + paired bootstrap + targets + per-class + confusions. `lab_plan` = frozen_plan of Phase 4B, `fp` = frozen_field_plan."""
    C = len(names)
    split = read_split(res)
    test_ids = np.array(sorted(split.loc[split["slice"] == "test", "image_id"]))
    small = small_class_list()
    out = Path(res) / "field_report"
    out.mkdir(exist_ok=True)
    wanted = {lab_plan["final"]["name"] if lab_plan.get("final") else None} | {v["name"] for v in lab_plan["alternatives"].values() if v}
    wanted |= {"a0_image_only", "a1_image_text_full", "r2_bgmix_fused", "r1b_bgmix_image"}
    rows, store = [], {}
    fa_name = "field-adapted: " + fp["final_design"]["name"]
    for use_t, when in ((False, "before_T"), (True, "after_frozen_T")):
        for P, y, k in fa_replicates(res, fp, test_ids, use_t):
            op = fp["operating_point"][min(k, len(fp["operating_point"]) - 1)]
            b = op["b"] if use_t else 0.0
            tau = op["taus"]["max_softmax"]["tau"] if use_t else None
            r = evaluate_replicate(P, y, hc, C, tau, b, draws if use_t else 0)
            rows.append(dict(group="field-adapted", name=fa_name, replicate=k, when=when, b=b, **r))
            if use_t:
                store[(fa_name, k)] = (apply_bias(P, hc, b), y)
        for name, k, P, y, b0, tau0 in lab_replicates(res, lab_plan, test_ids, wanted, use_t):
            b, tau = (b0, tau0) if use_t else (0.0, None)
            rows.append(dict(group="lab-only", name=name, replicate=k, when=when, b=b,
                             **evaluate_replicate(P, y, hc, C, tau, b, draws if use_t else 0)))
            if use_t:
                store[(name, k)] = (apply_bias(P, hc, b), y)
    table = pd.DataFrame(rows)
    table.to_csv(out / "field_adapted_table_A.csv", index=False)
    after = table[table["when"] == "after_frozen_T"]
    lab_after = after[after["group"] == "lab-only"].groupby("name")["macro_f1"].mean()
    refs = {"lab_only_frozen_final": lab_plan["final"]["name"] if lab_plan.get("final") else None,
            "lab_only_best_on_test_slice": lab_after.idxmax() if len(lab_after) else None}
    paired = []
    fa_keys = sorted(k for k in store if k[0] == fa_name)
    for label, ref in refs.items():
        if ref is None:
            continue
        for fk in fa_keys:
            rk = (ref, fk[1] if (ref, fk[1]) in store else 0)
            if rk not in store:
                continue
            (pa, y), (pb, y2) = store[fk], store[rk]
            assert np.array_equal(y, y2), "paired comparison needs the same images"
            for m, v in paired_bootstrap(pa, pb, y, hc, C, draws).items():
                paired.append(dict(reference=label, reference_design=ref, field_adapted_replicate=fk[1], metric=m, **v))
    pd.DataFrame(paired).to_csv(out / "paired_bootstrap.csv", index=False)
    tg = []
    for (grp, nm), g in after.groupby(["group", "name"]):
        row = dict(group=grp, name=nm, n_replicates=len(g), n_images=int(g["n"].iloc[0]))
        for key, tgt, ge in (("high_cost_recall", 0.90, True), ("macro_f1", 0.75, True), ("ece", 0.10, False)):
            v = float(g[key].mean())
            lo, hi = float(g[f"{key}_ci_lo"].mean()), float(g[f"{key}_ci_hi"].mean())
            met = v >= tgt if ge else v <= tgt
            clear = (lo >= tgt) if ge else (hi <= tgt)
            row.update({key: v, f"{key}_ci_lo": lo, f"{key}_ci_hi": hi, f"{key}_target": tgt,
                        f"{key}_status": ("MET" if met else "NOT MET") + (" (interval clear)" if met and clear else (" (interval crosses the target)" if met or (lo <= tgt <= hi) else ""))})
        tg.append(row)
    pd.DataFrame(tg).to_csv(out / "targets_extension.csv", index=False)
    (key0, y0) = (fa_keys[0], store[fa_keys[0]][1]) if fa_keys else (None, None)
    if key0:
        P0 = store[key0][0]
        pc, cf = per_class_and_confusions(P0, y0, names)
        pc.to_csv(out / "per_class_field_adapted.csv", index=False)
        cf.to_csv(out / "top_confusions_field_adapted.csv", index=False)
        if images_root is not None:
            failure_grid(images_root, test_ids, y0, P0.argmax(1), P0.max(1), names, out / "failures_field_adapted.png")
    n_pairs = len([1 for p in scored_pairs(res)])
    lines = [EXTENSION_LINE, f"Designs and seeds scored: {n_pairs}; each scored once.",
             f"Held-out test slice: {len(test_ids)} images; classes without a test image (excluded from the test macro averages): {small if small else 'none'}"]
    (out / "EXTENSION_HEADER.txt").write_text("\n".join(lines) + "\n")
    return dict(table=table, paired=pd.DataFrame(paired), targets=pd.DataFrame(tg), header=lines)


def main():
    from .logits_inventory import class_names, hc_indices
    ap = argparse.ArgumentParser(description="Field (PlantDoc) report from saved logits and the frozen plan. No inference.")
    ap.add_argument("--results", default="results")
    ap.add_argument("--frozen", default=FROZEN_PATH)
    ap.add_argument("--hash", default=HASH_PATH)
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--extension", action="store_true", help="Phase 4C: add the field-adapted tables (needs configs/frozen_field.yaml)")
    ap.add_argument("--images-root", default=None, help="only for the failure image grid (reads images, no model)")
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
        if d not in covered and not d.startswith("fa_"):        # field-adapted runs hold the TEST slice only: they have their own tables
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
    if a.extension:
        from .freeze_field import require_frozen_field
        fp = require_frozen_field()["frozen_field_plan"]
        ext = extension_report(res, plan, fp, names, hc, a.draws, a.images_root)
        print("\n" + "\n".join(ext["header"]))
        print(ext["targets"].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        print(ext["paired"].to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
