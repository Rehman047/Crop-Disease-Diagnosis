"""Temperature scaling and calibration metrics (Phase 4B). Works on SAVED LOGITS only: no model, no images, no PlantDoc.

Rules (configs/calibration.yaml, pre-registered):
  * ONE scalar temperature T per (design, seed), fitted by minimising NLL over log T (L-BFGS) on the pooled CALIBRATION
    halves of the distorted (dval) and hard (hval) validation sets. The CHECK halves, clean ID-test and everything else only
    REPORT. Sensitivity fits (clean ID-val only, dval only, hval only) are computed and reported, never used for the choice.
  * the calibration/check split is by SOURCE IMAGE: the clean, distorted and hard version of one validation image share a half.
  * ECE with 15 equal-width bins (headline) and 15 equal-mass bins (also reported).

HONEST EXPECTATION: a temperature fitted on lab-made data repairs lab-side miscalibration. It is not expected to repair the
field overconfidence seen in round one (PlantDoc ECE 0.43-0.50 for most designs, where accuracy was low).

Usage:  python -m src.calibrate [--results results] [--designs ...]      # writes results/calibration/*.csv, *.json, reliability PNGs
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import minimize

CONFIG_PATH = "configs/calibration.yaml"
SETS = ("id_val", "id_test", "val_distorted", "val_hard")     # logits_<set>[_flip].npz


def load_config(path: str = CONFIG_PATH) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)["calibration"]


# ----------------------------------------------------------------------------------------------
# Numerics
# ----------------------------------------------------------------------------------------------
def softmax(logits: np.ndarray, T: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / T
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(probs: np.ndarray, labels: np.ndarray) -> float:
    return float(-np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-12, None)).mean())


def brier(probs: np.ndarray, labels: np.ndarray) -> float:
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(labels)), labels] = 1.0
    return float(((probs - onehot) ** 2).sum(axis=1).mean())


def ece(probs: np.ndarray, labels: np.ndarray, bins: int = 15, adaptive: bool = False) -> float:
    """Expected calibration error. equal-width bins by default; adaptive=True uses equal-mass bins."""
    conf, pred = probs.max(axis=1), probs.argmax(axis=1)
    correct = (pred == labels).astype(float)
    n = len(labels)
    if n == 0:
        return float("nan")
    if adaptive:                                       # equal-mass bins; equal confidences are never split across bins
        edges = np.unique(np.quantile(conf, np.linspace(0, 1, bins + 1)[1:-1]))
        which = np.searchsorted(edges, conf, side="right")
        groups = [np.flatnonzero(which == b) for b in range(len(edges) + 1)]
    else:
        edges = np.linspace(0.0, 1.0, bins + 1)
        which = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, bins - 1)
        groups = [np.flatnonzero(which == b) for b in range(bins)]
    return float(sum(len(g) / n * abs(correct[g].mean() - conf[g].mean()) for g in groups if len(g)))


def fit_temperature(logits: np.ndarray, labels: np.ndarray, bounds=(0.05, 20.0), max_iter: int = 200) -> float:
    """argmin_T NLL(softmax(logits / T)), by L-BFGS-B over log T (so T stays positive), start T = 1."""
    lo, hi = math.log(bounds[0]), math.log(bounds[1])

    def f(u):
        return nll(softmax(logits, math.exp(u[0])), labels)
    res = minimize(f, x0=[0.0], method="L-BFGS-B", bounds=[(lo, hi)], options=dict(maxiter=max_iter))
    return float(math.exp(res.x[0]))


# ----------------------------------------------------------------------------------------------
# Calibration / check split (by source image)
# ----------------------------------------------------------------------------------------------
def _h(seed, path) -> int:
    return int(hashlib.sha1(f"{seed}:{path}".encode()).hexdigest()[:12], 16)


def calibration_split(paths, labels, seed: int = 0, fraction: float = 0.5) -> np.ndarray:
    """Boolean mask over the validation images: True = CALIBRATION half. Per class, order by sha1(seed:path), first
    ceil(fraction * n) go to calibration. Deterministic and independent of the row order."""
    paths, labels = np.asarray(paths), np.asarray(labels)
    is_cal = np.zeros(len(paths), dtype=bool)
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        order = idx[np.argsort([_h(seed, paths[i]) for i in idx], kind="stable")]
        is_cal[order[: math.ceil(fraction * len(idx))]] = True
    return is_cal


def split_frame(paths, labels, seed: int = 0, fraction: float = 0.5) -> pd.DataFrame:
    m = calibration_split(paths, labels, seed, fraction)
    return pd.DataFrame(dict(path=paths, label=labels, half=np.where(m, "calibration", "check")))


def file_sha1(path) -> str:
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


# ----------------------------------------------------------------------------------------------
# Saved logits
# ----------------------------------------------------------------------------------------------
def logits_path(results, design: str, seed: int, tag: str, flip: bool = False) -> Path:
    return Path(results) / "runs" / design / f"seed_{seed}" / f"logits_{tag}{'_flip' if flip else ''}.npz"


def load_logits(results, design: str, seed: int, tag: str, flip: bool = False) -> dict:
    z = np.load(logits_path(results, design, seed, tag, flip), allow_pickle=True)  # our own files; older phases saved paths as an object array
    return dict(logits=z["logits"].astype(np.float64), labels=z["labels"].astype(int), paths=z["paths"].astype(str))


def pooled_calibration(results, design, seed, is_cal, tags=("val_distorted", "val_hard")):
    """(logits, labels) of the CALIBRATION halves of the listed sets, stacked."""
    L, Y = [], []
    for t in tags:
        d = load_logits(results, design, seed, t)
        L.append(d["logits"][is_cal]), Y.append(d["labels"][is_cal])
    return np.concatenate(L), np.concatenate(Y)


# ----------------------------------------------------------------------------------------------
# Metrics bundle
# ----------------------------------------------------------------------------------------------
def metrics_at(logits, labels, T: float, hc_idx=None, bins: int = 15) -> dict:
    from .metrics import macro_f1
    p = softmax(logits, T)
    pred = p.argmax(1)
    out = dict(n=len(labels), T=T, accuracy=float((pred == labels).mean()), macro_f1=macro_f1(labels, pred),
               ece=ece(p, labels, bins), ece_adaptive=ece(p, labels, bins, adaptive=True), nll=nll(p, labels),
               brier=brier(p, labels))
    if hc_idx is not None:
        m = np.isin(labels, hc_idx)
        out["high_cost_recall"] = float(np.mean([(pred[labels == c] == c).mean() for c in np.unique(labels[m])])) if m.any() else float("nan")
    return out


def reliability_bins(probs, labels, bins: int = 15) -> pd.DataFrame:
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, bins - 1)
    rows = [dict(bin=b, n=int((which == b).sum()), confidence=float(conf[which == b].mean()) if (which == b).any() else np.nan,
                 accuracy=float((pred[which == b] == labels[which == b]).mean()) if (which == b).any() else np.nan) for b in range(bins)]
    return pd.DataFrame(rows)


def run_design(results, design: str, seed: int, cfg: dict, split: np.ndarray, families: dict, hc_idx=None) -> dict:
    """Fit T (pooled calibration halves) plus the three sensitivity fits and report before/after on every set and half."""
    bins = cfg["ece"]["bins"]
    lo_hi = tuple(cfg["temperature"]["bounds"])
    L, Y = pooled_calibration(results, design, seed, split)
    T = fit_temperature(L, Y, lo_hi)
    sens = {}
    idv = load_logits(results, design, seed, "id_val")
    dv, hv = load_logits(results, design, seed, "val_distorted"), load_logits(results, design, seed, "val_hard")
    sens["clean_id_val_only"] = fit_temperature(idv["logits"][split], idv["labels"][split], lo_hi)
    sens["dval_only"] = fit_temperature(dv["logits"][split], dv["labels"][split], lo_hi)
    sens["hval_only"] = fit_temperature(hv["logits"][split], hv["labels"][split], lo_hi)
    rows = []
    for tag, d in (("id_val", idv), ("val_distorted", dv), ("val_hard", hv)):
        for half, mask in (("check", ~split), ("calibration", split)):
            for name, t in (("before", 1.0), ("after", T)):
                rows.append(dict(design=design, seed=seed, set=tag, half=half, when=name, **metrics_at(d["logits"][mask], d["labels"][mask], t, hc_idx, bins)))
    it = load_logits(results, design, seed, "id_test")
    for name, t in (("before", 1.0), ("after", T)):
        rows.append(dict(design=design, seed=seed, set="id_test", half="all", when=name, **metrics_at(it["logits"], it["labels"], t, hc_idx, bins)))
    for tag, d in (("val_distorted", dv), ("val_hard", hv)):                       # per corruption family, CHECK half
        fam = families[tag]
        for f in sorted(set(fam)):
            m = (~split) & (fam == f)
            if m.sum() < 5:
                continue
            for name, t in (("before", 1.0), ("after", T)):
                rows.append(dict(design=design, seed=seed, set=f"{tag}:{f}", half="check", when=name, **metrics_at(d["logits"][m], d["labels"][m], t, hc_idx, bins)))
    return dict(design=design, seed=seed, T=T, sensitivity_T=sens, rows=rows)


def plot_reliability(results, design, seed, T, out: Path, tag="val_distorted", split=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = load_logits(results, design, seed, tag)
    mask = ~split if split is not None else np.ones(len(d["labels"]), bool)
    fig, ax = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for a, (t, name) in zip(ax, ((1.0, "before"), (T, f"after (T={T:.2f})"))):
        p = softmax(d["logits"][mask], t)
        b = reliability_bins(p, d["labels"][mask])
        a.plot([0, 1], [0, 1], "--", color="#999")
        a.bar(np.linspace(0, 1, 16)[:-1] + 1 / 30, b["accuracy"].fillna(0), width=1 / 15, color="#257de0", alpha=.8)
        a.set_title(f"{design} s{seed} {tag} {name}\nECE {ece(p, d['labels'][mask]):.3f}", fontsize=8)
        a.set_xlabel("confidence")
    ax[0].set_ylabel("accuracy")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Fit temperatures on saved logits (calibration halves only) and report.")
    ap.add_argument("--results", default="results")
    ap.add_argument("--config", default=CONFIG_PATH)
    ap.add_argument("--designs", nargs="*", help="default: every design folder that has all four logits files")
    ap.add_argument("--seeds", type=int, nargs="*", default=[42, 123, 456])
    a = ap.parse_args()
    from .logits_inventory import family_labels, validation_split
    cfg = load_config(a.config)
    res = Path(a.results)
    split, ref = validation_split(res, cfg)
    families = family_labels(res, ref)
    out = res / "calibration"
    out.mkdir(parents=True, exist_ok=True)
    designs = a.designs or sorted(p.name for p in (res / "runs").iterdir() if p.is_dir())
    rows, temps = [], []
    for d in designs:
        for s in a.seeds:
            if not all(logits_path(res, d, s, t).exists() for t in SETS):
                continue
            r = run_design(res, d, s, cfg, split, families)
            rows += r["rows"]
            temps.append(dict(design=d, seed=s, T=r["T"], **{f"T_{k}": v for k, v in r["sensitivity_T"].items()}))
            plot_reliability(res, d, s, r["T"], out / f"reliability_{d}_s{s}.png", "val_distorted", split)
            print(f"[calibrate] {d} seed {s}: T = {r['T']:.3f}  (clean-only {r['sensitivity_T']['clean_id_val_only']:.3f}, "
                  f"dval-only {r['sensitivity_T']['dval_only']:.3f}, hval-only {r['sensitivity_T']['hval_only']:.3f})")
    pd.DataFrame(rows).to_csv(out / "calibration_metrics.csv", index=False)
    pd.DataFrame(temps).to_csv(out / "temperatures.csv", index=False)
    (out / "temperatures.json").write_text(json.dumps({f"{t['design']}@{t['seed']}": t["T"] for t in temps}, indent=1))


if __name__ == "__main__":
    main()
