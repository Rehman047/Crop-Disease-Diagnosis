"""Accuracy / cost trade-offs (Phase 3): Pareto fronts over the 15 designs. Training side: never imports shifted.py.

Inputs
  * quality (ID test macro F1, high-cost recall, ECE): mean +/- std over seeds, from each design's metrics.json files
  * latency and size: ONLY from results/efficiency/benchmark.csv (one session, see benchmark.py)

Dominance, computed twice
  strict       A dominates B if A is at least as good on both axes and strictly better on one.
  noise-aware  quality differences up to `pareto.tol_f1` count as ties, so a design that is faster with the same
               accuracy (within noise) dominates, and two designs whose quality differs by less than the tolerance
               do not dominate each other on quality alone. WHY: 3-seed std on ID macro F1 is around 0.001, so a strict
               front would be drawn by differences that are noise.
The same absolute tolerance is applied to recall and ECE (in their own units).

Phase 4A additions
  * a design whose clean ID macro F1 is below `pareto.viable_f1_min` (0.9) is marked "non-viable (clean ID F1 < 0.9)" and
    left out of every front, and it never dominates anything (a model that cannot classify cannot be a trade-off);
  * two designs are called "effectively tied" only when the F1 gap is below `pareto.tol_f1` AND the latency gap is below
    `pareto.tie_latency_rel` (5 %), so a big latency difference is never hidden behind "same accuracy";
  * one more figure: ID-VALIDATION distorted macro F1 vs 1-thread CPU latency (robustness to corruptions that were
    never used for the test numbers above). It is a selection-side view: it reads validation data only.

PlantDoc is handled separately and only DESCRIPTIVELY: its own figures, no dominance, never combined with the ID
decision. Those figures are titled "reported once, NOT used for selection".

Outputs (results/efficiency/): pareto_id_*.png (4), pareto_table.csv / .md, plantdoc_*.png (3), plantdoc_table.csv.
Usage: python -m src.pareto [--smoke] [--base cfg.yaml] [--previous-results DIR]
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .benchmark import design_list
from .evaluate import _ms, load_runs
from .plan import BASE_PATH, PLAN_PATH, experiment_config, load_plan
from .quantize import EFFICIENCY_PATH, load_efficiency
from .utils import results_dir

# Categorical slots 1-4 of the reference palette, in a FIXED order per strategy (never by rank).
# Marker SHAPE repeats the strategy, so colour is never the only cue.
STRATEGY_STYLE = {"baseline": ("#257de0", "o"), "smaller backbone": ("#f47230", "s"),
                  "distillation": ("#00b894", "D"), "INT8": ("#6a4ce2", "^"), "robust training": ("#d6336c", "P")}


# ----------------------------------------------------------------------------------------------
# Dominance (pure functions: unit-tested on hand-built cases)
# ----------------------------------------------------------------------------------------------
def dominates(a: tuple, b: tuple, tol: float = 0.0) -> bool:
    """a, b = (quality, cost); higher quality and lower cost are better. tol = quality tie band (0 = strict).

    a dominates b when a is not worse on either axis (quality within tol counts as 'not worse') and clearly better
    on at least one (quality better by MORE than tol, or cost strictly lower).
    """
    (qa, ca), (qb, cb) = a, b
    not_worse = qa >= qb - tol and ca <= cb
    better = qa > qb + tol or ca < cb
    return bool(not_worse and better)


def dominators(points: list, tol: float = 0.0) -> list:
    """For each point, the list of indices of points that dominate it."""
    return [[j for j, other in enumerate(points) if j != i and dominates(other, p, tol)]
            for i, p in enumerate(points)]


def front_mask(points: list, tol: float = 0.0) -> list:
    """True for points nobody dominates."""
    return [len(d) == 0 for d in dominators(points, tol)]


# ----------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------
def collect(cfg, plan, eff, bench: pd.DataFrame) -> pd.DataFrame:
    """One row per design that has both seed runs and a benchmark row. Quality from metrics.json, cost from benchmark."""
    rows = []
    for d in design_list(plan, eff):
        runs = load_runs(cfg, d["name"])
        b = bench[bench["design"] == d["name"]]
        if not runs or b.empty:
            print(f"[WARNING] {d['name']}: {'no runs' if not runs else 'not in benchmark.csv'} - left out of the Pareto analysis")
            continue
        b = b.iloc[0]
        f1, hc, ece = (_ms([r["id_test"][k] for r in runs]) for k in ("macro_f1", "high_cost_macro_recall", "ece"))
        row = dict(design=d["name"], strategy=d["strategy"], kind=d["kind"], n_seeds=len(runs),
                   f1_mean=f1[0], f1_std=f1[1], hc_mean=hc[0], hc_std=hc[1], ece_mean=ece[0], ece_std=ece[1],
                   cpu_ms=b["cpu_ms_t1_mean"], cpu_ms_std=b["cpu_ms_t1_std"], size_mb=b["size_mb"],
                   params_m=b["params_m"])
        dv = [r["val_distorted"]["macro_f1"] for r in runs if "val_distorted" in r]
        if len(dv) == len(runs):                             # all seeds evaluated: ID-VALIDATION corrupted images
            row["dval_f1_mean"], row["dval_f1_std"] = _ms(dv)
        sh = [r["shifted_test"] for r in runs if "shifted_test" in r]
        if sh:                                               # PlantDoc numbers are carried along but never ranked
            for k, name in (("macro_f1", "sh_f1"), ("high_cost_macro_recall", "sh_hc"), ("ece", "sh_ece")):
                row[f"{name}_mean"], row[f"{name}_std"] = _ms([s[k] for s in sh])
            row["n_shifted_seeds"] = len(sh)
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------
# Table with plain-English reasons (built from the real numbers)
# ----------------------------------------------------------------------------------------------
NON_VIABLE = "non-viable (clean ID F1 < {:g})"


def explain(df: pd.DataFrame, i: int, strict_dom: list, noise_dom: list, tol: float, tie_rel: float = 0.05,
            viable_min: float = 0.9) -> str:
    r = df.iloc[i]
    if r["f1_mean"] < viable_min:
        return NON_VIABLE.format(viable_min) + f": ID F1 {r['f1_mean']:.4f}; left out of the front."
    for j in (noise_dom[i] or strict_dom[i]):                  # the dominator closest in quality, if it is effectively tied
        o = df.iloc[j]
        if abs(o["f1_mean"] - r["f1_mean"]) < tol and abs(o["cpu_ms"] - r["cpu_ms"]) / r["cpu_ms"] < tie_rel:
            return (f"Effectively tied with {o['design']}: F1 differs by {o['f1_mean'] - r['f1_mean']:+.4f} (< {tol}) and "
                    f"latency by {100 * (o['cpu_ms'] - r['cpu_ms']) / r['cpu_ms']:+.1f}% (< {100 * tie_rel:.0f}%).")
    if noise_dom[i]:                                          # dominated even when ties are allowed
        j = min(noise_dom[i], key=lambda k: df.iloc[k]["cpu_ms"])
        o = df.iloc[j]
        return (f"Dominated by {o['design']}: F1 {o['f1_mean']:.4f} vs {r['f1_mean']:.4f} "
                f"({o['f1_mean'] - r['f1_mean']:+.4f}) at {o['cpu_ms']:.1f} ms vs {r['cpu_ms']:.1f} ms "
                f"({o['cpu_ms'] / r['cpu_ms']:.2f}x the latency).")
    if strict_dom[i]:                                         # only strictly dominated: the gap is inside the tolerance
        j = min(strict_dom[i], key=lambda k: df.iloc[k]["cpu_ms"])
        o = df.iloc[j]
        return (f"Strictly dominated by {o['design']} (F1 {o['f1_mean'] - r['f1_mean']:+.4f}, "
                f"{o['cpu_ms']:.1f} ms vs {r['cpu_ms']:.1f} ms), but the F1 gap is within the {tol} noise "
                f"tolerance, so it counts as a tie when noise is allowed for.")
    faster = df[df["cpu_ms"] < r["cpu_ms"]]
    if faster.empty:
        return f"On the front: the fastest design ({r['cpu_ms']:.1f} ms, F1 {r['f1_mean']:.4f})."
    nxt = faster.sort_values("cpu_ms").iloc[-1]               # the next faster design
    return (f"On the front: every faster design loses accuracy; the next faster one, {nxt['design']} "
            f"({nxt['cpu_ms']:.1f} ms), has F1 {nxt['f1_mean']:.4f} vs {r['f1_mean']:.4f} "
            f"({nxt['f1_mean'] - r['f1_mean']:+.4f}).")


VIEWS = {  # name: (quality column, higher is better, cost column)
    "f1_latency": ("f1_mean", True, "cpu_ms"), "recall_latency": ("hc_mean", True, "cpu_ms"),
    "f1_size": ("f1_mean", True, "size_mb"), "ece_latency": ("ece_mean", False, "cpu_ms")}


def view_points(df, view):
    q, up, c = VIEWS[view]
    return [((v if up else -v), cost) for v, cost in zip(df[q], df[c])]


def viable_mask(df: pd.DataFrame, viable_min: float) -> list:
    return [bool(v >= viable_min) for v in df["f1_mean"]]


def dominators_viable(points: list, viable: list, tol: float) -> list:
    """Like `dominators`, but a non-viable design neither dominates nor is listed: its own list is empty."""
    idx = [i for i, v in enumerate(viable) if v]
    sub = dominators([points[i] for i in idx], tol)
    out = [[] for _ in points]
    for k, i in enumerate(idx):
        out[i] = [idx[j] for j in sub[k]]
    return out


def front_viable(points: list, viable: list, tol: float) -> list:
    """Front membership among the viable designs only; non-viable designs are never on a front."""
    d = dominators_viable(points, viable, tol)
    return [bool(v and not d[i]) for i, v in enumerate(viable)]


def pareto_table(df: pd.DataFrame, tol: float, viable_min: float = 0.9, tie_rel: float = 0.05) -> pd.DataFrame:
    """Primary dominance on (ID macro F1, CPU latency); the other three views add front-membership columns."""
    pts, viable = view_points(df, "f1_latency"), viable_mask(df, viable_min)
    sd, nd = dominators_viable(pts, viable, 0.0), dominators_viable(pts, viable, tol)
    out = pd.DataFrame(dict(design=df["design"], strategy=df["strategy"], f1_mean=df["f1_mean"], f1_std=df["f1_std"],
                            cpu_ms=df["cpu_ms"], size_mb=df["size_mb"], viable=viable,
                            is_on_front=[v and not x for v, x in zip(viable, sd)],
                            is_on_front_noise_aware=[v and not x for v, x in zip(viable, nd)],
                            dominated_by=[", ".join(df.iloc[j]["design"] for j in x) for x in sd],
                            dominated_by_noise_aware=[", ".join(df.iloc[j]["design"] for j in x) for x in nd]))
    if "dval_f1_mean" in df:
        out["distorted_val_f1_mean"] = df["dval_f1_mean"].values
    for v in ("recall_latency", "f1_size", "ece_latency"):
        p = view_points(df, v)
        out[f"front_{v}_strict"], out[f"front_{v}_noise_aware"] = front_viable(p, viable, 0.0), front_viable(p, viable, tol)
    out["reason"] = [explain(df, i, sd, nd, tol, tie_rel, viable_min) for i in range(len(df))]
    return out


def to_markdown(df: pd.DataFrame) -> str:
    """Plain markdown table (no extra dependency)."""
    cols = list(df.columns)
    fmt = lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------------
def short(name: str) -> str:
    return name.replace("q1_int8_", "int8 ").replace("q2_int8_", "int8 v2 ").replace("a4_", "").replace("a1_image_text_full", "fused B0").replace(
        "a0_image_only", "image only").replace("_", " ")


def scatter(df, xcol, xerr, ycol, yerr, xlabel, ylabel, title, path, strict=None, noise=None, note=None):
    """Scatter with error bars, one colour+marker per strategy, labels, and (for ID figures) the Pareto front."""
    fig, ax = plt.subplots(figsize=(12, 7.5))
    ax.grid(color="#e6e6e6", linewidth=0.6, zorder=0)
    for strat, (color, marker) in STRATEGY_STYLE.items():
        s = df[df["strategy"] == strat]
        if s.empty:
            continue
        ax.errorbar(s[xcol], s[ycol], xerr=s[xerr].fillna(0), yerr=s[yerr].fillna(0), fmt=marker, color=color,
                    ms=9, mec="white", mew=1.5, elinewidth=1, capsize=2, label=strat, zorder=3)
    for k, (_, r) in enumerate(df.iterrows()):
        dy = 8 if k % 2 == 0 else -13                          # stagger labels so neighbours do not overprint
        ax.annotate(short(r["design"]), (r[xcol], r[ycol]), textcoords="offset points", xytext=(6, dy), fontsize=7,
                    color="#333333")
    if strict is not None:
        idx = np.where(strict)[0]
        f = df.iloc[idx].sort_values(xcol)
        ax.step(f[xcol], f[ycol], where="post", color="#222222", lw=1.2, ls="--", zorder=2,
                label="strict Pareto front")
        ring = df.iloc[np.where(noise)[0]]
        ax.scatter(ring[xcol], ring[ycol], s=260, facecolors="none", edgecolors="#222222", lw=1.4, zorder=4,
                   label="on front when ties within tol are allowed")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    if note:
        fig.text(0.01, 0.01, note, fontsize=7, color="#555555")
    ax.legend(fontsize=8, loc="best", frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def id_figures(df, table, out, tol, viable_min: float = 0.9):
    """The four ID figures. 'Front' for a view is computed on that view's own axes."""
    specs = [("f1_latency", "cpu_ms", "cpu_ms_std", "f1_mean", "f1_std", "CPU latency, batch 1, 1 thread (ms)",
              "ID test macro F1", "ID macro F1 vs CPU latency"),
             ("recall_latency", "cpu_ms", "cpu_ms_std", "hc_mean", "hc_std", "CPU latency, batch 1, 1 thread (ms)",
              "ID test high-cost macro recall", "ID high-cost recall vs CPU latency"),
             ("f1_size", "size_mb", None, "f1_mean", "f1_std", "On-disk size (MB)", "ID test macro F1",
              "ID macro F1 vs model size"),
             ("ece_latency", "cpu_ms", "cpu_ms_std", "ece_mean", "ece_std", "CPU latency, batch 1, 1 thread (ms)",
              "ID test ECE (lower is better)", "ID ECE vs CPU latency")]
    for view, x, xe, y, ye, xl, yl, title in specs:
        d = df.copy()
        d["_zero"] = 0.0
        viable = viable_mask(df, viable_min)
        strict = front_viable(view_points(df, view), viable, 0.0)
        noise = front_viable(view_points(df, view), viable, tol)
        scatter(d, x, xe or "_zero", y, ye, xl, yl, f"{title} (mean +/- std over seeds; ID test set)",
                out / f"pareto_id_{view}.png", strict, noise,
                note=f"Latency and size from one benchmark session. Tie tolerance {tol}. Error bars: std over seeds (x: std over timing repeats).")


def distorted_figure(df, out, tol, viable_min: float = 0.9):
    """ID-VALIDATION distorted macro F1 vs 1-thread CPU latency. Validation data only (no test, no PlantDoc)."""
    if "dval_f1_mean" not in df or df["dval_f1_mean"].isna().all():
        print("[distorted figure] no design has distorted-validation metrics yet: skipped.")
        return
    d = df[df["dval_f1_mean"].notna()].reset_index(drop=True)
    pts = [(f, c) for f, c in zip(d["dval_f1_mean"], d["cpu_ms"])]
    viable = viable_mask(d, viable_min)
    scatter(d, "cpu_ms", "cpu_ms_std", "dval_f1_mean", "dval_f1_std", "CPU latency, batch 1, 1 thread (ms)",
            "ID-VALIDATION macro F1 on distorted images",
            "Robustness vs latency: distorted ID-validation macro F1 (mean +/- std over seeds)",
            out / "pareto_distorted_val_f1_vs_latency.png", front_viable(pts, viable, 0.0), front_viable(pts, viable, tol),
            note="Validation images, one fixed (corruption, severity 2-4) each; not test, not PlantDoc. Non-viable designs are not on the front.")


def plantdoc_figures(df, out):
    """Separate, descriptive PlantDoc figures for designs that were scored. No front, no dominance."""
    s = df[df["sh_f1_mean"].notna()] if "sh_f1_mean" in df else df.iloc[0:0]
    if s.empty:
        print("[PlantDoc figures] no design has shifted scores yet: skipped (scoring is a separate explicit step).")
        return
    s.to_csv(out / "plantdoc_table.csv", index=False)
    for key, label in (("sh_f1", "PlantDoc macro F1"), ("sh_hc", "PlantDoc high-cost macro recall"),
                       ("sh_ece", "PlantDoc ECE (lower is better)")):
        scatter(s, "cpu_ms", "cpu_ms_std", f"{key}_mean", f"{key}_std", "CPU latency, batch 1, 1 thread (ms)", label,
                f"{label} vs CPU latency: PlantDoc, reported once, NOT used for selection",
                out / f"plantdoc_{key}_vs_latency.png",
                note="Descriptive only. No design was chosen, ranked or dropped using these numbers.")


# ----------------------------------------------------------------------------------------------
def run(cfg, plan, eff) -> pd.DataFrame:
    out = results_dir(cfg) / "efficiency"
    bench_path = out / "benchmark.csv"
    if not bench_path.exists():
        raise FileNotFoundError(f"{bench_path} missing: run src.benchmark first (latency/size come only from it).")
    bench = pd.read_csv(bench_path)
    if bench["session_id"].nunique() != 1:
        raise RuntimeError("benchmark.csv mixes several sessions; latencies from different sessions are not comparable.")
    tol = eff["pareto"]["tol_f1"]
    df = collect(cfg, plan, eff, bench)
    if df.empty:
        raise RuntimeError("No design has both runs and a benchmark row.")
    viable_min, tie_rel = eff["pareto"].get("viable_f1_min", 0.9), eff["pareto"].get("tie_latency_rel", 0.05)
    table = pareto_table(df, tol, viable_min, tie_rel)
    table.to_csv(out / "pareto_table.csv", index=False)
    (out / "pareto_table.md").write_text(to_markdown(table) + "\n")
    id_figures(df, table, out, tol, viable_min)
    distorted_figure(df, out, tol, viable_min)
    plantdoc_figures(df, out)
    print(table[["design", "strategy", "f1_mean", "cpu_ms", "size_mb", "is_on_front", "is_on_front_noise_aware"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print()
    for _, r in table.iterrows():
        print(f"- {r['design']}: {r['reason']}")
    return table


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Pareto analysis of the designs (ID metrics; benchmark latency/size).")
    ap.add_argument("--efficiency", default=EFFICIENCY_PATH)
    ap.add_argument("--plan", default=PLAN_PATH)
    ap.add_argument("--base", default=BASE_PATH)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--previous-results", default=None)
    a = ap.parse_args()
    plan = load_plan(a.plan)
    cfg = experiment_config(a.base, plan, "a0_image_only", a.smoke, a.previous_results, pretrained=False)
    run(cfg, plan, load_efficiency(a.efficiency))
