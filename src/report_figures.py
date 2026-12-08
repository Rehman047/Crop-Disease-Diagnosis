"""Figures and tables for the IEEE report, generated from result files only (Phase 5). 300 dpi, 3.5 in (one column) or 7.16 in (two columns) wide,
text at least 8 pt at final size, no figure title (the caption goes in the report), and the source table as a CSV next to each figure.

    python -m src.report_figures --results results --out results/report_assets   (docs/figures/ is the tracked copy: --out docs/figures)

Each output is listed in FIGURE_INDEX.md with its source file and the sentence it supports. A missing source gives a printed 'skipped' line,
never an invented figure. Field figures need results/field_report/. Never imports shifted.py.
"""
import argparse
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from .facts import NOT_YET, f3, frozen_field_plan, frozen_plan, md_table, pm, read_csv, read_json
from .model_card import rounds_section

W, WW, DPI = 3.5, 7.16, 300
COL = ["#4c78a8", "#e45756", "#54a24b", "#f58518", "#72b7b2", "#b279a2"]
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.grid": True, "grid.alpha": 0.3})
MIN_PT = 8


class Index:
    def __init__(self, out: Path):
        self.out, self.rows = out, []

    def add(self, file, source, sentence, table=None):
        """sentence = a factual caption built from the data; table = the DataFrame behind the figure (saved as <file stem>.csv)."""
        if table is not None:
            table.to_csv(self.out / (Path(file).stem + ".csv"), index=False)
        self.rows.append([f"`{file}`", source, sentence])

    def skip(self, what, why):
        print(f"[skipped] {what}: {why}")
        self.rows.append([what, "-", f"SKIPPED: {why}"])


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def short(name, n=22):
    return name.replace("_", " ")[:n]


def pareto(res, out, ix):
    t = read_csv(res, "efficiency/pareto_table.csv")
    if t is None:
        return ix.skip("pareto figures", "results/efficiency/pareto_table.csv missing")
    for key, ycol, name in (("main", "distorted_val_f1_mean", "pareto_distorted_val_f1_vs_latency.png"), ("secondary", "f1_mean", "pareto_clean_id_f1_vs_latency.png")):
        if ycol not in t or t[ycol].isna().all():
            ix.skip(name, f"column {ycol} missing")
            continue
        d = t[t[ycol].notna()].reset_index(drop=True)
        fig, ax = plt.subplots(figsize=(W, 3.0))
        ax.scatter(d["cpu_ms"], d[ycol], c=[COL[1] if f else COL[0] for f in d["is_on_front"]], s=18, zorder=3)
        d["label"] = np.arange(1, len(d) + 1)
        for r in d.itertuples():                                      # points carry a number; the number-to-design key is the CSV next to the figure
            ax.annotate(str(r.label), (r.cpu_ms, getattr(r, ycol)), fontsize=MIN_PT, xytext=(3, 2), textcoords="offset points")
        ax.set(xlabel="CPU latency, 1 thread, batch 1 (ms)", ylabel="macro F1")
        save(fig, out / name)
        best = d.loc[d[ycol].idxmax()]
        what = "distorted validation images" if key == "main" else "the clean ID test set"
        ix.add(name, "results/efficiency/pareto_table.csv", f"Macro F1 on {what} against CPU latency for {len(d)} designs; {int(d['is_on_front'].sum())} are on the front (red); "
               f"the highest is {best['design']} at {best[ycol]:.3f} and {best['cpu_ms']:.1f} ms. Point numbers are keyed to designs in the CSV.", d[[c for c in ("label", "design", "strategy", "cpu_ms", ycol, "size_mb", "is_on_front") if c in d]])


def reliability(res, out, ix, designs, seed=42, tag="val_distorted"):
    from .calibrate import load_logits, reliability_bins, softmax
    temps = read_json(res, "calibration/temperatures.json")
    shown = [d for d in designs if temps and f"{d}@{seed}" in temps and (Path(res) / "runs" / d / f"seed_{seed}" / f"logits_{tag}.npz").exists()][:3]
    if not shown:
        return ix.skip("reliability diagrams", "saved logits or temperatures missing")
    fig, ax = plt.subplots(2, len(shown), figsize=(WW, 4.4), squeeze=False)
    tab = []
    for j, d in enumerate(shown):
        z = load_logits(res, d, seed, tag)
        for i, (T, lab) in enumerate(((1.0, "before T"), (temps[f"{d}@{seed}"], "after T"))):
            b = reliability_bins(softmax(z["logits"], T), z["labels"])
            b = b[b["n"] > 0]
            ax[i, j].plot([0, 1], [0, 1], "k--", lw=0.8)
            ax[i, j].plot(b["confidence"], b["accuracy"], "o-", ms=3, color=COL[i])
            ax[i, j].text(0.30, 0.06, f"{short(d, 18)}, {lab}", fontsize=MIN_PT, transform=ax[i, j].transAxes)
            ax[i, j].set_xlim(0, 1), ax[i, j].set_ylim(0, 1)
            tab += [dict(design=d, seed=seed, when=lab, T=T, confidence=r.confidence, accuracy=r.accuracy, n=r.n) for r in b.itertuples()]
    fig.supxlabel("confidence", fontsize=MIN_PT), fig.supylabel("accuracy", fontsize=MIN_PT)
    save(fig, out / "reliability_before_after.png")
    ix.add("reliability_before_after.png", f"results/runs/<design>/seed_{seed}/logits_{tag}.npz + results/calibration/temperatures.json",
           f"Reliability of {len(shown)} designs on the distorted validation images, before and after temperature scaling (T = " + ", ".join(f"{temps[f'{d}@{seed}']:.2f}" for d in shown) + ").", pd.DataFrame(tab))


def stress(res, out, ix):
    d = read_csv(res, "stress/image_stress_seen_vs_heldout.csv")
    if d is None:
        return ix.skip("stress curves", "results/stress/image_stress_seen_vs_heldout.csv missing")
    fig, ax = plt.subplots(figsize=(W, 3.2))
    tab = []
    for k, (des, g) in enumerate(d.groupby("design")):
        for st, ls in (("seen", "-"), ("held-out", "--")):
            h = g[g["status"] == st].groupby("severity")["macro_f1_after"].mean()
            ax.plot(h.index, h.values, ls, marker="o", ms=3, color=COL[k % len(COL)], label=f"{short(des, 12)} {st}")
            tab += [dict(design=des, status=st, severity=sv, macro_f1_after=v) for sv, v in h.items()]
    ax.set(xlabel="corruption severity", ylabel="macro F1 (after T)")
    ax.legend(ncol=1, fontsize=MIN_PT, loc="lower left")
    save(fig, out / "stress_curves_seen_vs_heldout.png")
    t = pd.DataFrame(tab)
    mx = t["severity"].max()
    at = t[t["severity"] == mx].groupby("status")["macro_f1_after"].mean()
    ix.add("stress_curves_seen_vs_heldout.png", "results/stress/image_stress_seen_vs_heldout.csv",
           "Macro F1 against corruption severity, averaged over corruption types; at severity " + f"{mx} the mean is " + " and ".join(f"{v:.3f} for {k} types" for k, v in at.items()) + ".", t)


def risk_coverage(res, out, ix):
    d = read_csv(res, "selective/risk_coverage.csv")
    if d is None:
        return ix.skip("risk-coverage curves", "results/selective/risk_coverage.csv missing")
    fig, ax = plt.subplots(figsize=(W, 3.2))
    tab = []
    shown = d[d["set"] == "val_distorted"] if (d["set"] == "val_distorted").any() else d      # the distorted set is where the curves differ
    for k, ((c, s), g) in enumerate(shown[shown["replicate"] == 0].groupby(["candidate", "set"])):
        ax.plot(g["coverage"], g["risk"], marker=".", ms=3, color=COL[k % len(COL)], label=short(c, 16))
        tab.append(g[["candidate", "set", "coverage", "risk"]])
    ax.set(xlabel="coverage (share of images answered)", ylabel="risk (error rate on answered)")
    ax.legend(fontsize=MIN_PT)
    save(fig, out / "risk_coverage.png")
    t = pd.concat(tab)
    hi = t[t["coverage"] == t["coverage"].max()].iloc[0]
    ix.add("risk_coverage.png", "results/selective/risk_coverage.csv",
           f"Error rate on answered distorted-validation images against coverage (replicate 0) for {t['candidate'].nunique()} designs; at full coverage the error rate of {hi['candidate']} is {hi['risk']:.3f}.", t)


def shortcut(res, out, ix):
    d = read_csv(res, "shortcut/shortcut.csv")
    if d is None:
        return ix.skip("shortcut bar chart", "results/shortcut/shortcut.csv missing")
    g = d.groupby(["condition", "design"])["macro_f1_after"].mean().unstack("design")
    fig, ax = plt.subplots(figsize=(W, 3.2))
    g.plot.bar(ax=ax, width=0.8, color=COL[:g.shape[1]], rot=30)
    ax.set_xticklabels([short(str(t.get_text()), 14) for t in ax.get_xticklabels()], ha="right")
    ax.set(xlabel="", ylabel="macro F1 (after T)")
    ax.legend([short(c, 14) for c in g.columns], fontsize=MIN_PT)
    save(fig, out / "shortcut_checks.png")
    worst = g.stack().idxmin()
    ix.add("shortcut_checks.png", "results/shortcut/shortcut.csv", f"Macro F1 after temperature for {g.shape[1]} designs under {g.shape[0]} shortcut conditions; the lowest is {g.stack().min():.3f} ({worst[1]}, {worst[0]}).", g.reset_index())


def gradcam(res, out, ix):
    src = sorted((Path(res) / "explain").glob("gradcam_grid_*.png")) if (Path(res) / "explain").exists() else []
    if not src:
        return ix.skip("Grad-CAM grid", "results/explain/gradcam_grid_*.png missing")
    im = Image.open(src[0])
    im.crop((0, 50, im.width, im.height)).save(out / "gradcam_grid.png", dpi=(DPI, DPI))      # drop the title strip (the caption says it)
    lm = read_csv(res, "explain/leaf_mass.csv")
    extra = "; leaf-mass share: " + ", ".join(f"{r.design} {r.leaf_mass_mean:.3f}" for r in lm.itertuples()) if lm is not None else ""
    ix.add("gradcam_grid.png", f"results/explain/{src[0].name}", f"Grad-CAM overlays for correct, wrong, damaged and near-OOD images of one design{extra}. EXCEPTION: the panel labels are drawn inside the saved image at a size below 8 pt; they can only be redrawn by running src.explain again on the images.", lm)


def tables(res, out, ix):
    ood = read_csv(res, "ood/ood_metrics.csv")
    if ood is None:
        ix.skip("OOD AUROC table", "results/ood/ood_metrics.csv missing")
    else:
        g = ood[ood["auroc"].notna()].groupby(["design", "set", "score"])["auroc"].mean().unstack("score")
        rows = [[d, s] + [f3(v) for v in r.values] for (d, s), r in g.iterrows()]
        write_table(out, "ood_auroc", ["Design", "OOD set"] + list(g.columns), rows)
        ix.add("ood_auroc.md / .tex", "results/ood/ood_metrics.csv", f"AUROC of in-distribution against OOD images for {g.shape[1]} confidence scores; the highest is {np.nanmax(g.values):.3f} and the lowest {np.nanmin(g.values):.3f}.")
        g.reset_index().to_csv(out / "ood_auroc.csv", index=False)
    found = False
    for f in sorted(Path(res).glob("ablation_A*.csv")):
        d = pd.read_csv(f)
        grp = f.stem.replace("ablation_", "")
        rows = [[r["variant"], int(r["n_seeds"]), f"{r['id_macro_f1_mean']:.3f} +/- {r['id_macro_f1_std']:.3f}", f"{r['id_high_cost_recall_mean']:.3f} +/- {r['id_high_cost_recall_std']:.3f}",
                 f"{r['id_ece_mean']:.3f} +/- {r['id_ece_std']:.3f}"] for _, r in d.iterrows()]
        write_table(out, f"ablation_{grp}", ["Variant", "Seeds", "ID macro F1", "ID high-cost recall", "ID ECE"], rows)
        ix.add(f"ablation_{grp}.md / .tex", f"results/{f.name}", f"Controlled ablation {grp}: {len(d)} variants, ID macro F1 from {d['id_macro_f1_mean'].min():.3f} to {d['id_macro_f1_mean'].max():.3f} (mean over {int(d['n_seeds'].max())} seeds).")
        d.to_csv(out / f"ablation_{grp}.csv", index=False)
        found = True
    if not found:
        ix.skip("ablation tables", "no results/ablation_A*.csv")
    write_table(out, "rounds_summary", None, None, raw_md=rounds_section(res, frozen_plan(), frozen_field_plan()))
    ix.add("rounds_summary.md / .tex", "results/runs/*/metrics.json, results/hc_adjust/hc_adjust_report.csv, results/field_report/*", "Round one against the A5 designs and the field-adapted extension (field macro F1 is 'not yet scored' where no file exists).")
    import re
    rows = [[c.strip() for c in l.strip("|").split(" | ")] for l in rounds_section(res, frozen_plan(), frozen_field_plan()).splitlines() if l.startswith("|") and not l.startswith("|---")]
    if rows:
        pd.DataFrame(rows[1:], columns=rows[0]).to_csv(out / "rounds_summary.csv", index=False)


def write_table(out: Path, name: str, headers, rows, raw_md: str = None):
    md = raw_md if raw_md is not None else md_table(headers, rows)
    (out / f"{name}.md").write_text(md)
    lines = [l for l in md.strip().splitlines() if not l.startswith("|---")]
    cells = [[c.strip().replace("_", r"\_").replace("%", r"\%").replace("+/-", r"$\pm$") for c in l.strip("|").split(" | ")] for l in lines]
    if not cells:
        return
    tex = ["\\begin{tabular}{" + "l" * len(cells[0]) + "}", "\\hline", " & ".join(cells[0]) + " \\\\ \\hline"]
    tex += [" & ".join(c) + " \\\\" for c in cells[1:]] + ["\\hline", "\\end{tabular}"]
    (out / f"{name}.tex").write_text("\n".join(tex) + "\n")


def field_figures(res, out, ix):
    t, e = read_csv(res, "field_report/targets.csv"), read_csv(res, "field_report/targets_extension.csv")
    if t is None and e is None:
        return ix.skip("field figures", f"results/field_report/ does not exist yet ({NOT_YET})")
    rows = [(r["name"], "lab-only", r["shifted_macro_f1"], r["high_cost_recall"]) for _, r in t.iterrows()] if t is not None else []
    rows += [(r["name"], r["group"], r["macro_f1"], r["high_cost_recall"]) for _, r in e.iterrows() if r["group"] == "field-adapted"] if e is not None else []
    if not rows:
        return ix.skip("field figures", "no scored rows")
    fig, ax = plt.subplots(figsize=(W, 3.4))
    x = np.arange(len(rows))
    ax.bar(x - 0.2, [r[2] for r in rows], 0.4, label="macro F1", color=COL[0])
    ax.bar(x + 0.2, [r[3] for r in rows], 0.4, label="high-cost recall", color=COL[1])
    ax.set_xticks(x), ax.set_xticklabels([f"{r[0].replace('_', ' ')[:20]} ({'FA' if r[1] == 'field-adapted' else 'lab'})" for r in rows], rotation=60, ha="right", fontsize=MIN_PT)
    ax.set_ylim(0, 1), ax.legend(fontsize=MIN_PT)
    save(fig, out / "field_results.png")
    tab = pd.DataFrame(rows, columns=["design", "group", "macro_f1", "high_cost_recall"])
    fa = tab[tab["group"] == "field-adapted"]
    cap = f"Field macro F1 and high-cost recall of {int((tab['group'] == 'lab-only').sum())} lab-only designs (full PlantDoc set) and the field-adapted extension (FA, held-out slice)"
    cap += f"; best lab-only macro F1 {tab[tab['group'] == 'lab-only']['macro_f1'].max():.3f}" + (f", field-adapted {fa['macro_f1'].iloc[0]:.3f}." if len(fa) else ".")
    ix.add("field_results.png", "results/field_report/targets.csv, targets_extension.csv", cap, tab)


def main():
    ap = argparse.ArgumentParser(description="Generate report figures and tables from result files.")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/report_assets")
    a = ap.parse_args()
    res, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fp = frozen_plan()
    ix = Index(out)
    pareto(res, out, ix)
    reliability(res, out, ix, (fp["final"]["members"] + ["a0_image_only"]) if fp else ["a0_image_only", "a1_image_text_full", "r2_bgmix_fused"])
    stress(res, out, ix), risk_coverage(res, out, ix), shortcut(res, out, ix), gradcam(res, out, ix), tables(res, out, ix), field_figures(res, out, ix)
    (out / "FIGURE_INDEX.md").write_text("# Figure index\n\nAll files are generated by `python -m src.report_figures` from the listed result files.\n\n" + md_table(["File", "Source", "Supports"], ix.rows))
    print(f"wrote {len(ix.rows)} index rows to {out / 'FIGURE_INDEX.md'}")


if __name__ == "__main__":
    main()
