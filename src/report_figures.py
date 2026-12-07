"""Figures and tables for the IEEE report, generated from result files only (Phase 5). 300 dpi, single-column width (3.5 in).

    python -m src.report_figures --results results --out results/report_assets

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

W, DPI = 3.5, 300
COL = ["#4c78a8", "#e45756", "#54a24b", "#f58518", "#72b7b2", "#b279a2"]
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "legend.fontsize": 6, "xtick.labelsize": 6, "ytick.labelsize": 6, "axes.grid": True, "grid.alpha": 0.3})


class Index:
    def __init__(self, out: Path):
        self.out, self.rows = out, []

    def add(self, file, source, sentence):
        self.rows.append([f"`{file}`", source, sentence])

    def skip(self, what, why):
        print(f"[skipped] {what}: {why}")
        self.rows.append([what, "-", f"SKIPPED: {why}"])


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def pareto(res, out, ix):
    t = read_csv(res, "efficiency/pareto_table.csv")
    if t is None:
        return ix.skip("pareto figures", "results/efficiency/pareto_table.csv missing")
    for key, ycol, name, sent in (("main", "distorted_val_f1_mean", "pareto_distorted_val_f1_vs_latency.png", "Robustness-aware trade-off: macro F1 on distorted validation images against CPU latency."),
                                  ("secondary", "f1_mean", "pareto_clean_id_f1_vs_latency.png", "Clean-ID trade-off: macro F1 on the ID test set against CPU latency.")):
        if ycol not in t or t[ycol].isna().all():
            ix.skip(name, f"column {ycol} missing")
            continue
        d = t[t[ycol].notna()]
        fig, ax = plt.subplots(figsize=(W, 2.6))
        ax.scatter(d["cpu_ms"], d[ycol], c=[COL[1] if f else COL[0] for f in d["is_on_front"]], s=14, zorder=3)
        for r in d.itertuples():
            ax.annotate(r.design.replace("_", " ")[:18], (r.cpu_ms, getattr(r, ycol)), fontsize=4.5, xytext=(2, 2), textcoords="offset points")
        ax.set(xlabel="CPU latency, 1 thread, batch 1 (ms)", ylabel="macro F1")
        ax.set_title(("distorted validation" if key == "main" else "clean ID test") + " (red = on the front)")
        save(fig, out / name)
        ix.add(name, "results/efficiency/pareto_table.csv", sent)


def reliability(res, out, ix, designs, seed=42, tag="val_distorted"):
    from .calibrate import load_logits, reliability_bins, softmax
    temps = read_json(res, "calibration/temperatures.json")
    shown = [d for d in designs if temps and f"{d}@{seed}" in temps and (Path(res) / "runs" / d / f"seed_{seed}" / f"logits_{tag}.npz").exists()][:3]
    if not shown:
        return ix.skip("reliability diagrams", "saved logits or temperatures missing")
    fig, ax = plt.subplots(2, len(shown), figsize=(W, 2.4), squeeze=False)
    for j, d in enumerate(shown):
        z = load_logits(res, d, seed, tag)
        for i, (T, lab) in enumerate(((1.0, "before T"), (temps[f"{d}@{seed}"], "after T"))):
            b = reliability_bins(softmax(z["logits"], T), z["labels"])
            b = b[b["n"] > 0]
            ax[i, j].plot([0, 1], [0, 1], "k--", lw=0.6)
            ax[i, j].plot(b["confidence"], b["accuracy"], "o-", ms=2, color=COL[i])
            ax[i, j].set_title(f"{d.replace('_', ' ')[:16]} {lab}", fontsize=5.5)
            ax[i, j].set_xlim(0, 1), ax[i, j].set_ylim(0, 1)
    fig.supxlabel("confidence", fontsize=6), fig.supylabel("accuracy", fontsize=6)
    save(fig, out / "reliability_before_after.png")
    ix.add("reliability_before_after.png", f"results/runs/<design>/seed_{seed}/logits_{tag}.npz + results/calibration/temperatures.json", "Temperature scaling pulls the reliability curve toward the diagonal on distorted validation images.")


def stress(res, out, ix):
    d = read_csv(res, "stress/image_stress_seen_vs_heldout.csv")
    if d is None:
        return ix.skip("stress curves", "results/stress/image_stress_seen_vs_heldout.csv missing")
    fig, ax = plt.subplots(figsize=(W, 2.5))
    for k, (des, g) in enumerate(d.groupby("design")):
        for st, ls in (("seen", "-"), ("held-out", "--")):
            h = g[g["status"] == st].groupby("severity")["macro_f1_after"].mean()
            ax.plot(h.index, h.values, ls, marker="o", ms=2, color=COL[k % len(COL)], label=f"{des.replace('_', ' ')[:16]} {st}")
    ax.set(xlabel="corruption severity", ylabel="macro F1 (after T)")
    ax.legend(ncol=2, fontsize=4.5)
    save(fig, out / "stress_curves_seen_vs_heldout.png")
    ix.add("stress_curves_seen_vs_heldout.png", "results/stress/image_stress_seen_vs_heldout.csv", "Held-out corruption types hurt more than the seen ones, and the gap grows with severity.")


def risk_coverage(res, out, ix):
    d = read_csv(res, "selective/risk_coverage.csv")
    if d is None:
        return ix.skip("risk-coverage curves", "results/selective/risk_coverage.csv missing")
    fig, ax = plt.subplots(figsize=(W, 2.5))
    for k, ((c, s), g) in enumerate(d[d["replicate"] == 0].groupby(["candidate", "set"])):
        ax.plot(g["coverage"], g["risk"], marker=".", ms=2, color=COL[k % len(COL)], label=f"{c.replace('_', ' ')[:14]} {s}")
    ax.set(xlabel="coverage (share of images answered)", ylabel="risk (error rate on answered)")
    ax.legend(fontsize=4.5)
    save(fig, out / "risk_coverage.png")
    ix.add("risk_coverage.png", "results/selective/risk_coverage.csv", "Answering fewer images lowers the error rate on the images that are answered.")


def shortcut(res, out, ix):
    d = read_csv(res, "shortcut/shortcut.csv")
    if d is None:
        return ix.skip("shortcut bar chart", "results/shortcut/shortcut.csv missing")
    g = d.groupby(["condition", "design"])["macro_f1_after"].mean().unstack("design")
    fig, ax = plt.subplots(figsize=(W, 2.5))
    g.plot.bar(ax=ax, width=0.8, color=COL[:g.shape[1]], rot=30)
    ax.set(xlabel="", ylabel="macro F1 (after T)")
    ax.legend(fontsize=4.5)
    save(fig, out / "shortcut_checks.png")
    ix.add("shortcut_checks.png", "results/shortcut/shortcut.csv", "Removing the background, colour or leaf shows which cue each design depends on.")


def gradcam(res, out, ix):
    src = sorted((Path(res) / "explain").glob("gradcam_grid_*.png")) if (Path(res) / "explain").exists() else []
    if not src:
        return ix.skip("Grad-CAM grid", "results/explain/gradcam_grid_*.png missing")
    Image.open(src[0]).save(out / "gradcam_grid.png", dpi=(DPI, DPI))
    ix.add("gradcam_grid.png", f"results/explain/{src[0].name}", "Grad-CAM overlays for correct, wrong, damaged and near-OOD images; a map shows where the model looked, not why.")


def tables(res, out, ix):
    ood = read_csv(res, "ood/ood_metrics.csv")
    if ood is None:
        ix.skip("OOD AUROC table", "results/ood/ood_metrics.csv missing")
    else:
        g = ood[ood["auroc"].notna()].groupby(["design", "set", "score"])["auroc"].mean().unstack("score")
        rows = [[d, s] + [f3(v) for v in r.values] for (d, s), r in g.iterrows()]
        write_table(out, "ood_auroc", ["Design", "OOD set"] + list(g.columns), rows)
        ix.add("ood_auroc.md / .tex", "results/ood/ood_metrics.csv", "AUROC of in-distribution against OOD images for each confidence score.")
    found = False
    for f in sorted(Path(res).glob("ablation_A*.csv")):
        d = pd.read_csv(f)
        grp = f.stem.replace("ablation_", "")
        rows = [[r["variant"], int(r["n_seeds"]), f"{r['id_macro_f1_mean']:.3f} +/- {r['id_macro_f1_std']:.3f}", f"{r['id_high_cost_recall_mean']:.3f} +/- {r['id_high_cost_recall_std']:.3f}",
                 f"{r['id_ece_mean']:.3f} +/- {r['id_ece_std']:.3f}"] for _, r in d.iterrows()]
        write_table(out, f"ablation_{grp}", ["Variant", "Seeds", "ID macro F1", "ID high-cost recall", "ID ECE"], rows)
        ix.add(f"ablation_{grp}.md / .tex", f"results/{f.name}", f"Controlled ablation {grp}: one factor changes, mean +/- std over seeds.")
        found = True
    if not found:
        ix.skip("ablation tables", "no results/ablation_A*.csv")
    write_table(out, "rounds_summary", None, None, raw_md=rounds_section(res, frozen_plan(), frozen_field_plan()))
    ix.add("rounds_summary.md / .tex", "results/runs/*/metrics.json, results/hc_adjust/hc_adjust_report.csv, results/field_report/*", "Round one against the A5 designs and the field-adapted extension.")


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
    fig, ax = plt.subplots(figsize=(W, 2.6))
    x = np.arange(len(rows))
    ax.bar(x - 0.2, [r[2] for r in rows], 0.4, label="macro F1", color=COL[0])
    ax.bar(x + 0.2, [r[3] for r in rows], 0.4, label="high-cost recall", color=COL[1])
    ax.set_xticks(x), ax.set_xticklabels([f"{r[0].replace('_', ' ')[:14]}\n({r[1]})" for r in rows], rotation=30, fontsize=4.5)
    ax.legend()
    save(fig, out / "field_results.png")
    ix.add("field_results.png", "results/field_report/targets.csv, targets_extension.csv", "Field macro F1 and high-cost recall of the lab-only designs and of the field-adapted extension (labelled).")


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
