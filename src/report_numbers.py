"""docs/REPORT_NUMBERS.md: every number the written report needs, in one file, with the source file beside each table (Phase 5).

    python -m src.report_numbers --results results --out docs/REPORT_NUMBERS.md

Everything is read from files in results/ or from the frozen plans by code; nothing is typed by hand and nothing is re-computed except plain means over seeds or
replicates that are written next to the table ("mean of ..."). A missing file or column prints 'not available' with the file name. Never imports shifted.py.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .facts import frozen_field_plan, frozen_plan, read_csv, read_json
from .findings import findings_md

NA = "not available"


def fmt(x):
    if isinstance(x, (float, np.floating)):
        return "" if np.isnan(x) else f"{x:.3f}"
    return str(x)


def table(df: pd.DataFrame, cols=None, rename=None) -> str:
    d = df[[c for c in cols if c in df.columns]] if cols else df
    if rename:
        d = d.rename(columns=rename)
    head = "| " + " | ".join(str(c) for c in d.columns) + " |\n|" + "---|" * len(d.columns) + "\n"
    return head + "\n".join("| " + " | ".join(fmt(v).replace("|", "/").replace("\n", " ") for v in r) + " |" for r in d.itertuples(index=False)) + "\n"


class Doc:
    def __init__(self, res):
        self.res, self.parts, self.missing = Path(res), [], []

    def h(self, text, level=2):
        self.parts.append("\n" + "#" * level + " " + text + "\n")

    def p(self, text):
        self.parts.append(text + "\n")

    def csv(self, rel):
        d = read_csv(self.res, rel)
        if d is None:
            self.na(f"results/{rel}")
        return d

    def json(self, rel):
        d = read_json(self.res, rel)
        if d is None:
            self.na(f"results/{rel}")
        return d

    def na(self, what):
        self.missing.append(what)
        self.parts.append(f"{NA}: {what} does not exist.\n")

    def tab(self, source, df, cols=None, rename=None, note=""):
        self.parts.append(f"Source: `{source}`" + (f" ({note})" if note else "") + "\n\n" + table(df, cols, rename))


def mean_over(df, by, cols):
    return df.groupby(by, sort=False)[[c for c in cols if c in df.columns]].mean().reset_index()


# ------------------------------------------------------------------------------------------------------------------ sections
def data_and_splits(d: Doc):
    d.h("1. Data and splits")
    meta = d.json("splits/meta.json")
    if meta:
        sizes = {s: len(read_csv(d.res, f"splits/{s}.csv")) for s in ("train", "val", "test") if (d.res / f"splits/{s}.csv").exists()}
        rows = [["images after cleaning", meta.get("n_images")], ["classes", len(meta.get("classes", []))], ["split seed", meta.get("split_seed")],
                ["ratios train / val / test", " / ".join(str(v) for v in meta.get("ratios", {}).values())], ["near-duplicate distance (pHash, max)", meta.get("phash_max_distance")]]
        rows += [[f"{k} images", v] for k, v in sizes.items()]
        d.tab("results/splits/meta.json; results/splits/{train,val,test}.csv (row counts)", pd.DataFrame(rows, columns=["item", "value"]))
        d.p("Classes: " + ", ".join(meta.get("classes", [])))
    cal = d.csv("splits/calibration_split.csv")
    if cal is not None:
        d.tab("results/splits/calibration_split.csv (row counts per half)", cal["half"].value_counts().rename_axis("half").reset_index(name="images"))
    dup = d.json("duplicate_report.json")
    if dup:
        d.tab("results/duplicate_report.json", pd.DataFrame(list(dup.items()), columns=["item", "value"]))
    dr = d.csv("class_dropped.csv")
    if dr is not None:
        d.p(f"Classes dropped because only one dataset has them ({len(dr)} rows; source `results/class_dropped.csv`):\n")
        d.tab("results/class_dropped.csv", dr)
    fs = d.csv("field_split.csv")
    if fs is not None:
        g = fs.groupby("slice").agg(images=("image_id", "count"), clusters=("cluster_id", "nunique")).reset_index()
        d.tab("results/field_split.csv (field-adapted extension: PlantDoc slices; test slice is held out)", g)
    hdr = d.res / "field_report" / "EXTENSION_HEADER.txt"
    if hdr.exists():
        d.p("Field report header (`results/field_report/EXTENSION_HEADER.txt`):\n\n> " + hdr.read_text().strip().replace("\n", "\n> ") + "\n")


def baselines_and_ablations(d: Doc):
    d.h("2. Baselines and ablations (Phases 2 and 3), including round-one field numbers")
    d.p("The three `shifted_*` columns are the round-one scores on the PlantDoc field set (before temperature), mean over the seeds, copied from the ablation files.")
    cols = ["variant", "n_seeds", "id_macro_f1_mean", "id_macro_f1_std", "id_high_cost_recall_mean", "id_ece_mean", "params_m", "cpu_latency_ms_mean", "delta_id_macro_f1_vs_control", "verdict_id",
            "shifted_macro_f1_mean", "shifted_macro_f1_std", "shifted_high_cost_recall_mean", "shifted_ece_mean"]
    for f in sorted(d.res.glob("ablation_*.csv")):
        d.h(f.stem.replace("ablation_", "Ablation group "), 3)
        d.tab(f"results/{f.name}", pd.read_csv(f), cols)
    if not list(d.res.glob("ablation_*.csv")):
        d.na("results/ablation_*.csv")


def a5(d: Doc):
    d.h("3. A5 robust training and distorted-validation results")
    rows = []
    for des in ("a0_image_only", "a1_image_text_full", "r1a_photometric_image", "r1b_bgmix_image", "r2_bgmix_fused"):
        r = {"design": des}
        for split, key, name in (("id_test", "macro_f1", "ID-test macro F1"), ("val_distorted", "macro_f1", "distorted-val macro F1"), ("shifted_test", "macro_f1", "field macro F1 (before T)")):
            vals = [json.loads(f.read_text()).get(split, {}).get(key) for f in sorted((d.res / "runs" / des).glob("seed_*/metrics.json"))]
            vals = [v for v in vals if v is not None]
            r[name] = f"{np.mean(vals):.3f} +/- {np.std(vals, ddof=1) if len(vals) > 1 else 0:.3f} (n={len(vals)})" if vals else NA
        rows.append(r)
    d.tab("results/runs/<design>/seed_*/metrics.json", pd.DataFrame(rows), note="mean +/- std over seeds")
    d.p("The ablation groups A5a and A5b (section 2) hold the controlled comparison of the A5 designs.")


def int8(d: Doc):
    d.h("4. INT8 results (passed, repaired, failed, not scored)")
    q = d.json("efficiency/quantize_fix_report.json")
    rows = []
    if q:
        for src, v in q.items():
            if "skipped" in v:
                rows.append(dict(source=src, outcome="not repaired (skipped)", detail=str(v["skipped"])))
                continue
            lad = v["ladder"]
            ch = lad.get("chosen")
            tried = lad["tried"]
            last = tried[-1] if tried else {}
            rows.append(dict(source=src, outcome=("repaired" if ch else "failed (no level passed)"), detail=(f"chosen {ch['name']}; " if ch else "") +
                             f"levels tried {len(tried)}; best val gap {min(t['val_gap'] for t in tried):.3f}; fp32 val F1 {lad['fp32_val_f1']:.3f}"))
        d.tab("results/efficiency/quantize_fix_report.json", pd.DataFrame(rows))
    iv = d.csv("efficiency/int8_vs_fp32.csv")
    if iv is not None:
        d.tab("results/efficiency/int8_vs_fp32.csv", mean_over(iv, "source", ["delta_macro_f1", "delta_high_cost_macro_recall", "delta_ece", "size_ratio", "latency_ratio"]),
              note="mean over seeds; INT8 minus FP32, round-one (q1) copies")
    pt = d.csv("efficiency/pareto_table.csv")
    if pt is not None:
        x = pt[pt["strategy"] == "INT8"].copy()
        x["status"] = [("passed" if v else "failed") if n.startswith("q1_") else ("repaired" if v else "repaired copy still not viable") for n, v in zip(x["design"], x["viable"])]
        d.tab("results/efficiency/pareto_table.csv", x, ["design", "status", "f1_mean", "f1_std", "cpu_ms", "size_mb", "viable", "reason"],
              note="status: q1_ = first INT8 copy, passed if clean ID F1 >= 0.9 (column viable); q2_ = repaired copy (see the ladder table above)")
    ns = d.csv("not_scored.csv")
    if ns is not None:
        d.p("Not scored on the field set:\n")
        d.tab("results/not_scored.csv", ns)


def calibration(d: Doc):
    d.h("5. Calibration (temperatures and ECE before and after, lab and hard validation)")
    t = d.csv("calibration/temperatures.csv")
    if t is not None:
        d.tab("results/calibration/temperatures.csv", mean_over(t, "design", ["T", "T_clean_id_val_only", "T_dval_only", "T_hval_only"]), note="mean over seeds")
    c = d.csv("calibration/calibration_metrics.csv")
    if c is not None:
        g = c.groupby(["design", "set", "half", "when"])["ece"].mean().unstack("when").reset_index()
        g = g.rename(columns={"before": "ECE before T", "after": "ECE after T"})
        d.tab("results/calibration/calibration_metrics.csv", g, note="mean over seeds; sets are the validation sets named in the file")


def selective(d: Doc, fp):
    d.h("6. Selective prediction (frozen tau, coverage, accuracy on answered)")
    s = d.csv("selective/selective_metrics.csv")
    if s is not None:
        m = s[(s["score"] == "max_softmax")]
        g = m.groupby(["candidate", "set", "rule"])[["tau", "coverage", "selective_accuracy", "strict_high_cost_recall", "silent_miss_rate_high_cost", "aurc", "ece_all"]].mean().reset_index()
        d.tab("results/selective/selective_metrics.csv", g, note="max-softmax score; mean over replicates; tau is the mean of the per-replicate thresholds")
    if fp:
        rows = [dict(key=k, tau=v["tau"]) for k, v in fp["thresholds_tau"].items() if k.endswith("#max_softmax")]
        d.tab("configs/frozen_final.yaml (thresholds_tau)", pd.DataFrame(rows), note="the frozen thresholds that the demo uses")
    else:
        d.na("configs/frozen_final.yaml")


def ensembles(d: Doc):
    d.h("7. Ensembles and flip (parameters, latency, check-half F1)")
    c = d.csv("final_design/candidates.csv")
    if c is not None:
        d.tab("results/final_design/candidates.csv", c, ["name", "kind", "tta", "int8", "members", "params_m", "latency_ms", "measured", "check_f1", "check_f1_std", "check_ece", "clean_val_f1", "feasible", "why_infeasible"])
    e = d.csv("efficiency/benchmark_ensembles.csv")
    if e is not None:
        d.tab("results/efficiency/benchmark_ensembles.csv", e, ["name", "kind", "tta", "n_members", "cpu_ms_t1_mean", "cpu_ms_t1_std"])
    fd = d.json("final_design.json")
    if fd:
        d.p("Selection result (`results/final_design.json`): " + "; ".join(f"{k}: {v}" for k, v in fd.items() if not isinstance(v, (dict, list))) + "\n")
        for k in ("within_tolerance", "named_alternatives", "sensitivity", "infeasible"):
            if k in fd:
                d.p(f"- {k}: {json.dumps(fd[k])}")


def stress(d: Doc):
    d.h("8. Stress tests")
    i = d.csv("stress/image_stress_seen_vs_heldout.csv")
    if i is not None:
        g = i.groupby(["design", "status", "severity"])["macro_f1_after"].mean().unstack("severity").reset_index()
        d.tab("results/stress/image_stress_seen_vs_heldout.csv", g, note="macro F1 after T, mean over corruption types and seeds; columns are severities")
    t = d.csv("stress/text_stress.csv")
    if t is not None:
        g = t.groupby(["design", "condition", "severity"])["macro_f1_after"].mean().unstack("severity").reset_index()
        d.tab("results/stress/text_stress.csv", g, note="macro F1 after T, mean over seeds; columns are severities")
    w = d.csv("stress/combined_worst_case.csv")
    if w is not None:
        d.tab("results/stress/combined_worst_case.csv", w, ["case", "design", "seed", "macro_f1_after", "high_cost_recall_after", "ece_after", "accuracy_after"])


def ood(d: Doc):
    d.h("9. Out-of-distribution detection")
    o = d.csv("ood/ood_metrics.csv")
    if o is not None:
        a = o[o["auroc"].notna()].groupby(["design", "set", "score"])[["auroc", "fpr_at_95_tpr"]].mean().reset_index()
        d.tab("results/ood/ood_metrics.csv", a, note="AUROC and FPR at 95% TPR, mean over seeds")
        r = o[o["score"].isin(["rejected_at_own_tau", "id_rejected_at_own_tau"])].copy()
        r["value"] = pd.to_numeric(r["value"], errors="coerce")
        r = r.groupby(["design", "set", "score"])["value"].mean().unstack("score").reset_index()
        d.tab("results/ood/ood_metrics.csv", r, note="share rejected at each design's own frozen max-softmax tau: OOD images and (for comparison) in-distribution images")


def shortcut_and_explain(d: Doc):
    d.h("10. Shortcut checks and Grad-CAM leaf mass")
    s = d.csv("shortcut/shortcut.csv")
    if s is not None:
        d.tab("results/shortcut/shortcut.csv", s, ["condition", "design", "seed", "chance_accuracy", "macro_f1_before", "macro_f1_after", "high_cost_recall_after", "ece_after", "accuracy_after"])
    for rel in ("explain/leaf_mass.csv", "explain/modality_dominance.csv", "explain/text_attribution.csv"):
        x = d.csv(rel)
        if x is not None:
            d.tab(f"results/{rel}", x)


def failures(d: Doc):
    d.h("11. Failure cases")
    f = d.json("failures/failure_cases.json")
    if f:
        rows = [dict(case=c["case"], set=c["source_set"], true=c["true"], predicted=c["predicted"], confidence=c["confidence"], hypothesis=str(c.get("hypothesis", ""))[:200]) for c in f]
        d.tab("results/failures/failure_cases.json", pd.DataFrame(rows))


def shifted(d: Doc):
    d.h("12. Shifted-set (PlantDoc) results")
    fm = d.csv("field_report/field_metrics.csv")
    if fm is not None:
        a = fm[fm["when"] == "after_frozen_T"]
        g = a.groupby("name", sort=False).agg(replicates=("replicate", "count"), n=("n", "first"), macro_f1=("macro_f1", "mean"), macro_f1_ci_lo=("macro_f1_ci_lo", "mean"), macro_f1_ci_hi=("macro_f1_ci_hi", "mean"),
                                              high_cost_recall=("high_cost_recall", "mean"), hcr_ci_lo=("high_cost_recall_ci_lo", "mean"), hcr_ci_hi=("high_cost_recall_ci_hi", "mean"),
                                              ece=("ece", "mean"), ece_ci_lo=("ece_ci_lo", "mean"), ece_ci_hi=("ece_ci_hi", "mean"), sel_coverage=("sel_coverage", "mean"),
                                              sel_selective_accuracy=("sel_selective_accuracy", "mean")).reset_index()
        d.h("12a. Lab-only designs on the full PlantDoc set (all images, after the frozen temperature)", 3)
        d.tab("results/field_report/field_metrics.csv", g, note="mean over replicates; the intervals are the means of the per-replicate bootstrap intervals; sel_* are at the frozen tau where a tau exists")
    ext = d.csv("field_report/targets_extension.csv")
    if ext is not None:
        d.h("12b. Held-out test slice (field-adapted extension and lab-only designs on the same images)", 3)
        d.tab("results/field_report/targets_extension.csv", ext)
    fa = d.csv("field_report/field_adapted_table_A.csv")
    if fa is not None:
        g = fa[fa["when"] == "after_frozen_T"].groupby("name", sort=False)[["n", "macro_f1", "high_cost_recall", "accuracy", "ece", "nll", "sel_coverage", "sel_selective_accuracy"]].mean().reset_index()
        d.h("12c. Field-adapted table (held-out slice, after the frozen temperature)", 3)
        d.tab("results/field_report/field_adapted_table_A.csv", g, note="mean over replicates")
    pb = d.csv("field_report/paired_bootstrap.csv")
    if pb is not None:
        d.h("12d. Paired bootstrap (field-adapted minus each lab-only reference)", 3)
        d.tab("results/field_report/paired_bootstrap.csv", pb)
    pc, tc = d.csv("field_report/per_class_field_adapted.csv"), d.csv("field_report/top_confusions_field_adapted.csv")
    d.h("12e. Per-class results and top confusions of the field-adapted model", 3)
    if pc is not None:
        d.tab("results/field_report/per_class_field_adapted.csv", pc)
    if tc is not None:
        d.tab("results/field_report/top_confusions_field_adapted.csv", tc)
    t = d.csv("field_report/targets.csv")
    d.h("12f. Not-sure behaviour of the lab-only ensembles on PlantDoc", 3)
    rc = sorted((d.res / "field_report").glob("risk_coverage_*.csv"))
    d.p("Risk-coverage curves are in: " + (", ".join(f"`results/field_report/{p.name}`" for p in rc) if rc else NA))
    return t


def targets(d: Doc, t):
    d.h("13. Targets (met / not met)")
    if t is not None:
        d.tab("results/field_report/targets.csv", t, note="lab-only designs on the full PlantDoc set; targets from configs/baseline.yaml (eval.targets); a blank size/speed cell means that was not listed for the row")
    e = read_csv(d.res, "field_report/targets_extension.csv")
    if e is not None:
        d.tab("results/field_report/targets_extension.csv", e, ["group", "name", "n_images", "high_cost_recall", "high_cost_recall_status", "macro_f1", "macro_f1_status", "ece", "ece_status"])
    tr = Path("docs/requirements_traceability.md")
    d.p("The full requirement-by-requirement table is `docs/requirements_traceability.md` (generated by `python -m src.traceability`).")


def efficiency(d: Doc):
    d.h("14. Efficiency (parameters, size, latency per design)")
    b = d.csv("efficiency/benchmark.csv")
    if b is not None:
        d.tab("results/efficiency/benchmark.csv", b, ["design", "kind", "strategy", "params_m", "size_mb", "int8_artifact_mb", "image_size", "cpu_ms_t1_mean", "cpu_ms_t1_std", "gpu_ms_b1_mean", "cpu_model", "logical_cores", "quant_backend"])
    p = d.csv("efficiency/pareto_table.csv")
    if p is not None:
        d.tab("results/efficiency/pareto_table.csv", p, ["design", "strategy", "f1_mean", "f1_std", "distorted_val_f1_mean", "cpu_ms", "size_mb", "viable", "is_on_front", "is_on_front_noise_aware"])


def build(res, fp, ffp) -> str:
    from .utils import git_commit
    d = Doc(res)
    d.parts.append("# Report numbers\n\nGenerated by `python -m src.report_numbers` from files in `results/` and the frozen plans in `configs/`. Nothing here is typed by hand. "
                   f"'{NA}' means the named file or column does not exist. Built from git commit `{git_commit()}`. Rows labelled lab-only never saw a field photo in training or tuning; "
                   "rows labelled field-adapted are an EXTENSION beyond the brief's rule (trained on a slice of PlantDoc, reported on a held-out test slice).\n")
    def safe(fn, *args):
        """A section whose file has an unexpected shape prints 'not available' with the reason instead of stopping the whole document."""
        try:
            return fn(d, *args)
        except (KeyError, ValueError, IndexError, TypeError, AttributeError) as e:
            d.na(f"section {fn.__name__}: a column or value it needs is missing ({type(e).__name__}: {str(e)[:120]})")
    for fn, args in ((data_and_splits, ()), (baselines_and_ablations, ()), (a5, ()), (int8, ()), (calibration, ()), (selective, (fp,)), (ensembles, ()), (stress, ()), (ood, ()),
                     (shortcut_and_explain, ()), (failures, ())):
        safe(fn, *args)
    t = safe(shifted)
    safe(targets, t)
    safe(efficiency)
    d.h("15. Findings the report must state")
    d.p(findings_md(res, fp, ffp))
    d.parts.append("\n## 16. Items marked not available\n\n" + ("\n".join(f"- {m}" for m in d.missing) if d.missing else "None: every source file listed above exists.") + "\n")
    return "\n".join(d.parts)


def main():
    ap = argparse.ArgumentParser(description="Write docs/REPORT_NUMBERS.md from result files.")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="docs/REPORT_NUMBERS.md")
    a = ap.parse_args()
    text = build(Path(a.results), frozen_plan(), frozen_field_plan())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text)
    print(f"wrote {a.out} ({text.count(NA)} '{NA}' mentions, {len(text.splitlines())} lines)")


if __name__ == "__main__":
    main()
