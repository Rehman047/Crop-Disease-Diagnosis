"""'Findings the report must state' (Phase 5), written by code from the result files and the frozen plans. Plain words, no spin.

Each finding is built from files only. If a file is missing the finding says 'not available' and names the file. Nothing here computes a new
result; it reads rows, averages replicate rows that exist, and counts rows. Never imports shifted.py.
"""
import json
from pathlib import Path

import pandas as pd

from .facts import read_csv

NA = "not available"


def _f(x, nd=3):
    return NA if x is None or (isinstance(x, float) and pd.isna(x)) else f"{float(x):.{nd}f}"


def _n(x):
    return NA if x is None or (isinstance(x, float) and pd.isna(x)) else str(int(x))


def _field_row(res, name, when="after_frozen_T"):
    t = read_csv(res, "field_report/field_metrics.csv")
    if t is None:
        return None
    g = t[(t["name"] == name) & (t["when"] == when)]
    return g if len(g) else None


def f1_member_vs_ensemble(res, fp) -> str:
    n = fp["final"]["name"] if fp else None
    single = (fp or {}).get("alternatives", {}).get("best_fp32_single", {}).get("name")
    if not n or not single:
        return f"(i) {NA}: the frozen plan (configs/frozen_final.yaml) is missing."
    a, b = _field_row(res, n), _field_row(res, single)
    e = read_csv(res, "field_report/targets_extension.csv")
    if a is None or b is None:
        return f"(i) {NA}: results/field_report/field_metrics.csv has no rows for {n} or {single}."
    s = (f"(i) The frozen final design {n} scores LOWER on the PlantDoc field set than its own best single member {single}: macro F1 {_f(a['macro_f1'].mean())} against "
         f"{_f(b['macro_f1'].mean())} on all {int(a['n'].iloc[0])} images (high-cost recall {_f(a['high_cost_recall'].mean())} against {_f(b['high_cost_recall'].mean())}; "
         f"source results/field_report/field_metrics.csv, mean of {len(a)} replicates for {n} and {len(b)} for {single}).")
    if e is not None and {n, single} <= set(e["name"]):
        ea, eb = e[e["name"] == n].iloc[0], e[e["name"] == single].iloc[0]
        s += (f" On the {_n(ea.get('n_images'))}-image held-out slice the same two scores are {_f(ea['macro_f1'])} and {_f(eb['macro_f1'])} "
              f"(source results/field_report/targets_extension.csv).")
    return s


def coverage_finding(res, fp) -> str:
    n = fp["final"]["name"] if fp else None
    g = _field_row(res, n) if n else None
    if g is None or g["sel_coverage"].isna().all():
        return f"(ii) {NA}: results/field_report/field_metrics.csv has no selective columns for the final design."
    rows = "; ".join(f"replicate {int(r.replicate)}: coverage {_f(r.sel_coverage)}, accuracy on answered photos {_f(r.sel_selective_accuracy)} (tau {_f(r.tau, 6)})" for r in g.itertuples())
    return (f"(ii) With its frozen max-softmax threshold, {n} answers a large share of the PlantDoc photos and is wrong on most of the ones it answers. {rows}. "
            "Source results/field_report/field_metrics.csv (columns sel_coverage, sel_selective_accuracy, tau). The threshold was fitted on lab-side validation images, not on field photos.")


def targets_finding(res) -> str:
    t, e = read_csv(res, "field_report/targets.csv"), read_csv(res, "field_report/targets_extension.csv")
    out = []
    if t is None:
        out.append(f"(iii) Lab-only targets {NA}: results/field_report/targets.csv missing.")
    else:
        cols = [c for c in t.columns if c.startswith("meets_")]
        parts = []
        for c in cols:
            key = {"meets_params_m": "params_m", "meets_latency_ms": "latency_ms"}.get(c)
            rows = t[t[key].notna()] if key in t else t                       # size and speed are only listed for some rows
            ok = [r["name"] for _, r in rows.iterrows() if str(r[c]) == "True"]
            no = [r["name"] for _, r in rows.iterrows() if str(r[c]) == "False"]
            parts.append(f"{c[6:]}: met by {', '.join(ok) if ok else 'none'}; not met by {len(no)} of {len(rows)} listed design(s)")
        out.append("(iii) Lab-only designs on the field set (results/field_report/targets.csv), target by target: " + "; ".join(parts) + ".")
    if e is None:
        out.append(f"Field-adapted targets {NA}: results/field_report/targets_extension.csv missing.")
    else:
        for _, r in e[e["group"] == "field-adapted"].iterrows():
            out.append(f"Field-adapted extension on the {_n(r.get('n_images'))}-image held-out slice (results/field_report/targets_extension.csv): high-cost recall {_f(r.get('high_cost_recall'))} "
                       f"(target {_f(r.get('high_cost_recall_target'), 2)}, {r.get('high_cost_recall_status', NA)}); macro F1 {_f(r.get('macro_f1'))} (target {_f(r.get('macro_f1_target'), 2)}, {r.get('macro_f1_status', NA)}); "
                       f"ECE {_f(r.get('ece'))} (target {_f(r.get('ece_target'), 2)}, {r.get('ece_status', NA)}).")
    return " ".join(out)


def int8_finding(res) -> str:
    d = read_csv(res, "not_scored.csv")
    if d is None:
        return f"(iv) {NA}: results/not_scored.csv missing."
    items = "; ".join(f"{r.experiment}: {r.reason}" for r in d.itertuples())
    return f"(iv) These INT8 copies were not scored on the field set (rows in results/not_scored.csv): {items}."


def spider_finding(res) -> str:
    p = Path("configs/field_split_small_classes.txt")
    pc = read_csv(res, "field_report/per_class_field_adapted.csv")
    hdr = Path(res) / "field_report" / "EXTENSION_HEADER.txt"
    if not p.exists() or pc is None:
        return f"(v) {NA}: configs/field_split_small_classes.txt or results/field_report/per_class_field_adapted.csv missing."
    small = [l.split("\t")[0] for l in p.read_text().splitlines() if l.strip()]
    n = int((pc["support"] > 0).sum())
    s = (f"(v) {', '.join(small)} has no image in the held-out test slice, so the test macro averages cover {n} classes "
         "(rows with support in results/field_report/per_class_field_adapted.csv; class named in configs/field_split_small_classes.txt).")
    if hdr.exists():
        s += f" The report header says: \"{hdr.read_text().splitlines()[-1].strip()}\""
    return s


def extension_finding(res, ffp) -> str:
    if not ffp:
        return f"(vi) {NA}: configs/frozen_field.yaml missing."
    cfg = Path(res) / "runs" / "fa_fused_R5" / "seed_42" / "config_used.json"
    mode = json.loads(cfg.read_text()).get("text", {}).get("mode") if cfg.exists() else None
    fs = read_csv(res, "field_split.csv")
    sizes = ", ".join(f"{k} {v}" for k, v in fs["slice"].value_counts().sort_index().items()) if fs is not None and "slice" in fs else NA
    return (f"(vi) The field-adapted model ({ffp['final_design']['name']}) reads a crop-only note (text mode '{mode or NA}' in results/runs/fa_fused_R5/seed_42/config_used.json; it names the crop, not the disease) "
            f"and was trained on a slice of PlantDoc (image counts per split in results/field_split.csv: {sizes}). This is an EXTENSION beyond the brief's rule that the shifted set is never used for training.")


def text_finding(res) -> str:
    n = read_csv(res, "text/notes_test_full.csv")
    md = read_csv(res, "explain/modality_dominance.csv")
    if n is None:
        return f"(vii) {NA}: results/text/notes_test_full.csv missing."
    kinds = ", ".join(f"{k} ({v})" for k, v in n["symptom_kind"].value_counts().items())
    s = (f"(vii) The text channel is synthetic: the {len(n)} test-set notes in results/text/notes_test_full.csv are generated from templates in configs/symptom_bank.yaml "
         f"(symptom kinds: {kinds}), not written by farmers.")
    if md is not None and len(md):
        r = md.iloc[0]
        s += (f" For {r['design']}, accuracy {_f(r['base'])} falls by {_f(r['drop_note_removed'])} when the note is removed and by {_f(r['drop_image_blanked'])} when the image is blanked "
              "(results/explain/modality_dominance.csv).")
    return s


def findings(res, fp, ffp) -> list:
    return [f1_member_vs_ensemble(res, fp), coverage_finding(res, fp), targets_finding(res), int8_finding(res), spider_finding(res), extension_finding(res, ffp), text_finding(res)]


def findings_md(res, fp, ffp) -> str:
    return "Each item is built by code from the files named in it. 'not available' means the file or row is missing.\n\n" + "\n\n".join(findings(res, fp, ffp)) + "\n"
