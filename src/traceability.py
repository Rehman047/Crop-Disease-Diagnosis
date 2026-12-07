"""docs/requirements_traceability.md: every requirement and target, its evidence file, the measured value and MET / NOT MET (Phase 5).

    python -m src.traceability --results results --out docs/requirements_traceability.md

Measured values are read from result files by code. A target with no result file yet is 'NOT YET SCORED'. The brief's own text is not in the
repository, so the targets are those in configs/baseline.yaml (eval.targets), which were copied from the brief. Never imports shifted.py.
"""
import argparse
import re
from pathlib import Path

import pandas as pd
import yaml

from .facts import NOT_YET, candidate_rows, ensemble_metric, f3, frozen_field_plan, frozen_plan, md_table, read_csv, read_json, run_values, mean_std

NOT_YET_STATUS = "NOT YET SCORED"


def judge(value, target, ge: bool) -> str:
    if value is None:
        return NOT_YET_STATUS
    return "MET" if (value >= target if ge else value <= target) else "NOT MET"


def row(req, evidence, value, status, notes=""):
    return [req, evidence, value, status, notes]


def targets() -> dict:
    return yaml.safe_load(open("configs/baseline.yaml"))["eval"]["targets"]


def field_value(res, rel: str, col: str, name=None, group=None):
    d = read_csv(res, rel)
    if d is None:
        return None
    if group is not None:
        d = d[d["group"] == group]
    if name is not None:
        d = d[d["name"] == name]
    return float(d[col].mean()) if len(d) and col in d else None


def build_rows(res, fp, ffp, card_path, report_paths) -> list:
    T = targets()
    rows = []
    name = fp["final"]["name"] if fp else None
    fin = fp["final"] if fp else {}
    hc_id = ensemble_metric(res, name, "id_test", "high_cost_recall") if name else None
    sel = candidate_rows(res, name, "selective/selective_metrics.csv", score="max_softmax", set="id_test") if name else None
    ece_id = float(sel["ece_all"].mean()) if sel is not None else None
    ev_hc, ev_f = "results/hc_adjust/hc_adjust_report.csv", "results/field_report/targets.csv"
    ext = "results/field_report/targets_extension.csv"
    fa_name = "field-adapted: " + ffp["final_design"]["name"] if ffp else None
    rows += [
        row(f"High-cost macro recall >= {T['high_cost_recall']} (lab-only, clean ID test)", ev_hc, f3(hc_id), judge(hc_id, T["high_cost_recall"], True), f"final design {name}, at its frozen bias b"),
        row(f"High-cost macro recall >= {T['high_cost_recall']} (lab-only, shifted set)", ev_f, f3(field_value(res, "field_report/targets.csv", "high_cost_recall", name)), judge(field_value(res, "field_report/targets.csv", "high_cost_recall", name), T["high_cost_recall"], True), "the brief's setting: no field photo in training or tuning"),
        row(f"High-cost macro recall >= {T['high_cost_recall']} (field-adapted, held-out test slice)", ext, f3(field_value(res, "field_report/targets_extension.csv", "high_cost_recall", fa_name, "field-adapted")), judge(field_value(res, "field_report/targets_extension.csv", "high_cost_recall", fa_name, "field-adapted"), T["high_cost_recall"], True), "EXTENSION beyond the brief's rule"),
        row(f"Shifted macro F1 >= {T['shifted_macro_f1']} (lab-only)", ev_f, f3(field_value(res, "field_report/targets.csv", "shifted_macro_f1", name)), judge(field_value(res, "field_report/targets.csv", "shifted_macro_f1", name), T["shifted_macro_f1"], True), "PlantDoc, scored once per design and seed"),
        row(f"Shifted macro F1 >= {T['shifted_macro_f1']} (field-adapted, held-out test slice)", ext, f3(field_value(res, "field_report/targets_extension.csv", "macro_f1", fa_name, "field-adapted")), judge(field_value(res, "field_report/targets_extension.csv", "macro_f1", fa_name, "field-adapted"), T["shifted_macro_f1"], True), "EXTENSION; test slice is a part of PlantDoc, not the full set"),
        row(f"Parameters <= {T['params_m']} M", "configs/frozen_final.yaml", f3(fin.get("params_m")), judge(fin.get("params_m"), T["params_m"], False), f"{name}, summed over members"),
        row(f"CPU latency <= {T['latency_ms']} ms (1 thread, batch 1)", "configs/frozen_final.yaml; results/efficiency/benchmark*.csv", f3(fin.get("latency_ms"), 1), judge(fin.get("latency_ms"), T["latency_ms"], False), "one benchmark session; another CPU will differ"),
        row(f"ECE <= {T['ece']} (lab-only, clean ID test, after temperature)", "results/selective/selective_metrics.csv", f3(ece_id), judge(ece_id, T["ece"], False), ""),
        row(f"ECE <= {T['ece']} (lab-only, shifted set)", ev_f, f3(field_value(res, "field_report/targets.csv", "ece", name)), judge(field_value(res, "field_report/targets.csv", "ece", name), T["ece"], False), ""),
        row(f"ECE <= {T['ece']} (field-adapted, held-out test slice)", ext, f3(field_value(res, "field_report/targets_extension.csv", "ece", fa_name, "field-adapted")), judge(field_value(res, "field_report/targets_extension.csv", "ece", fa_name, "field-adapted"), T["ece"], False), "EXTENSION"),
    ]
    abl = sorted({m.group(0) for f in Path(res).glob("ablation_*.csv") if (m := re.search(r"A\d", f.name))})
    rows.append(row("At least four controlled ablations", "results/ablation_*.csv", f"{len(abl)} groups: {', '.join(abl)}" if abl else NOT_YET, judge(len(abl) if abl else None, 4, True), "one factor changes per group; three seeds"))
    a0 = run_values(res, "a0_image_only", "id_test", "macro_f1")
    rows.append(row("Baseline", "results/runs/a0_image_only/seed_*/metrics.json", f3(mean_std(a0)[0]) + " ID-test macro F1" if a0 else NOT_YET, "MET" if a0 else NOT_YET_STATUS, "image-only EfficientNet-B0"))
    par = read_csv(res, "efficiency/pareto_table.csv")
    rows.append(row("Pareto analysis", "results/efficiency/pareto_table.csv", f"{int(par['is_on_front'].sum())} designs on the front of {len(par)}" if par is not None and "is_on_front" in par else NOT_YET, "MET" if par is not None else NOT_YET_STATUS, ""))
    log = read_csv(res, "shifted_access_log.csv")
    if log is not None:
        pairs = log.groupby(["experiment", "seed"]).size()
        rows.append(row("Shifted test set used once", "results/shifted_access_log.csv", f"{len(log)} scorings, {int((pairs > 1).sum())} repeated (experiment, seed) pairs", "MET" if (pairs > 1).sum() == 0 else "NOT MET", "read only; this phase did not score anything"))
    else:
        rows.append(row("Shifted test set used once", "results/shifted_access_log.csv", NOT_YET, NOT_YET_STATUS, ""))
    cal = read_csv(res, "calibration/calibration_metrics.csv")
    cv = None
    if cal is not None and fp:
        g = cal[(cal["set"] == "val_distorted") & (cal["half"] == "check") & (cal["design"] == fp["final"]["members"][0])]
        b, a = g[g["when"] == "before"]["ece"].mean(), g[g["when"] == "after"]["ece"].mean()
        cv = (float(b), float(a)) if len(g) else None
    rows.append(row("Calibration (temperature scaling)", "results/calibration/calibration_metrics.csv", f"ECE {f3(cv[0])} -> {f3(cv[1])} (distorted validation, check half, first member of the final design)" if cv else NOT_YET, ("MET" if cv[1] <= cv[0] else "NOT MET") if cv else NOT_YET_STATUS, "fitted on the calibration half only"))
    rows.append(row("'Not sure' threshold and selective reporting", "results/selective/selective_metrics.csv", f"coverage {f3(float(sel['coverage'].mean()))} at tau (clean ID test)" if sel is not None else NOT_YET, "MET" if sel is not None else NOT_YET_STATUS, "strict recall counts an abstention as a miss"))
    fc = read_json(res, "failures/failure_cases.json")
    rows.append(row("Failure analysis (at least five cases)", "results/failures/failure_cases.json", f"{len(fc)} cases" if fc else NOT_YET, judge(len(fc) if fc else None, 5, True), "causes are hypotheses"))
    app = Path("app/streamlit_app.py")
    rows.append(row("Demo", "app/streamlit_app.py, app/engine.py, tests/test_phase5_app.py", "app present" if app.exists() else "missing", "MET" if app.exists() else "NOT MET", "tested with Streamlit's AppTest on a random-weight bundle; run on your own laptop to confirm"))
    rows.append(row("Model card", str(card_path), "present" if Path(card_path).exists() else "missing", "MET" if Path(card_path).exists() else "NOT MET", "generated from result files"))
    rep = next((p for p in report_paths if Path(p).exists()), None)
    rows.append(row("Report (IEEE)", ", ".join(report_paths), f"found {rep}" if rep else "not found", "MET" if rep else "NOT MET", "the report is written separately from this phase"))
    return rows


STAKEHOLDERS = [
    ["Smallholder farmer", "A quick answer from a phone photo, and a clear warning when the model is unsure, because a wrong answer costs a crop.", "ECE <= 0.10; 'not sure' with a reason", "ANSWER / NOT SURE card, photo-quality warning, retake suggestion"],
    ["Agricultural extension officer", "Fast-spreading diseases (blights, rusts, viruses) must not be missed, and every high-risk answer must be checked by a person.", "High-cost macro recall >= 0.90", "'High-cost disease: confirm with an agronomist' banner; top-3 shown even when unsure"],
    ["Crop-protection input seller or agronomy lab", "No pesticide advice from a guess, and a way to see what the model looked at.", "Selective accuracy at the frozen threshold; shortcut checks", "NOT SURE state, Grad-CAM tab with 'not proof of cause', limits panel"],
]


def build(res, fp, ffp, card_path="MODEL_CARD.md", report_paths=("docs/report.pdf", "report/main.tex", "docs/report.tex")) -> str:
    rows = build_rows(res, fp, ffp, card_path, list(report_paths))
    t = md_table(["Requirement", "Evidence file(s)", "Measured value", "Status", "Notes"], rows)
    s = md_table(["Stakeholder", "Need", "Target that serves it", "Demo feature"], STAKEHOLDERS)
    return ("# Requirements traceability\n\nGenerated by `python -m src.traceability` from result files; nothing here is typed by hand except the stakeholder table. "
            "The brief's own text is not in this repository, so the targets are the ones in `configs/baseline.yaml` (eval.targets), copied from the brief. "
            f"'{NOT_YET_STATUS}' means the result file does not exist yet. Lab-only rows follow the brief's rule (no field photo in training or tuning); "
            "field-adapted rows are an EXTENSION beyond that rule and are listed separately.\n\n## Requirements and targets\n\n" + t
            + "\n## Stakeholders\n\n_Written by the project team; this is not data._\n\n" + s)


def main():
    ap = argparse.ArgumentParser(description="Write the requirements traceability table.")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="docs/requirements_traceability.md")
    ap.add_argument("--card", default="MODEL_CARD.md")
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(build(Path(a.results), frozen_plan(), frozen_field_plan(), a.card))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
