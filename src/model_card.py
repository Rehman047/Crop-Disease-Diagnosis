"""MODEL_CARD.md generated from result files and the frozen plans (Phase 5). No number is typed by hand.

    python -m src.model_card --results results --out MODEL_CARD.md

A number that has no source file yet (the field results before the one-time scoring) is printed as 'not yet scored'. Lab-only and field-adapted
results are labelled; the field-adapted model is an extension beyond the brief's rule. Never imports shifted.py.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .findings import findings_md
from .facts import (NOT_YET, candidate_rows, chosen_b, ensemble_metric, f3, frozen_field_plan, frozen_plan, md_table, mean_std, pm, read_csv,
                    read_json, run_values)

EXT = ("Field-adapted results are an EXTENSION that goes beyond the brief's rule (the shifted test set is never used for training or tuning): "
       "the model was fine-tuned on a TRAIN slice of the field photos, calibrated on a separate validation slice and reported on a held-out test slice.")


def details(res, fp, ffp) -> str:
    if fp is None:
        return "The lab-only plan has not been frozen yet (configs/frozen_final.yaml is missing), so no design is described here.\n"
    fin = fp["final"]
    env = (read_json(res, "efficiency/benchmark_env.json") or {}).get("environment", {})
    bench = read_csv(res, "efficiency/benchmark.csv")
    rows = [["Lab-only final design", f"{fin['name']} ({fin['kind']}; flip TTA: {fin['tta_flip']})"],
            ["Members", ", ".join(fin["members"])], ["Parameters (millions)", f3(fin["params_m"])], ["Latency, 1 CPU thread, batch 1 (ms)", f3(fin["latency_ms"], 1)],
            ["Benchmark machine / torch", f"{env.get('cpu_model', NOT_YET)} / {env.get('torch_version', NOT_YET)}"],
            ["Check-half macro F1 used for selection", f3(fin["check_f1"])]]
    for k, v in fp["alternatives"].items():
        if v:
            rows.append([f"Alternative {k}", f"{v['name']}: {f3(v['params_m'])} M parameters, {f3(v['latency_ms'], 1)} ms"])
    if bench is not None and len(fin["members"]):
        sizes = [f"{m}: {f3(bench[bench['design'] == m]['size_mb'].iloc[0], 1)}" for m in fin["members"] if m in set(bench["design"])]
        rows.append(["On-disk size of each member (MB)", "; ".join(sizes) if sizes else NOT_YET])
    rows.append(["Field-adapted extension", (f"{ffp['final_design']['name']} (recipe {ffp['recipe']})" if ffp else "not built yet (configs/frozen_field.yaml is missing)")])
    return md_table(["Item", "Value"], rows)


def data_section(res) -> str:
    meta, dup, dropped = read_json(res, "splits/meta.json"), read_json(res, "duplicate_report.json"), read_csv(res, "class_dropped.csv")
    cm = read_csv(res, "class_mapping.csv")
    counts = {s: (len(read_csv(res, f"splits/{s}.csv")) if read_csv(res, f"splits/{s}.csv") is not None else None) for s in ("train", "val", "test")}
    lines = [md_table(["Item", "Value"], [
        ["Classes used", f"{len(cm)}" if cm is not None else NOT_YET], ["PlantVillage-only classes dropped", f"{len(dropped)}" if dropped is not None else NOT_YET],
        ["Images (all splits)", f"{meta['n_images']}" if meta else NOT_YET], ["Train / val / test images", " / ".join(str(counts[s]) if counts[s] is not None else NOT_YET for s in counts)],
        ["Split seed and ratios", f"{meta['split_seed']}, {meta['ratios']}" if meta else NOT_YET],
        ["Near-duplicate groups (pHash distance <= " + (str(dup["phash_max_distance"]) if dup else "?") + ")", f"{dup['n_groups']} groups, {dup['n_images_in_duplicate_groups']} images in duplicate groups, largest {dup['largest_group']}" if dup else NOT_YET]])]
    lines.append("\nThe split keeps every near-duplicate group inside one split. **Limitation:** near-duplicates are found by a perceptual hash, so leaves photographed "
                 "again under a different light can still sit in two splits; the lab-side numbers may therefore be a little optimistic.\n")
    lines.append("**Synthetic notes.** Neither dataset has text. Each note is written by code from templates and a symptom bank drafted by an AI assistant "
                 "(configs/symptom_bank.yaml), with seeded typos, dropped words, wrong or missing symptoms. They model a noisy farmer under stated assumptions and are not real farmer "
                 "data. **Circularity:** the same bank writes the training and the test notes, so a note result says how well the model reads these notes, not how well it reads farmers.\n")
    return "\n".join(lines)


def metrics_section(res, fp) -> str:
    if fp is None:
        return NOT_YET + " (no frozen plan).\n"
    name, members = fp["final"]["name"], fp["final"]["members"]
    out = [f"### Final design `{name}` (lab-only), at its frozen temperature, bias b = {f3(chosen_b(res, name))} and threshold\n"]
    rows = []
    for s, label in (("id_test", "clean ID test"), ("val_distorted", "distorted validation"), ("val_hard", "hard validation")):
        sm = candidate_rows(res, name, "selective/selective_metrics.csv", score="max_softmax", set=s)
        g = (lambda c: None if sm is None else float(sm[c].mean()))
        rows.append([label, f3(ensemble_metric(res, name, s, "macro_f1")), f3(ensemble_metric(res, name, s, "high_cost_recall")), f3(g("ece_all")), f3(g("coverage")),
                     f3(g("selective_accuracy")), f3(g("strict_high_cost_recall")), f3(g("silent_miss_rate_high_cost"))])
    out.append(md_table(["Set", "Macro F1", "High-cost recall", "ECE", "Coverage at tau", "Accuracy on answered", "Strict high-cost recall (abstain = miss)", "Silent miss rate (high cost)"], rows))
    out.append("\n### Calibration of the members (before and after temperature; check half for the distorted sets)\n")
    cal, rows = read_csv(res, "calibration/calibration_metrics.csv"), []
    for d in members:
        for s in ("id_test", "val_distorted", "val_hard"):
            if cal is None:
                break
            g = cal[(cal["design"] == d) & (cal["set"] == s)]
            half = "all" if "all" in set(g["half"]) else "check"
            g = g[g["half"] == half]
            b, a = g[g["when"] == "before"]["ece"], g[g["when"] == "after"]["ece"]
            if len(b) and len(a):
                rows.append([d, s, half, f3(b.mean()), f3(a.mean()), f3(g[g["when"] == "after"]["T"].mean())])
    out.append(md_table(["Design", "Set", "Half", "ECE before", "ECE after", "T"], rows) if rows else NOT_YET + "\n")
    out.append("\n### Per-corruption (image stress, macro F1 after temperature; seen / held-out corruption families)\n")
    st, rows = read_csv(res, "stress/image_stress.csv"), []
    if st is not None:
        lead = members[0] if members[0] in set(st["design"]) else st["design"].iloc[0]
        g = st[st["design"] == lead].groupby(["family", "status", "severity"])["macro_f1_after"].mean().unstack("severity")
        rows = [[f, s] + [f3(v) for v in r.values] for (f, s), r in g.iterrows()]
        out.append(f"Design `{lead}`; columns are severity 1 to {g.shape[1]}.\n\n" + md_table(["Family", "Status"] + [str(c) for c in g.columns], rows))
    else:
        out.append(NOT_YET + "\n")
    out.append("\n### Stress, seen versus held-out corruption types (macro F1 after temperature)\n")
    sh = read_csv(res, "stress/image_stress_seen_vs_heldout.csv")
    if sh is not None:
        g = sh.groupby(["design", "status", "severity"])["macro_f1_after"].mean().unstack("severity")
        out.append(md_table(["Design", "Status"] + [str(c) for c in g.columns], [[d, s] + [f3(v) for v in r.values] for (d, s), r in g.iterrows()]))
    else:
        out.append(NOT_YET + "\n")
    out.append("\n### Shortcut checks (macro F1 after temperature)\n")
    sc = read_csv(res, "shortcut/shortcut.csv")
    if sc is not None:
        g = sc.groupby(["design", "condition"])["macro_f1_after"].mean().unstack("condition")
        out.append(md_table(["Design"] + list(g.columns), [[d] + [f3(v) for v in r.values] for d, r in g.iterrows()]))
    else:
        out.append(NOT_YET + "\n")
    out.append("\n### Out-of-distribution detection (AUROC of in-distribution versus other; 0.5 = chance)\n")
    od = read_csv(res, "ood/ood_metrics.csv")
    if od is not None:
        od = od[od["auroc"].notna() & od["score"].isin(["max_softmax", "energy"])]
        g = od.groupby(["design", "set", "score"])["auroc"].mean().unstack("score")
        out.append(md_table(["Design", "OOD set"] + list(g.columns), [[d, s] + [f3(v) for v in r.values] for (d, s), r in g.iterrows()]))
    else:
        out.append(NOT_YET + "\n")
    return "\n".join(out)


def field_section(res, fp, ffp) -> str:
    out = ["### Lab-only models on the field set (PlantDoc, scored once per design and seed)\n"]
    t = read_csv(res, "field_report/targets.csv")
    if t is None:
        out.append(f"Field macro F1, high-cost recall and ECE of the lab-only models: **{NOT_YET}**.\n")
    else:
        out.append(md_table(["Design", "Replicates", "Macro F1", "High-cost recall", "ECE"],
                            [[r["name"], int(r["n_replicates"]), f3(r["shifted_macro_f1"]), f3(r["high_cost_recall"]), f3(r["ece"])] for _, r in t.iterrows()]))
    out.append("\n### Field-adapted extension (labelled, beyond the brief's rule)\n\n" + EXT + "\n")
    e = read_csv(res, "field_report/targets_extension.csv")
    if e is None:
        out.append(f"Field-adapted macro F1, high-cost recall and ECE: **{NOT_YET}**.\n")
    else:
        out.append(md_table(["Group", "Design", "Macro F1", "High-cost recall", "ECE"], [[r["group"], r["name"], f3(r["macro_f1"]), f3(r["high_cost_recall"]), f3(r["ece"])] for _, r in e.iterrows()]))
    return "\n".join(out)


def limitations_section(res) -> str:
    cases = read_json(res, "failures/failure_cases.json")
    if not cases:
        return f"Failure cases: {NOT_YET} (results/failures/failure_cases.json is missing).\n"
    rows = [[c["case"], c["source_set"], c["true"], c["predicted"], f3(c["confidence"], 2), c["hypothesis"] + ("" if c["hypothesis_supported"] else " (not explained)")] for c in cases[:8]]
    return ("Each cause below is a **hypothesis** supported (or not) by one cheap counterfactual test; none is proven, and no fix was tried.\n\n"
            + md_table(["Case", "Set", "True class", "Predicted", "Confidence", "Hypothesis"], rows))


def rounds_section(res, fp, ffp) -> str:
    rows = []
    shifted = read_csv(res, "field_report/field_metrics.csv")
    ext = read_csv(res, "field_report/field_adapted_table_A.csv")

    def field(name, group):
        t = ext if group == "field-adapted" else shifted
        if t is None:
            return NOT_YET
        g = t[(t["name"] == name) & (t["when"] == "after_frozen_T")] if "when" in t else t[t["name"] == name]
        if "group" in g and group == "lab-only":
            g = g[g["group"] == group]
        return f3(g["macro_f1"].mean()) if len(g) else NOT_YET
    for label, d in (("round one: image only", "a0_image_only"), ("round one: image + note", "a1_image_text_full"), ("A5: fused single", "r2_bgmix_fused")):
        fv = field(d, "lab-only")
        if fv == NOT_YET and run_values(res, d, "shifted_test", "macro_f1"):      # round one was scored in an earlier phase: its numbers are in metrics.json (before temperature)
            fv = pm(run_values(res, d, "shifted_test", "macro_f1")) + " (before T, metrics.json)"
        rows.append([label, d, "lab-only", pm(run_values(res, d, "id_test", "macro_f1")), pm(run_values(res, d, "val_distorted", "macro_f1")), fv])
    if fp:
        n = fp["final"]["name"]
        rows.append(["A5: final design", n, "lab-only", f3(ensemble_metric(res, n, "id_test", "macro_f1")), f3(ensemble_metric(res, n, "val_distorted", "macro_f1")), field(n, "lab-only")])
    if ffp:
        nm = "field-adapted: " + ffp["final_design"]["name"]
        rows.append(["field-adapted (extension)", ffp["final_design"]["name"], "field-adapted", NOT_YET, NOT_YET, field(nm, "field-adapted")])
    return md_table(["Round", "Design", "Group", "ID-test macro F1", "Distorted-val macro F1", "Field macro F1"], rows)


def build(res, fp, ffp) -> str:
    hdr = "# Model card: crop disease diagnosis from a leaf photo and an optional short note\n\n"
    hdr += ("Generated by `python -m src.model_card` from result files. Every number below is read from a file in `results/` or from the frozen plans; "
            f"'{NOT_YET}' means the file does not exist yet. " + EXT + "\n")
    parts = [hdr,
             "## 1. Model details\n", details(res, fp, ffp),
             "\n## 2. Intended use and out-of-scope use\n\n**Intended:** a decision aid that reads one leaf photo (and, optionally, one short note), names the most likely disease among the classes it knows, "
             "gives a calibrated confidence and says 'not sure' when it should. **Out of scope:** replacing an agronomist; crops or diseases outside the class list; whole-plant, fruit or soil photos; "
             "legal, insurance or pesticide-dosage decisions; photos from conditions far from the training data without expert confirmation.\n",
             "\n## 3. Data\n", data_section(res),
             "\n## 4. Training\n\nImage trunk EfficientNet-B0 (ImageNet weights), optional BiGRU text branch on hashed character 3-grams, class-weighted cross-entropy, AdamW, cosine schedule, early stopping on ID-validation macro F1, three seeds. "
             "Round one used light augmentation. The A5 designs add strong photometric corruption (r1a) and background replacement (r1b, r2); see configs/augment_strong.yaml and configs/ablations.yaml (groups A5a, A5b). "
             "Nothing was trained or tuned on the field set for the lab-only models.\n",
             "\n## 5. Metrics (lab-only; validation halves and ID test)\n", metrics_section(res, fp),
             "\n## 6. Field results\n", field_section(res, fp, ffp),
             "\n## 7. What changed between rounds\n", rounds_section(res, fp, ffp),
             "\n## 8. Stakeholders\n\n_Written by the project team; not data._ A smallholder farmer needs a quick answer and a warning when the model is unsure. An agricultural extension officer needs the high-cost diseases not to be missed. "
             "A crop-protection input seller or an agronomy lab needs the system to say 'not sure' rather than guess. The targets (high-cost recall, calibration error, 'not sure' coverage) map to these needs; see docs/requirements_traceability.md.\n",
             "\n## 9. Limitations and known failure cases\n\nThe class list is small and trained on lab photos; field photos are harder; the note channel is synthetic; thresholds were fitted on lab-side validation images only.\n\n", limitations_section(res),
             "\n## 10. Ethical considerations\n\nA wrong 'healthy' answer can cost a harvest; a wrong disease answer can lead to needless spraying. The demo therefore shows 'not sure', warns about high-cost diseases and about poor photos, and says it is not a substitute for an agronomist. "
             "No personal data is collected: photos are processed in memory and not stored. The code was written with the help of an AI coding tool and reviewed by the authors.\n",
             "\n## 11. Findings the report must state\n\n" + findings_md(res, fp, ffp),
             "\n## 12. How to report problems\n\nOpen an issue in the project repository with the photo (if you are allowed to share it), the model chosen in the app and the answer shown.\n"]
    return "\n".join(parts)


def main():
    ap = argparse.ArgumentParser(description="Write MODEL_CARD.md from result files.")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="MODEL_CARD.md")
    a = ap.parse_args()
    text = build(Path(a.results), frozen_plan(), frozen_field_plan())
    Path(a.out).write_text(text)
    print(f"wrote {a.out} ({text.count(NOT_YET)} places say '{NOT_YET}')")


if __name__ == "__main__":
    main()
