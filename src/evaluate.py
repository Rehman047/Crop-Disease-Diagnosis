"""Evaluation: ID-test metrics per run, group tables (mean +/- std over seeds), sanity warnings, and the one-time
shifted (PlantDoc) scoring command.

Shifted-set discipline: PlantDoc is scored only through shifted.py. shifted.py is imported LAZILY inside the
functions that need it, so importing this module (as run_ablation.py does) never loads PlantDoc code.
"""
import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import make_loaders, prepare_data
from .metrics import classification_metrics, expected_calibration_error, resolve_high_cost
from .model import build_model, count_parameters, forward_batch, measure_latency_all
from .plots import bar_with_errors, plot_confusion_matrix, plot_reliability_diagram
from .utils import (config_hash, get_device, load_config, load_json, merge_into_json, results_dir, run_dir,
                    runs_root, set_seed, apply_smoke_overrides)


# ----------------------------------------------------------------------------------------------
# Prediction and per-test-set reporting
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def predict(model, loader, device) -> dict:
    """Softmax probabilities, labels and predictions for a loader (works for every modality)."""
    model.eval()
    probs, labels, raw = [], [], []
    for batch in loader:
        logits, _ = forward_batch(model, batch, device)
        raw.append(logits.float().cpu())
        probs.append(torch.softmax(logits.float(), dim=1).cpu())
        labels.append(batch["label"])
    probs = torch.cat(probs).numpy()
    labels = torch.cat(labels).numpy()
    # `logits` is an additive key (Phase 4A): later steps (temperature scaling, rejection) need the raw scores.
    return {"probs": probs, "labels": labels, "preds": probs.argmax(1), "logits": torch.cat(raw).numpy()}


def save_logits(pred: dict, paths, out_dir, tag: str) -> None:
    """Raw logits + labels + file paths of one evaluation (logits_<tag>.npz).

    WHY: temperature scaling, rejection and OOD work (Prompt 4B) must reuse these scores and never re-score a data set.
    """
    np.savez_compressed(Path(out_dir) / f"logits_{tag}.npz", logits=pred["logits"], labels=pred["labels"],
                        paths=np.asarray(list(paths)))


def full_metrics(pred: dict, class_names, high_cost_idx, n_bins, out_dir, tag: str) -> dict:
    """Metrics + per-class CSV + confusion matrix + reliability diagram for one test set."""
    summary, per_class = classification_metrics(pred["labels"], pred["preds"], class_names, high_cost_idx)
    ece, bins = expected_calibration_error(pred["probs"], pred["labels"], n_bins)
    summary["ece"] = ece
    per_class.to_csv(out_dir / f"per_class_{tag}.csv", index=False)
    bins.to_csv(out_dir / f"reliability_bins_{tag}.csv", index=False)
    plot_confusion_matrix(pred["labels"], pred["preds"], class_names, out_dir / f"confusion_{tag}.png", f"{tag} confusion")
    plot_reliability_diagram(bins, ece, out_dir / f"reliability_{tag}.png", tag)
    return summary


def load_checkpoint(cfg, ckpt_path, num_classes, device):
    """Rebuild the model from the config and load saved weights (no need to download pretrained weights again)."""
    cfg = copy.deepcopy(cfg)
    cfg["model"]["pretrained"] = False
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(cfg, num_classes).to(device)
    model.load_state_dict(ckpt["model_state"])
    return model.eval(), ckpt


# ----------------------------------------------------------------------------------------------
# ID evaluation of one run (no PlantDoc)
# ----------------------------------------------------------------------------------------------
def evaluate_id_run(cfg, seed: int, bundle=None) -> dict:
    """Evaluate the saved best checkpoint of (config, seed) on the ID TEST set and merge into metrics.json."""
    set_seed(seed)
    device = get_device()
    bundle = bundle or prepare_data(cfg, verbose=False)
    out = run_dir(cfg, seed)
    if not (out / "best.pt").exists():
        raise FileNotFoundError(f"No checkpoint at {out / 'best.pt'}; train this run first.")
    model, ckpt = load_checkpoint(cfg, out / "best.pt", bundle.num_classes, device)
    hc = resolve_high_cost(cfg, bundle.class_names)
    pred = predict(model, make_loaders(bundle, cfg, seed)["test"], device)
    id_metrics = full_metrics(pred, bundle.class_names, hc, cfg["eval"]["ece_bins"], out, "id_test")
    save_logits(pred, bundle.splits["test"]["path"], out, "id_test")
    # ID-VALIDATION logits too (the split model selection and calibration are allowed to use); never PlantDoc here.
    save_logits(predict(model, make_loaders(bundle, cfg, seed)["val"], device), bundle.splits["val"]["path"], out, "id_val")

    m, e = cfg["model"], cfg["eval"]
    uses_text = m.get("modality", "image") in ("text", "both")
    updates = {
        "experiment": cfg["experiment_name"], "seed": seed, "config_hash": config_hash(cfg),
        "smoke": cfg["smoke"]["enabled"], "modality": m.get("modality", "image"),
        "fusion": m.get("fusion", "concat") if m.get("modality") == "both" else None,
        "backbone": m["name"], "text_mode": cfg["text"]["mode"] if uses_text else None,
        "best_epoch": ckpt["epoch"], "val_macro_f1": ckpt["val_macro_f1"],
        "high_cost_classes_used": [bundle.class_names[i] for i in hc],
        "params": count_parameters(model),
        "latency_ms": measure_latency_all(model, cfg["data"]["image_size"], e["latency_warmup"], e["latency_runs"],
                                          cfg["text"] if uses_text else None),
        "id_test": id_metrics,
    }
    merged = merge_into_json(out / "metrics.json", updates)
    print(f"[seed {seed}] {cfg['experiment_name']} ID macro-F1 {id_metrics['macro_f1']:.4f}")
    return merged


def evaluate_run(cfg, seed: int, bundle=None) -> dict:
    """Phase 1 convenience: ID evaluation, then the shifted set (which is guarded and logged)."""
    from .shifted import add_shifted_to_run          # lazy: PlantDoc code is loaded only here
    bundle = bundle or prepare_data(cfg, verbose=False)
    evaluate_id_run(cfg, seed, bundle)
    return add_shifted_to_run(cfg, seed, bundle)


# ----------------------------------------------------------------------------------------------
# Aggregation over seeds
# ----------------------------------------------------------------------------------------------
def _ms(vals):
    """Mean and sample std (ddof=1). The std is NaN with fewer than two values."""
    v = np.array(vals, dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan")
    return float(v.mean()), (float(v.std(ddof=1)) if len(v) > 1 else float("nan"))


def load_runs(cfg, experiment: str) -> list:
    """All metrics.json of one experiment, from local results or the uploaded Phase 1 copy."""
    return [load_json(f) for f in sorted(runs_root(cfg, experiment).glob("seed_*/metrics.json"))]


def aggregate_runs(cfg) -> pd.DataFrame:
    """Phase 1 table: one experiment, mean +/- std over seeds, with achieved-vs-target."""
    runs = load_runs(cfg, cfg["experiment_name"])
    if not runs:
        raise FileNotFoundError("No metrics.json found - run evaluation first.")
    tg = cfg["eval"]["targets"]

    def row(name, key_fn, target=None, higher_better=True):
        m, s = _ms([key_fn(r) for r in runs])
        met = "" if target is None else ("yes" if (m >= target if higher_better else m <= target) else "NO")
        return dict(metric=name, mean=m, std=s, target=target, met=met)

    rows = []
    for split, label in (("id_test", "ID"), ("shifted_test", "Shifted")):
        if not all(split in r for r in runs):
            continue
        rows += [row(f"{label} macro F1", lambda r, s=split: r[s]["macro_f1"],
                     tg["shifted_macro_f1"] if split == "shifted_test" else None),
                 row(f"{label} high-cost macro recall", lambda r, s=split: r[s]["high_cost_macro_recall"], tg["high_cost_recall"]),
                 row(f"{label} ECE", lambda r, s=split: r[s]["ece"], tg["ece"], higher_better=False),
                 row(f"{label} accuracy", lambda r, s=split: r[s]["accuracy"])]
    if all("shifted_test" in r for r in runs):
        rows += [row("Drop in macro F1 (ID - shifted)", lambda r: r["id_to_shifted_drop"]["macro_f1"]),
                 row("Drop in high-cost recall (ID - shifted)", lambda r: r["id_to_shifted_drop"]["high_cost_macro_recall"])]
    rows += [row("Params (M)", lambda r: r["params"]["total"] / 1e6, tg["params_m"], higher_better=False),
             row("CPU latency (ms, batch 1)", lambda r: r["latency_ms"]["cpu"]["mean_ms"], tg["latency_ms"], higher_better=False)]
    table = pd.DataFrame(rows)
    table["n_seeds"] = len(runs)
    table["seeds"] = ",".join(str(r["seed"]) for r in runs)
    table.to_csv(results_dir(cfg) / f"summary_{cfg['experiment_name']}.csv", index=False)
    return table


def format_table(table: pd.DataFrame) -> str:
    """Pretty 'mean +/- std' text table."""
    out = table.copy()
    out["value"] = [f"{m:.4f} +/- {s:.4f}" if s == s else f"{m:.4f}" for m, s in zip(out["mean"], out["std"])]
    return out[["metric", "value", "target", "met"]].to_string(index=False)


def select_best(rows: list, params_budget: float, latency_target_ms: float):
    """Pick the variant with the best mean ID-VALIDATION macro F1 that fits the budgets.

    RULE, written before any results exist:
      candidates = variants with params <= params_budget AND mean CPU latency <= latency_target_ms
      winner     = candidate with the highest mean val_macro_f1 (ID validation, NOT test, NOT shifted)
      ties       = first listed variant (the control), so a tie never counts as evidence for a change
    Each row is a dict with keys: variant, val_macro_f1, params, cpu_latency_ms.
    Shifted metrics are never an input. Returns (winner name or None, candidate rows).
    """
    ok = [r for r in rows if r["params"] <= params_budget and r["cpu_latency_ms"] <= latency_target_ms
          and r["val_macro_f1"] == r["val_macro_f1"]]
    if not ok:
        return None, []
    best = max(ok, key=lambda r: r["val_macro_f1"])                  # max() keeps the first of equal values
    return best["variant"], ok


def group_table(cfg, experiments: list, control: str) -> pd.DataFrame:
    """One row per variant. ID metrics always; shifted columns only where the shifted set was scored.

    The 'vs control' columns compare with the control's seed-to-seed std. A difference smaller than that std is
    noise, not evidence; the table says so in the `verdict` column.
    """
    ctrl_runs = load_runs(cfg, control)
    c_id_mean, c_id_std = _ms([r["id_test"]["macro_f1"] for r in ctrl_runs])
    c_sh = [r["shifted_test"]["macro_f1"] for r in ctrl_runs if "shifted_test" in r]
    c_sh_mean, c_sh_std = _ms(c_sh)
    rows = []
    for exp in experiments:
        runs = load_runs(cfg, exp)
        if not runs:
            rows.append(dict(variant=exp, n_seeds=0, note="not run yet"))
            continue
        hashes = {r["config_hash"] for r in runs}
        assert len(hashes) == 1, f"{exp}: seeds were run with different configs ({hashes}); re-run them"
        id_mf = _ms([r["id_test"]["macro_f1"] for r in runs])
        id_hc = _ms([r["id_test"]["high_cost_macro_recall"] for r in runs])
        id_ece = _ms([r["id_test"]["ece"] for r in runs])
        val = _ms([r["val_macro_f1"] for r in runs])
        lat = _ms([r["latency_ms"]["cpu"]["mean_ms"] for r in runs])
        row = dict(variant=exp, n_seeds=len(runs), modality=runs[0].get("modality"), fusion=runs[0].get("fusion"),
                   backbone=runs[0].get("backbone"), text_mode=runs[0].get("text_mode"),
                   val_macro_f1_mean=val[0], id_macro_f1_mean=id_mf[0], id_macro_f1_std=id_mf[1],
                   id_high_cost_recall_mean=id_hc[0], id_high_cost_recall_std=id_hc[1],
                   id_ece_mean=id_ece[0], id_ece_std=id_ece[1],
                   params_m=_ms([r["params"]["total"] / 1e6 for r in runs])[0],
                   cpu_latency_ms_mean=lat[0], cpu_latency_ms_std=lat[1])
        delta = id_mf[0] - c_id_mean
        row["delta_id_macro_f1_vs_control"] = delta
        row["control_id_macro_f1_std"] = c_id_std
        row["verdict_id"] = ("control" if exp == control else
                             "cannot judge: needs >= 2 seeds for the control" if c_id_std != c_id_std else
                             "within noise (|delta| < control std)" if abs(delta) < c_id_std else
                             "better than control by more than control std" if delta > 0 else
                             "worse than control by more than control std")
        # verdict_practical: ADDED AFTER SEEING the Phase 2 results (an analysis choice, not pre-registered).
        # Phase 2 showed some deltas larger than the tiny control std but too small to matter in practice (ID macro F1
        # is ~0.996 for every image model). A change counts only if it beats the noise AND is at least min_effect.
        # verdict_id above is unchanged, so both readings stay visible side by side.
        min_effect = cfg["eval"]["min_effect"]
        row["min_effect"] = min_effect
        row["verdict_practical"] = ("control" if exp == control else
                                    "cannot judge: needs >= 2 seeds for the control" if c_id_std != c_id_std else
                                    "within noise / below practical size"
                                    if not (abs(delta) > c_id_std and abs(delta) >= min_effect) else
                                    "better than control (beyond noise and practical size)" if delta > 0 else
                                    "worse than control (beyond noise and practical size)")
        if all("shifted_test" in r for r in runs):
            sh = _ms([r["shifted_test"]["macro_f1"] for r in runs])
            shhc = _ms([r["shifted_test"]["high_cost_macro_recall"] for r in runs])
            sece = _ms([r["shifted_test"]["ece"] for r in runs])
            sdelta = sh[0] - c_sh_mean if c_sh else float("nan")
            row.update(shifted_macro_f1_mean=sh[0], shifted_macro_f1_std=sh[1],
                       shifted_high_cost_recall_mean=shhc[0], shifted_high_cost_recall_std=shhc[1],
                       shifted_ece_mean=sece[0], shifted_ece_std=sece[1],
                       delta_shifted_macro_f1_vs_control=sdelta, control_shifted_macro_f1_std=c_sh_std)
        else:
            row["note"] = "shifted set not scored yet (run --shifted once)"
        rows.append(row)
    return pd.DataFrame(rows)


def sanity_warnings(tbl: pd.DataFrame, control: str) -> list:
    """Plain-language warnings written into the report. They never change any number."""
    msgs = []
    by = {r["variant"]: r for _, r in tbl.iterrows() if r.get("n_seeds", 0)}
    if "a1_text_only" in by and by["a1_text_only"]["id_macro_f1_mean"] >= 0.90:
        msgs.append("WARNING: text alone nearly solves the task (ID macro F1 >= 0.90). The notes may leak the label; "
                    "re-check the symptom bank and the note writer before trusting any fusion result.")
    if "a1_image_text_full" in by and "a0_image_only" in by:
        ctrl = by["a0_image_only"]
        gain = by["a1_image_text_full"]["id_macro_f1_mean"] - ctrl["id_macro_f1_mean"]
        std = ctrl["id_macro_f1_std"]
        if std != std:
            msgs.append(f"Only one seed so far: the image+text vs image-only gain ({gain:+.4f}) cannot be judged "
                        "against noise. Run all seeds before reading anything into it.")
        elif gain < 0:
            msgs.append(f"Image+text is WORSE than image-only on ID by {-gain:.4f} macro F1.")
        elif gain < std:
            msgs.append(f"Image+text beats image-only on ID by only {gain:.4f}, which is less than one std "
                        f"({std:.4f}). That is not evidence of a gain.")
    return msgs


def write_group_outputs(cfg, group: str, tbl: pd.DataFrame, control: str) -> None:
    """CSV table plus bar charts with error bars (ID macro F1, and shifted macro F1 when scored)."""
    rdir = results_dir(cfg)
    tbl.to_csv(rdir / f"ablation_{group}.csv", index=False)
    ok = tbl[tbl["n_seeds"] > 0]
    if ok.empty:
        return
    bar_with_errors(list(ok["variant"]), ok["id_macro_f1_mean"], ok["id_macro_f1_std"],
                    rdir / f"ablation_{group}_id_macro_f1.png", f"{group} ID test macro F1 (mean +/- std)", "macro F1")
    if "shifted_macro_f1_mean" in ok and ok["shifted_macro_f1_mean"].notna().any():
        bar_with_errors(list(ok["variant"]), ok["shifted_macro_f1_mean"], ok["shifted_macro_f1_std"],
                        rdir / f"ablation_{group}_shifted_macro_f1.png",
                        f"{group} shifted (PlantDoc) macro F1 (mean +/- std)", "macro F1")


def print_group_report(cfg, group: str, experiments: list, control: str, budgets: dict) -> pd.DataFrame:
    """Print the group table, the rule-based pick (ID validation only), and the sanity warnings."""
    tbl = group_table(cfg, experiments, control)
    write_group_outputs(cfg, group, tbl, control)
    cols = [c for c in ["variant", "n_seeds", "val_macro_f1_mean", "id_macro_f1_mean", "id_macro_f1_std",
                        "id_high_cost_recall_mean", "id_ece_mean", "params_m", "cpu_latency_ms_mean",
                        "delta_id_macro_f1_vs_control", "verdict_id", "verdict_practical",
                        "shifted_macro_f1_mean",
                        "shifted_macro_f1_std", "shifted_high_cost_recall_mean", "shifted_high_cost_recall_std",
                        "shifted_ece_mean", "shifted_ece_std",
                        "delta_shifted_macro_f1_vs_control"] if c in tbl.columns]
    print(f"\n=== {group} (control: {control}) ===")
    print(tbl[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    cands = [dict(variant=r["variant"], val_macro_f1=r["val_macro_f1_mean"], params=r["params_m"] * 1e6,
                  cpu_latency_ms=r["cpu_latency_ms_mean"]) for _, r in tbl.iterrows() if r.get("n_seeds", 0)]
    winner, _ = select_best(cands, budgets["params"], budgets["latency"])
    print(f"select_best (ID validation macro F1, within budget): {winner}")
    for msg in sanity_warnings(tbl, control):
        print(msg)
    return tbl


# ----------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------
def _cli():
    from .plan import PLAN_PATH, BASE_PATH, experiment_config, experiments_to_run, groups_to_run, load_plan
    from .shifted import add_shifted_to_run

    ap = argparse.ArgumentParser(description="Evaluate runs. Shifted (PlantDoc) scoring is a separate, explicit step.")
    ap.add_argument("--config", default=None, help="base config (default: baseline.yaml, or ablation_base.yaml with --ablation)")
    ap.add_argument("--plan", default=PLAN_PATH)
    ap.add_argument("--ablation", help="A1 | A2 | A3 | A4 | all  (ablation mode)")
    ap.add_argument("--seeds", type=int, nargs="*", help="override the config seeds")
    ap.add_argument("--smoke", action="store_true", help="smoke results only (results/smoke)")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--previous-results", default=None, help="folder with the uploaded Phase 1 results")
    ap.add_argument("--shifted", action="store_true", help="score the PlantDoc set ONCE per run (explicit)")
    ap.add_argument("--repeat-reason", default=None, help="needed to score a run's shifted set again (logged)")
    ap.add_argument("--report", action="store_true", help="print group tables and plots (no scoring)")
    a = ap.parse_args()

    if a.ablation is None:                                   # Phase 1 mode
        cfg = load_config(a.config or "configs/baseline.yaml")
        if a.smoke:
            cfg = apply_smoke_overrides(cfg)
        bundle = prepare_data(cfg, verbose=False)
        for sd in a.seeds or cfg["seeds"]:
            evaluate_run(cfg, sd, bundle)
        print(format_table(aggregate_runs(cfg)))
        return

    plan = load_plan(a.plan)
    base = a.config or BASE_PATH
    groups = groups_to_run(plan, a.ablation)
    budgets = dict(params=plan["budgets"]["params_m"] * 1e6, latency=plan["budgets"]["cpu_latency_ms"])
    if a.shifted:                                             # each experiment once, even if two groups share it
        for exp in experiments_to_run(plan, groups):
            for sd in a.seeds or load_config(base)["seeds"]:
                cfg = experiment_config(base, plan, exp, smoke=a.smoke, previous_results=a.previous_results,
                                        pretrained=not a.no_pretrained)
                if not (run_dir(cfg, sd) / "metrics.json").exists():
                    print(f"[skip] {exp} seed {sd}: no ID metrics yet, train and evaluate first")
                    continue
                bundle = prepare_data(cfg, verbose=False)
                add_shifted_to_run(cfg, sd, bundle, a.repeat_reason)
    if a.report or not a.shifted:
        for g in groups:
            experiments = plan["groups"][g]["experiments"]
            control = plan["groups"][g]["control"]
            cfg = experiment_config(base, plan, control, smoke=a.smoke, previous_results=a.previous_results)
            print_group_report(cfg, g, experiments, control, budgets)

if __name__ == "__main__":
    _cli()
