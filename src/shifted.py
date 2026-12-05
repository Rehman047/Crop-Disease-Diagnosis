"""PlantDoc = the SHIFTED TEST SET. The only module that builds PlantDoc image loaders for scoring.

Training code never imports this file (tests/test_isolation.py checks it). Rules enforced here:
  1. Each (experiment, seed) is scored ONCE. A second scoring needs --repeat-reason, which is logged.
  2. Only checkpoints that were selected on ID-validation macro F1 are scored.
  3. Every scoring is appended to results/shifted_access_log.csv BEFORE the scoring runs.

WHY the once-rule: PlantDoc is the evidence for the robustness claim. Each extra look, even an innocent one,
turns the number into a number selected from several tries. The rule makes that visible.
"""
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from .data import LeafDataset, _loader, build_transforms, plantdoc_class_folders, prepare_data
from .evaluate import full_metrics, load_checkpoint, predict
from .metrics import resolve_high_cost
from .text import TextSource, write_audit_csv
from .utils import config_hash, get_device, git_commit, load_json, results_dir, run_dir, save_json

ACCESS_LOG = "shifted_access_log.csv"
LOG_COLUMNS = ["timestamp", "checkpoint", "seed", "experiment", "config_hash", "n_images", "git_commit", "reason"]


# ----------------------------------------------------------------------------------------------
# Access log and the once-rule
# ----------------------------------------------------------------------------------------------
def _read_access_logs(cfg) -> pd.DataFrame:
    """Rows from the local log AND from the uploaded Phase 1 log (paths.previous_results).

    WHY both: on a fresh Kaggle session the local log is empty, but the Phase 1 shifted scores were already
    reported from the uploaded copy. Ignoring that copy would let the baseline be scored a second time.
    """
    paths = [results_dir(cfg) / ACCESS_LOG]
    prev = cfg["paths"].get("previous_results")
    if prev:
        paths.append(Path(prev) / ACCESS_LOG)
    frames = [pd.read_csv(p, dtype=str) for p in paths if p.exists()]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=LOG_COLUMNS)


def check_shifted_once(cfg, seed: int, reason=None) -> int:
    """Refuse a second scoring of (experiment, seed) unless a reason is given. Returns the number of prior scorings.

    DEVIATION from the brief, on purpose: the key is (experiment, seed), not (experiment, seed, config_hash).
    If the key included the hash, a small config edit (for example a changed comment-free setting) would reopen
    the shifted set for an experiment that was already reported. The hash is still logged for traceability.
    """
    log = _read_access_logs(cfg)
    prior = log[(log["experiment"] == cfg["experiment_name"]) & (log["seed"].astype(str) == str(seed))]
    if len(prior) and not reason:
        raise RuntimeError(
            f"The shifted set was already scored for {cfg['experiment_name']} seed {seed} ({len(prior)} time(s)). "
            "PlantDoc is reported once. To score again anyway, pass --repeat-reason '<why>' (it is logged).")
    return len(prior)


def _append_access_log(cfg, row: dict) -> None:
    path = results_dir(cfg) / ACCESS_LOG
    old = pd.read_csv(path, dtype=str) if path.exists() else pd.DataFrame(columns=LOG_COLUMNS)
    pd.concat([old, pd.DataFrame([row])], ignore_index=True).reindex(columns=LOG_COLUMNS).to_csv(path, index=False)


# ----------------------------------------------------------------------------------------------
# Loader
# ----------------------------------------------------------------------------------------------
def build_shifted_test(bundle, cfg, seed: int = 0):
    """PlantDoc images for the intersection classes -> (dataframe, DataLoader). There is NO train/val variant.

    Labels use the SAME class ids as PlantVillage (via the saved class mapping). Text notes are deterministic,
    with the same noise rules as the ID test set.
    """
    folders = plantdoc_class_folders(bundle.plantdoc_root, cfg["data"]["plantdoc_dirs"])
    rows = []
    for r in bundle.mapping.itertuples():
        for folder in r.plantdoc_folders.split(";"):
            rows += [dict(path=p, label=r.class_id, class_name=r.class_name, crop=r.crop, condition=r.condition)
                     for p in folders[folder]]
    df = pd.DataFrame(rows)
    if cfg["smoke"]["enabled"]:
        df = df.sample(min(len(df), cfg["smoke"]["n_shifted_images"]), random_state=cfg["split_seed"]).reset_index(drop=True)
    modality = cfg["model"].get("modality", "image")
    transform = build_transforms(cfg["data"]["image_size"], train=False) if modality in ("image", "both") else None
    text = TextSource(cfg["text"], bundle.mapping, train=False) if modality in ("text", "both") else None
    ds = LeafDataset(df, bundle.plantdoc_root, transform, text)
    return df, _loader(ds, cfg, shuffle=False, seed=seed)


# ----------------------------------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------------------------------
def score_shifted(model, ckpt_path, cfg, bundle, seed: int, selected_on, reason=None, device=None) -> dict:
    """Score the shifted set once for ANY model object (FP32 or INT8). Guarded and logged.

    Both the FP32 and the INT8 paths go through this one function, so the guard, the log row (experiment, checkpoint
    path, config hash, git commit) and the outputs (per-class CSV, reliability bins, plots) are identical.
    `selected_on` is what the checkpoint's selection was based on; only ID-validation macro F1 is accepted.
    `device`: INT8 models must run on the CPU even when a GPU exists.
    """
    if selected_on != "id_val_macro_f1":
        raise RuntimeError("Refusing to touch the shifted set: this checkpoint was not selected on ID validation macro F1.")
    check_shifted_once(cfg, seed, reason)
    df, loader = build_shifted_test(bundle, cfg, seed)
    if cfg["model"].get("modality", "image") in ("text", "both"):   # audit: exactly the notes the model will see
        (results_dir(cfg) / "text").mkdir(exist_ok=True)
        write_audit_csv(df, cfg["text"], bundle.mapping,
                        results_dir(cfg) / "text" / f"notes_shifted_{cfg['text']['mode']}.csv")
    # Log BEFORE scoring, so a crash mid-scoring still leaves a record that the set was touched.
    _append_access_log(cfg, dict(timestamp=dt.datetime.now().isoformat(timespec="seconds"),
                                 checkpoint=str(ckpt_path), seed=seed, experiment=cfg["experiment_name"],
                                 config_hash=config_hash(cfg), n_images=len(df), git_commit=git_commit(),
                                 reason=reason or ""))
    pred = predict(model, loader, device or get_device())
    hc = resolve_high_cost(cfg, bundle.class_names)
    return full_metrics(pred, bundle.class_names, hc, cfg["eval"]["ece_bins"], run_dir(cfg, seed), "shifted")


def evaluate_shifted(model, ckpt_path, cfg, bundle, seed: int, reason=None) -> dict:
    """Score the shifted set once for a model loaded from a standard FP32 checkpoint (Phase 1-2 behaviour)."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    return score_shifted(model, ckpt_path, cfg, bundle, seed, ckpt.get("selected_on"), reason)


def _store_shifted(metrics: dict, shifted: dict, reason, out) -> dict:
    """Merge a shifted score into metrics.json, keeping a superseded score instead of overwriting it."""
    if "shifted_test" in metrics:
        metrics.setdefault("shifted_test_superseded", []).append(dict(metrics.pop("shifted_test"), reason=reason))
    metrics["shifted_test"] = shifted
    metrics["id_to_shifted_drop"] = {k: metrics["id_test"][k] - shifted[k]
                                     for k in ("macro_f1", "macro_recall", "high_cost_macro_recall", "accuracy")}
    save_json(metrics, out / "metrics.json")
    return metrics


def add_shifted_to_run(cfg, seed: int, bundle, reason=None) -> dict:
    """Score one finished run on the shifted set and merge the result into its metrics.json.

    Resumable: if the run already has shifted_test and no reason is given, nothing is scored.
    """
    out = run_dir(cfg, seed)
    metrics = load_json(out / "metrics.json")
    if "shifted_test" in metrics and not reason:
        print(f"[skip] {cfg['experiment_name']} seed {seed}: shifted set already scored (see metrics.json)")
        return metrics
    model, _ = load_checkpoint(cfg, out / "best.pt", bundle.num_classes, get_device())
    shifted = evaluate_shifted(model, out / "best.pt", cfg, bundle, seed, reason)
    metrics = _store_shifted(metrics, shifted, reason, out)
    print(f"[shifted] {cfg['experiment_name']} seed {seed}: macro-F1 {shifted['macro_f1']:.4f}")
    return metrics


def add_shifted_to_int8_run(src_cfg, source: str, seed: int, bundle, eff: dict, reason=None) -> dict:
    """Score one INT8 model (q1_int8_<source>, seed) on the shifted set, through the same guard and log."""
    from .quantize import ARTIFACT, load_int8, quantized_config     # lazy: only the scoring entry point needs it
    cfg = quantized_config(src_cfg, source, eff)
    out = run_dir(cfg, seed)
    metrics = load_json(out / "metrics.json")
    if "shifted_test" in metrics and not reason:
        print(f"[skip] {cfg['experiment_name']} seed {seed}: shifted set already scored (see metrics.json)")
        return metrics
    # The INT8 model inherits its selection from the FP32 source checkpoint (ID-val macro F1); read it from there.
    src_ckpt = torch.load(load_json(out / "quantization.json")["source_checkpoint"], map_location="cpu",
                          weights_only=True)
    shifted = score_shifted(load_int8(out / ARTIFACT), out / ARTIFACT, cfg, bundle, seed,
                            src_ckpt.get("selected_on"), reason, device=torch.device("cpu"))
    metrics = _store_shifted(metrics, shifted, reason, out)
    print(f"[shifted] {cfg['experiment_name']} seed {seed}: macro-F1 {shifted['macro_f1']:.4f}")
    return metrics


def planned_new_scorings(plan, eff, base, seeds, smoke, previous_results, sources=None) -> list:
    """The (experiment, seed) pairs of the Phase 3 scoring: e1_distill_mobilenet and the INT8 copies. Nothing else."""
    from .plan import experiment_config
    from .quantize import q_name
    sources = sources or eff["quantize"]["sources"]
    cfg = experiment_config(base, plan, "e1_distill_mobilenet", smoke, previous_results, pretrained=False)
    seeds = seeds or cfg["seeds"]
    return [("e1_distill_mobilenet", None, sd) for sd in seeds] + [(q_name(s), s, sd) for s in sources for sd in seeds]


def score_new_designs(base, plan_path, eff_path, seeds, smoke, previous_results, sources, execute: bool) -> None:
    """Score the 15 new runs ONCE each. Prints the guard state first; without `execute` it changes nothing."""
    from .plan import experiment_config, load_plan
    from .quantize import load_efficiency
    plan, eff = load_plan(plan_path), load_efficiency(eff_path)
    planned = planned_new_scorings(plan, eff, base, seeds, smoke, previous_results, sources)
    cfg0 = experiment_config(base, plan, "e1_distill_mobilenet", smoke, previous_results, pretrained=False)
    log = _read_access_logs(cfg0)
    before = len(pd.read_csv(results_dir(cfg0) / ACCESS_LOG)) if (results_dir(cfg0) / ACCESS_LOG).exists() else 0
    print(f"Access log lines before: {before} (guard also reads {len(log)} line(s) from local + previous results)")
    rows, todo = [], []
    for exp, src, sd in planned:
        done = ((log["experiment"] == exp) & (log["seed"].astype(str) == str(sd))).any()
        has = (results_dir(cfg0) / "runs" / exp / f"seed_{sd}" / "metrics.json").exists()   # no mkdir
        status = "REFUSED: already in the log" if done else ("skipped: no ID metrics yet" if not has else "will score")
        rows.append(dict(experiment=exp, seed=sd, status=status))
        if status == "will score":
            todo.append((exp, src, sd))
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"Expected log lines after scoring: {before + len(todo)}")
    if not execute:
        print("\nDRY RUN: nothing was scored. Re-run with --yes-score-once to score each pending run exactly once.")
        return
    bundle = prepare_data(cfg0, verbose=False)
    for exp, src, sd in todo:
        if src is None:
            add_shifted_to_run(experiment_config(base, plan, exp, smoke, previous_results, pretrained=False), sd, bundle)
        else:
            add_shifted_to_int8_run(experiment_config(base, plan, src, smoke, previous_results, pretrained=False),
                                    src, sd, bundle, eff)
    after = len(pd.read_csv(results_dir(cfg0) / ACCESS_LOG))
    print(f"\nAccess log lines after: {after} (expected {before + len(todo)})")


# ----------------------------------------------------------------------------------------------
# PlantDoc analysis plots (Phase 1 content, moved here because they use PlantDoc images)
# ----------------------------------------------------------------------------------------------
def analyse_data(bundle, shifted_df: pd.DataFrame, cfg) -> pd.DataFrame:
    """Class distribution (train / val / test / PlantDoc), imbalance ratios, bar chart. Saved to results/."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rdir = results_dir(cfg)
    C = bundle.num_classes
    tab = pd.DataFrame({"class_name": bundle.class_names})
    for s, d in bundle.splits.items():
        tab[f"pv_{s}"] = np.bincount(d["label"], minlength=C)
    tab["plantdoc"] = np.bincount(shifted_df["label"], minlength=C)
    tab.to_csv(rdir / "class_distribution.csv", index=False)

    def ratio(counts):   # imbalance ratio = largest class / smallest NON-EMPTY class
        nz = counts[counts > 0]
        return float(nz.max() / nz.min()) if len(nz) else float("nan")
    imb = {"pv_train_imbalance_ratio": ratio(tab["pv_train"].values),
           "plantdoc_imbalance_ratio": ratio(tab["plantdoc"].values),
           "plantdoc_empty_classes": int((tab["plantdoc"] == 0).sum())}
    (rdir / "imbalance.json").write_text(json.dumps(imb, indent=2))

    fig, ax = plt.subplots(1, 2, figsize=(14, max(4, 0.28 * C)), sharey=True)
    y = np.arange(C)
    ax[0].barh(y, tab["pv_train"], color="tab:blue")
    ax[0].set_title(f"PlantVillage train (imbalance {imb['pv_train_imbalance_ratio']:.1f}x)")
    ax[1].barh(y, tab["plantdoc"], color="tab:orange")
    ax[1].set_title(f"PlantDoc shifted test (imbalance {imb['plantdoc_imbalance_ratio']:.1f}x)")
    ax[0].set_yticks(y)
    ax[0].set_yticklabels(bundle.class_names, fontsize=7)
    ax[0].invert_yaxis()
    for a in ax:
        a.set_xlabel("images")
    fig.tight_layout()
    fig.savefig(rdir / "class_distribution.png", dpi=150)
    plt.close(fig)
    return tab


def plot_shift_grid(bundle, shifted_df: pd.DataFrame, cfg, n_classes=6, n_per_side=3):
    """Same class, PlantVillage (left) vs PlantDoc (right): a visual of the domain shift."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rdir = results_dir(cfg)
    rng = np.random.RandomState(cfg["split_seed"])
    train = bundle.splits["train"]
    both = [c for c in range(bundle.num_classes)
            if (train["label"] == c).sum() >= n_per_side and (shifted_df["label"] == c).sum() >= n_per_side]
    chosen = rng.choice(both, size=min(n_classes, len(both)), replace=False) if both else []
    if len(chosen) == 0:
        print("[WARNING] no class has enough images in both datasets for the shift grid")
        return
    fig, axes = plt.subplots(len(chosen), 2 * n_per_side, figsize=(2.2 * 2 * n_per_side, 2.3 * len(chosen)))
    axes = np.atleast_2d(axes)
    for row, c in enumerate(chosen):
        for side, (df, root, tag) in enumerate([(train, bundle.pv_root, "PlantVillage"),
                                                (shifted_df, bundle.plantdoc_root, "PlantDoc")]):
            sel = df[df["label"] == c].sample(n_per_side, random_state=int(rng.randint(1e6)))
            for k, p in enumerate(sel["path"]):
                a = axes[row, side * n_per_side + k]
                a.imshow(Image.open(Path(root) / p).convert("RGB"))
                a.axis("off")
                if k == 0:
                    a.set_title(f"{tag}: {bundle.class_names[c]}", fontsize=7, loc="left")
    fig.tight_layout()
    fig.savefig(rdir / "shift_grid.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    from .plan import BASE_PATH, PLAN_PATH
    from .quantize import EFFICIENCY_PATH
    ap = argparse.ArgumentParser(description="Phase 3: score the NEW designs (e1 + INT8 copies) on PlantDoc, once each.")
    ap.add_argument("--score-new-designs", action="store_true", required=True)
    ap.add_argument("--yes-score-once", action="store_true", help="really score (otherwise a dry run that changes nothing)")
    ap.add_argument("--base", default=BASE_PATH)
    ap.add_argument("--plan", default=PLAN_PATH)
    ap.add_argument("--efficiency", default=EFFICIENCY_PATH)
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--sources", nargs="*", help="INT8 sources to score (default: all in configs/efficiency.yaml)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--previous-results", default=None, help="folder whose shifted_access_log.csv is also honoured")
    a = ap.parse_args()
    score_new_designs(a.base, a.plan, a.efficiency, a.seeds, a.smoke, a.previous_results, a.sources, a.yes_score_once)
