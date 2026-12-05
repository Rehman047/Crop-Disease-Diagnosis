"""Text-reliability sweep (Phase 3, step 8). ID TEST set only: PlantDoc is never loaded here.

Question: how much does a fused model depend on the farmer's note, and at what note quality does the text stop
helping and start hurting compared with an image-only model?

Conditions (all on the ID TEST images, deterministic notes, fixed seeds):
  wrong sweep    p_symptom_wrong in {0, .15, .3, .5, .75, 1} with p_symptom_missing = 0.2
  missing sweep  p_symptom_missing in {0, .2, .5, .8, 1} with p_symptom_wrong = 0.15
  empty          no note at all
  mismatched     each image gets the note of a DIFFERENT random image of ANOTHER class (fixed seed)
Notes come from the same TextSource as in training, with only the p_* settings changed on a COPY of the text config:
training notes and stored configs are never touched.

Speed: the image half of a model does not depend on the note. So the image features are extracted ONCE per
(model, seed) and only the text encoder + fusion head are re-run per condition. tests/test_text_sweep.py checks that
this gives exactly the logits of the full forward pass. All sweep models use concat fusion, which makes this valid.

`evaluate_condition` is reusable: Phase 4 can pass any (ids, mask) tensors, for example other note corruptions.

Outputs: results/efficiency/text_sweep.csv (one row per model, seed, condition), text_sweep_summary.csv (mean +/- std),
text_sweep_statements.txt (computed crossing points), text_sweep_*.png.
Usage:  python -m src.text_sweep [--smoke] [--base cfg.yaml] [--previous-results DIR] [--winner-source NAME]
"""
import argparse
import copy
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .data import LeafDataset, _loader, build_transforms, prepare_data
from .evaluate import _ms, load_checkpoint
from .metrics import classification_metrics, expected_calibration_error, resolve_high_cost
from .plan import BASE_PATH, PLAN_PATH, experiment_config, load_plan
from .quantize import EFFICIENCY_PATH, load_efficiency
from .text import TextSource, encode_note
from .utils import get_device, load_json, results_dir, runs_root, set_seed

DEFAULT_WRONG, DEFAULT_MISSING = 0.15, 0.2        # the training / evaluation noise level (configs/ablation_base.yaml)


# ----------------------------------------------------------------------------------------------
# Notes for each condition
# ----------------------------------------------------------------------------------------------
def text_tensors(df: pd.DataFrame, mapping, text_cfg: dict, source=None):
    """(ids [N,T,G], mask [N,T]) for every row of df. Deterministic: the same inputs always give the same notes."""
    src = source or TextSource(text_cfg, mapping, train=False)
    ids, masks = [], []
    for r in df.itertuples():
        i, m, _ = src(r.crop, r.condition, r.path)
        ids.append(i)
        masks.append(m)
    return torch.stack(ids), torch.stack(masks)


def modified_text_cfg(base: dict, wrong: float, missing: float) -> dict:
    """A COPY of the text config with other symptom-noise rates (the original is never modified)."""
    cfg = copy.deepcopy(base)
    cfg["p_symptom_wrong"], cfg["p_symptom_missing"] = wrong, missing
    return cfg


def empty_tensors(n: int, text_cfg: dict):
    ids, mask = encode_note("", text_cfg)
    return ids.expand(n, -1, -1).clone(), mask.expand(n, -1).clone()


def mismatch_pairs(labels: np.ndarray, seed: int) -> np.ndarray:
    """For each row i, the index of a random row j of a DIFFERENT class. Fixed seed -> same pairing for every model."""
    rng = np.random.RandomState(seed)
    out = np.empty(len(labels), dtype=int)
    for i, y in enumerate(labels):
        out[i] = rng.choice(np.flatnonzero(labels != y))
    return out


def mismatched_tensors(df: pd.DataFrame, mapping, text_cfg: dict, seed: int):
    """Row i receives the (default-noise) note that belongs to row j = another image of another class."""
    pairs = mismatch_pairs(df["label"].to_numpy(), seed)
    donor = df.iloc[pairs].reset_index(drop=True)                    # rows whose notes are borrowed
    return text_tensors(donor, mapping, text_cfg)


def build_conditions(df, mapping, base_text_cfg: dict, ts: dict) -> list:
    """[(name, kind, parameter, ids, mask)]. Identical (wrong, missing) pairs are generated once."""
    conds, cache = [], {}

    def notes(w, m):
        if (w, m) not in cache:
            cache[(w, m)] = text_tensors(df, mapping, modified_text_cfg(base_text_cfg, w, m))
        return cache[(w, m)]
    for w in ts["wrong_rates"]:
        conds.append((f"wrong_{w}", "wrong", w, *notes(w, ts["wrong_sweep_missing"])))
    for m in ts["missing_rates"]:
        conds.append((f"missing_{m}", "missing", m, *notes(ts["missing_sweep_wrong"], m)))
    conds.append(("empty", "empty", None, *empty_tensors(len(df), base_text_cfg)))
    conds.append(("mismatched", "mismatched", None, *mismatched_tensors(df, mapping, base_text_cfg, ts["mismatch_seed"])))
    return conds


# ----------------------------------------------------------------------------------------------
# Evaluation (reusable)
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def image_features(model, loader, device):
    """Pooled image features and labels for a loader of images (no notes involved)."""
    model.eval()
    feats, labels = [], []
    for b in loader:
        feats.append(torch.flatten(model.pool(model.features(b["image"].to(device))), 1).cpu())
        labels.append(b["label"])
    return torch.cat(feats), torch.cat(labels).numpy()


@torch.no_grad()
def logits_from_features(model, img, ids, mask, device, batch: int = 256):
    """Same logits as model(images, ids, mask), starting from precomputed image features (concat fusion)."""
    model.eval()
    if model.has_text and model.fusion != "concat":
        raise NotImplementedError("the feature shortcut is valid for concat fusion only")
    out = []
    for s in range(0, len(img), batch):
        x = img[s:s + batch].to(device)
        if model.has_text:
            x = torch.cat([x, model.text(ids[s:s + batch].to(device), mask[s:s + batch].to(device))], 1)
        out.append(model.classifier(model.dropout(x)).float().cpu())
    return torch.cat(out)


def evaluate_condition(model, img, ids, mask, labels, hc_idx, class_names, n_bins, device) -> dict:
    """ID macro F1, high-cost macro recall and ECE for one set of notes. Reusable by Phase 4."""
    probs = torch.softmax(logits_from_features(model, img, ids, mask, device), 1).numpy()
    summary, _ = classification_metrics(labels, probs.argmax(1), class_names, hc_idx)
    ece, _ = expected_calibration_error(probs, labels, n_bins)
    return dict(macro_f1=summary["macro_f1"], high_cost_recall=summary["high_cost_macro_recall"], ece=ece)


# ----------------------------------------------------------------------------------------------
# Run
# ----------------------------------------------------------------------------------------------
def run_model_seed(exp, cfg, seed, bundle, conds, device) -> list:
    """All conditions for one (model, seed). The image-only reference is evaluated once and repeated per condition."""
    path = runs_root(cfg) / f"seed_{seed}" / "best.pt"
    if not path.exists():
        print(f"[skip] {exp} seed {seed}: no checkpoint at {path}")
        return []
    set_seed(seed)
    model, _ = load_checkpoint(cfg, path, bundle.num_classes, device)
    test = bundle.splits["test"]
    ds = LeafDataset(test, bundle.pv_root, build_transforms(cfg["data"]["image_size"], train=False), text=None)
    img, labels = image_features(model, _loader(ds, cfg, shuffle=False, seed=seed), device)
    hc = resolve_high_cost(cfg, bundle.class_names)
    rows = []
    for name, kind, param, ids, mask in (conds if model.has_text else conds[:1]):
        r = evaluate_condition(model, img, ids, mask, labels, hc, bundle.class_names, cfg["eval"]["ece_bins"], device)
        if not model.has_text:                                   # image-only: the note is ignored, one value for all
            name, kind, param = "image_only", "image_only", None
        rows.append(dict(model=exp, seed=seed, condition=name, kind=kind, param=param, **r))
    return rows


def crossing_statement(summary: pd.DataFrame, model: str, ref_name: str, ref_mean: float, ref_std: float,
                       min_effect: float = 0.002) -> dict:
    """Wrong-symptom rate at which `model` drops below the image-only reference, from the measured grid.

    A crossing is REPORTED only when the model is below the reference by more than twice the combined std (model and
    reference, over seeds) AND by at least `min_effect` (eval.min_effect): the same "beats the noise and is big enough" rule
    the tables use. Otherwise the statement says "within noise" and `crossing` is None. WHY: with three seeds a gap of
    0.001 is not evidence of anything, and a crossing "found" inside the noise would be a story told about a number.
    The estimate is a linear interpolation, so it is only as fine as the grid (it is stated together with the bracket).
    """
    s = summary[(summary["model"] == model) & (summary["kind"] == "wrong")].sort_values("param")
    x, y = s["param"].to_numpy(float), s["macro_f1_mean"].to_numpy(float)
    if len(x) == 0:                                                      # an image-only model has no wrong-symptom rows
        return dict(model=model, crossing=None, text=f"{model}: has no wrong-symptom sweep rows (image-only model, or not evaluated).")
    sd = s["macro_f1_std"].to_numpy(float) if "macro_f1_std" in s else np.zeros(len(s))
    sd = np.nan_to_num(sd)
    gap, noise = ref_mean - y, np.sqrt(sd ** 2 + float(np.nan_to_num(ref_std)) ** 2)
    real = np.flatnonzero((gap > 2 * noise) & (gap >= min_effect))        # clearly below the reference
    if len(real) == 0:
        worst = int(np.argmin(y))
        text = (f"{model}: no crossing below {ref_name} (mean macro F1 {ref_mean:.4f}) is distinguishable from noise at any "
                f"tested wrong-symptom rate up to {x[-1]:.2f} (lowest value {y[worst]:.4f}, gap {gap[worst]:+.4f}; needs "
                f"> 2 std = {2 * noise[worst]:.4f} and >= {min_effect}): within noise.")
        return dict(model=model, crossing=None, text=text)
    k = int(real[0])
    above = np.flatnonzero(y[:k] >= ref_mean)
    if len(above) == 0:
        text = f"{model}: is already below {ref_name} ({ref_mean:.4f}) with no wrong symptoms ({y[0]:.4f})."
        return dict(model=model, crossing=0.0, text=text)
    a = int(above[-1])                                                   # last grid point still at/above the reference
    b = a + 1
    est = x[a] + (y[a] - ref_mean) / (y[a] - y[b]) * (x[b] - x[a])
    text = (f"{model}: drops below {ref_name} (mean macro F1 {ref_mean:.4f}, std {ref_std:.4f}) between wrong-symptom "
            f"rates {x[a]:.2f} and {x[b]:.2f}; linear interpolation puts the crossing near {est:.2f} "
            f"(clearly below by {x[k]:.2f}: gap {gap[k]:+.4f} > 2 std and >= {min_effect}).")
    return dict(model=model, crossing=float(est), text=text)


def plot_sweeps(summary: pd.DataFrame, ref: dict, out):
    """One figure per sweep (3 metrics side by side) and one for the empty / mismatched conditions."""
    metrics = [("macro_f1", "ID macro F1"), ("high_cost_recall", "ID high-cost recall"), ("ece", "ID ECE")]
    colours = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ee7fac"]
    models = [m for m in summary["model"].unique() if m != ref["name"]]
    for kind, xlabel in (("wrong", "p_symptom_wrong (share of notes that describe another disease)"),
                         ("missing", "p_symptom_missing (share of notes with no symptom)")):
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
        for ax, (m, label) in zip(axes, metrics):
            ax.grid(color="#e6e6e6", lw=0.6)
            for c, model in zip(colours, models):
                s = summary[(summary["model"] == model) & (summary["kind"] == kind)].sort_values("param")
                ax.plot(s["param"], s[f"{m}_mean"], "-o", color=c, lw=1.6, ms=5, label=model)
                ax.fill_between(s["param"], s[f"{m}_mean"] - s[f"{m}_std"].fillna(0),
                                s[f"{m}_mean"] + s[f"{m}_std"].fillna(0), color=c, alpha=0.15, lw=0)
            ax.axhline(ref[m], color="#555555", ls="--", lw=1.2, label=f"{ref['name']} (reference)")
            ax.set_xlabel(xlabel, fontsize=8)
            ax.set_ylabel(label)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        axes[0].legend(fontsize=7, frameon=False)
        fig.suptitle(f"Text-reliability sweep, {kind} symptoms (ID test, mean +/- std over seeds)", fontsize=11)
        fig.tight_layout()
        fig.savefig(out / f"text_sweep_{kind}.png", dpi=150)
        plt.close(fig)
    special = summary[summary["kind"].isin(["empty", "mismatched"])]
    if len(special):
        fig, ax = plt.subplots(figsize=(8, 4.6))
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        w = 0.8 / max(len(models), 1)
        for i, (c, model) in enumerate(zip(colours, models)):
            s = special[special["model"] == model].set_index("kind").reindex(["empty", "mismatched"])
            ax.bar(np.arange(2) + i * w, s["macro_f1_mean"], w, yerr=s["macro_f1_std"].fillna(0), color=c, label=model,
                   capsize=2)
        ax.axhline(ref["macro_f1"], color="#555555", ls="--", lw=1.2, label=f"{ref['name']} (reference)")
        ax.set_xticks(np.arange(2) + w * (len(models) - 1) / 2)
        ax.set_xticklabels(["empty note", "note of another class"])
        ax.set_ylabel("ID macro F1")
        ax.legend(fontsize=7, frameon=False)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        fig.tight_layout()
        fig.savefig(out / "text_sweep_special.png", dpi=150)
        plt.close(fig)


def run(plan, eff, base, smoke=False, previous_results=None, winner_source=None, seeds=None) -> pd.DataFrame:
    ts = eff["text_sweep"]
    ref_name = ts["reference"]
    names = ["a1_image_text_full", "a4_mobilenet_v3_small", "e1_distill_mobilenet"]
    probe = experiment_config(base, plan, ref_name, smoke, previous_results, pretrained=False)
    op = results_dir(probe) / "operating_point.json"
    winner_source = winner_source or (load_json(op).get("winner_fp32_source") if op.exists() else None)
    if winner_source:
        names.append(winner_source)
    else:
        print("[note] no operating_point.json yet: the operating-point winner's FP32 source is not in this sweep.")
    names = [n for n in dict.fromkeys(names) if n != ref_name]   # drop duplicates; the reference is added separately
    bundle = prepare_data(probe, verbose=False)
    device = get_device()
    t0 = time.time()
    conds = build_conditions(bundle.splits["test"], bundle.mapping, probe["text"], ts)
    print(f"built {len(conds)} note conditions for {len(bundle.splits['test'])} ID-test images "
          f"in {time.time() - t0:.0f}s (PlantDoc is not used here)")
    jobs = [(e, s) for e in [ref_name] + names for s in (seeds or ts["seeds"] or probe["seeds"])]
    rows, durations = [], []
    for i, (exp, sd) in enumerate(jobs, 1):
        t1 = time.time()
        cfg = experiment_config(base, plan, exp, smoke, previous_results, pretrained=False)
        rows += run_model_seed(exp, cfg, sd, bundle, conds, device)
        durations.append(time.time() - t1)
        print(f"[{i}/{len(jobs)}] {exp} seed {sd}: {durations[-1]:.0f}s | ETA {sum(durations) / len(durations) * (len(jobs) - i) / 60:.1f} min")
    df = pd.DataFrame(rows)
    out = results_dir(probe) / "efficiency"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "text_sweep.csv", index=False)

    agg = []
    for (model, cond, kind), g in df.groupby(["model", "condition", "kind"], dropna=False, sort=False):
        a = dict(model=model, condition=cond, kind=kind, param=g["param"].iloc[0], n_seeds=len(g))
        for m in ("macro_f1", "high_cost_recall", "ece"):
            a[f"{m}_mean"], a[f"{m}_std"] = _ms(g[m])
        agg.append(a)
    summary = pd.DataFrame(agg)
    summary.to_csv(out / "text_sweep_summary.csv", index=False)

    ref_row = summary[summary["model"] == ref_name].iloc[0]
    ref = dict(name=ref_name, macro_f1=ref_row["macro_f1_mean"], high_cost_recall=ref_row["high_cost_recall_mean"],
               ece=ref_row["ece_mean"])
    statements = [crossing_statement(summary, m, ref_name, ref["macro_f1"], ref_row["macro_f1_std"],
                                    probe["eval"]["min_effect"])
                  for m in names if m != ref_name]
    (out / "text_sweep_statements.txt").write_text("\n".join(s["text"] for s in statements) + "\n")
    (out / "text_sweep_statements.json").write_text(json.dumps(statements, indent=2))
    plot_sweeps(summary, ref, out)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print()
    for s in statements:
        print(s["text"])
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Text-reliability sweep on the ID test set (never PlantDoc).")
    ap.add_argument("--efficiency", default=EFFICIENCY_PATH)
    ap.add_argument("--plan", default=PLAN_PATH)
    ap.add_argument("--base", default=BASE_PATH)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--previous-results", default=None)
    ap.add_argument("--winner-source", default=None, help="FP32 source of the operating-point winner (default: read operating_point.json)")
    ap.add_argument("--seeds", type=int, nargs="*")
    a = ap.parse_args()
    run(load_plan(a.plan), load_efficiency(a.efficiency), a.base, a.smoke, a.previous_results, a.winner_source, a.seeds)
