"""Stress tests on the clean ID-TEST set (Phase 4B). REPORTING ONLY: nothing here selects, tunes or calibrates. PlantDoc is not read.

Settings: configs/stress.yaml (pre-registered). Image stress = 12 families x severity 1-5 + composites, each family marked SEEN
(used in A5 training) or HELD-OUT; text stress = typos, slang, paraphrase (a NEW phrase bank), truncation, missing, empty,
mismatched, contradictory, very long; combined worst case = severe composite damage + a mismatched note.
A fixed class-stratified subsample of ID-test is used (config), and every model sees exactly the same transformed images and notes.
Temperatures come from calibration (lab data); the table shows before and after.

The text notes are SYNTHETIC and circular (made from templates by class): text-stress conclusions are about the robustness of this
synthetic channel, not about real farmer notes. Image-only designs ignore the note, so they are shown as flat lines.

Usage:  python -m src.stress --base <cfg.yaml> [--designs ...] [--smoke]
"""
import argparse
import hashlib
import random
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import torch

from .calibrate import ece, softmax
from .corruptions import (_hash_int, all_levels, apply_any, load_corruption_config, load_hard_config,
                          load_stress_config, make_replacer)
from .text import CONTEXT_PHRASES, NoteWriter, TextSource, encode_note, stable_seed


# ----------------------------------------------------------------------------------------------
# Subsample and image transforms
# ----------------------------------------------------------------------------------------------
def subsample_test(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Class-stratified fixed subset of ID-test: per class, first k by sha1(seed:path), k so the total is about `images`."""
    n, seed = cfg["test_subsample"]["images"], cfg["test_subsample"]["seed"]
    per = max(1, int(np.ceil(n / df["label"].nunique())))
    keep = []
    for _, g in df.groupby("label"):
        keep += sorted(g["path"], key=lambda p: hashlib.sha1(f"{seed}:{p}".encode()).hexdigest())[:per]
    return df[df["path"].isin(keep)].reset_index(drop=True)


def family_transform(family: str, severity: int, cfg: dict, levels: dict, hard_cfg: dict, replacer=None):
    """pre_transform(img, path) for one (family, severity). Deterministic per (path, family, severity)."""
    pairs = cfg["composite_pairs"]

    def f(img, path):
        seed = _hash_int(path, cfg["seed"], family, severity)
        if family == "background_replacement":
            ex = cfg["extra_ops"]["background_replacement"]
            replacer.cfg = dict(replacer.cfg, blur_radius=(ex["blur_radius"][severity - 1],) * 2,
                                procedural_share=ex["procedural_share"][severity - 1])
            replacer.rng = random.Random(seed)
            return replacer(img, path)
        if family == "composite":
            a, b = pairs[seed % len(pairs)]
            return apply_any(apply_any(img, a, severity, seed, levels), b, severity, seed + 1, levels)
        return apply_any(img, family, severity, seed, levels)
    return f


def is_seen(family: str, design: str, cfg: dict) -> str:
    if family in cfg["seen_by_model"]:
        return "seen" if design in cfg["seen_by_model"][family] else "held-out"
    if family == "composite":
        return "seen" if all(m in cfg["seen"] for p in cfg["composite_pairs"] for m in p) else "held-out"   # held-out if any member is
    return "seen" if family in cfg["seen"] else "held-out"


# ----------------------------------------------------------------------------------------------
# Text perturbations
# ----------------------------------------------------------------------------------------------
class PerturbedText:
    """A TextSource-like callable (crop, condition, path) -> (ids, mask, info) that perturbs the clean note."""

    def __init__(self, kind, severity, base: TextSource, text_cfg: dict, mapping, cfg: dict, bank_old: str, df: pd.DataFrame):
        self.kind, self.sev, self.base, self.text_cfg, self.cfg = kind, severity, base, text_cfg, cfg
        clean = dict(text_cfg, p_symptom_missing=0.0, p_symptom_wrong=0.0, p_typo=0.0, p_word_drop=0.0, mode="full")
        self.writer_new = NoteWriter(clean, mapping, bank_old)
        # NEW sentences: the stress bank has 3 phrases per condition (the training loader demands >= 4), so load it directly.
        with open(cfg["text"]["phrase_bank"]) as f:
            self.writer_new.bank = {str(c).lower(): [str(x) for x in v] for c, v in yaml.safe_load(f)["conditions"].items()}
        self.writer_old = NoteWriter(clean, mapping, bank_old)
        self.writer_missing = NoteWriter(dict(clean, p_symptom_missing=1.0), mapping, bank_old)
        self.donor = {}
        if kind == "mismatched":
            from .text_sweep import mismatch_pairs
            d = df.reset_index(drop=True)
            self.donor = {d.loc[i, "path"]: d.loc[j] for i, j in enumerate(mismatch_pairs(d["label"].to_numpy(), cfg["text"]["mismatched_seed"]))}

    def _note(self, crop, condition, path) -> str:
        rng = random.Random(stable_seed(path, self.kind, self.sev, self.cfg["seed"]))
        clean = self.base(crop, condition, path)[2]["note"]
        k, t = self.kind, self.cfg["text"]
        if k == "typos":
            p = t["typos"]["p_per_word"][self.sev - 1]
            out = []
            for w in clean.split():
                if len(w) >= 4 and rng.random() < p:
                    i = rng.randrange(len(w) - 1)
                    w = w[:i] + w[i + 1] + w[i] + w[i + 2:] if rng.random() < 0.5 else w[:i] + w[i + 1:]
                out.append(w)
            return " ".join(out)
        if k == "slang":
            p = t["slang"]["p_per_word"][self.sev - 1]
            return " ".join(t["slang"]["map"].get(w, w) if rng.random() < p else w for w in clean.split())
        if k == "paraphrase":
            return self.writer_new.write(crop, condition, rng)["note"]
        if k == "truncation":
            return " ".join(clean.split()[: t["truncation"]["keep_words"][self.sev - 1]])
        if k == "missing":
            return self.writer_missing.write(crop, condition, rng)["note"]
        if k == "contradictory":
            true_note = self.writer_old.write(crop, condition, rng)["note"]
            wrong = self.writer_old._wrong_condition(crop, condition, rng)
            return true_note + " " + (rng.choice(self.writer_old.bank[wrong]) if wrong else "")
        if k == "very_long":
            filler = " ".join(rng.choice(CONTEXT_PHRASES) for _ in range(t["very_long"]["filler_words"] // 5 + 1)).split()
            return " ".join(filler[: t["very_long"]["filler_words"]]) + " " + clean
        raise KeyError(k)

    def __call__(self, crop, condition, path):
        if self.kind == "empty":
            ids, mask = encode_note("", self.text_cfg)
            return ids, mask, dict(note="")
        if self.kind == "mismatched":
            r = self.donor[path]
            return self.base(r["crop"], r["condition"], r["path"])
        note = self._note(crop, condition, path)
        ids, mask = encode_note(note, self.text_cfg)
        return ids, mask, dict(note=note)


# ----------------------------------------------------------------------------------------------
# Evaluation of several models on one loader
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def multi_logits(models: dict, loader) -> tuple:
    """{name: logits} for every model on the same batches (images decoded once). models: name -> (model, device)."""
    from .model import forward_batch
    out = {n: [] for n in models}
    labels = []
    for b in loader:
        for n, (m, dev) in models.items():
            lg = forward_batch(m.eval(), b, dev)
            out[n].append((lg[0] if isinstance(lg, tuple) else lg).float().cpu())
        labels.append(b["label"])
    return {n: torch.cat(v).numpy().astype(np.float64) for n, v in out.items()}, torch.cat(labels).numpy()


def row_metrics(logits, y, T, hc_idx) -> dict:
    from .metrics import macro_f1
    out = {}
    for when, t in (("before", 1.0), ("after", T)):
        p = softmax(logits, t)
        pred = p.argmax(1)
        hc = [c for c in np.unique(y) if c in set(hc_idx)]
        out[f"macro_f1_{when}"] = macro_f1(y, pred)
        out[f"high_cost_recall_{when}"] = float(np.mean([(pred[y == c] == c).mean() for c in hc])) if hc else float("nan")
        out[f"ece_{when}"] = ece(p, y)
        out[f"accuracy_{when}"] = float((pred == y).mean())
    return out


def build_loader(bundle, run_cfg, df, pre=None, text=None, seed=0):
    from .data import LeafDataset, _loader, build_transforms
    return _loader(LeafDataset(df, bundle.pv_root, build_transforms(run_cfg["data"]["image_size"], train=False), text, pre_transform=pre),
                   run_cfg, shuffle=False, seed=seed)


def plot_severity(df: pd.DataFrame, out: Path, metric: str = "macro_f1_after"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fams = sorted(df["family"].unique())
    fig, axes = plt.subplots(3, 5, figsize=(18, 9), sharey=True)
    for ax, f in zip(axes.ravel(), fams):
        for d, g in df[df["family"] == f].groupby("design"):
            g = g.sort_values("severity")
            ax.plot(g["severity"], g[metric], "-o", ms=3, label=d)
        ax.set_title(f"{f} [{df[df['family'] == f]['status'].iloc[0]}]", fontsize=8)
        ax.set_xlabel("severity")
    axes.ravel()[0].legend(fontsize=6)
    fig.suptitle(f"{metric} vs severity on the ID-test subsample (reporting only)")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def main():
    import yaml

    from .data import prepare_data
    from .logits_inventory import hc_indices, load_model, load_temps
    from .plan import BASE_PATH, PLAN_PATH, experiment_config, load_plan
    from .utils import results_dir
    ap = argparse.ArgumentParser(description="Image and text stress tests on the ID-test subsample (reporting only).")
    ap.add_argument("--base", default=BASE_PATH)
    ap.add_argument("--plan", default=PLAN_PATH)
    ap.add_argument("--designs", nargs="*", help="default: members of the report set plus a0_image_only and a1_image_text_full")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--previous-results", default=None)
    ap.add_argument("--families", nargs="*")
    a = ap.parse_args()
    cfg, corr, hard = load_stress_config(), load_corruption_config(), load_hard_config()
    levels, plan = all_levels(corr, cfg), load_plan(a.plan)
    cfg0 = experiment_config(a.base, plan, "a0_image_only", a.smoke, a.previous_results, pretrained=False)
    res = results_dir(cfg0)
    temps, hc = load_temps(res), hc_indices(res)
    seed = a.seed if a.seed is not None else cfg["seeds"][0]
    if a.designs:
        designs = a.designs
    else:
        from .hc_adjust import report_set
        rules = yaml.safe_load(open("configs/final_plan_rules.yaml"))["final_plan_rules"]
        names = report_set(res)
        designs = sorted({m.split("@")[0] for n in names for e in [rules["ensembles"].get(n.replace("+flip", ""))] if e for m in e["members"]}
                         | {n.replace("+flip", "") for n in names if n.replace("+flip", "") not in rules["ensembles"]})
    bundle = prepare_data(cfg0, verbose=False, plantdoc_listing=False)
    test = subsample_test(bundle.splits["test"], cfg)
    if a.smoke:
        test = test.iloc[:40]
    models, run_cfgs = {}, {}
    for d in designs:
        m, dev, c = load_model(d, seed, a.base, plan, a.smoke, a.previous_results)
        models[d], run_cfgs[d] = (m, dev), c
    fused = [d for d in designs if run_cfgs[d]["model"].get("modality", "image") in ("both", "text")]
    ref = run_cfgs[designs[0]]
    replacer = make_replacer(bundle, corr["background_replacement"], test["path"], hard)
    text_base = TextSource(ref["text"], bundle.mapping, train=False)
    out = res / "stress"
    out.mkdir(exist_ok=True)
    rows = []
    for fam in (a.families or cfg["families"]):                      # ---- image stress
        for sev in cfg["severities"]:
            loader = build_loader(bundle, ref, test, family_transform(fam, sev, cfg, levels, hard, replacer), text_base)
            lg, y = multi_logits(models, loader)
            for d in designs:
                rows.append(dict(family=fam, severity=sev, design=d, seed=seed, status=is_seen(fam, d, cfg),
                                 **row_metrics(lg[d], y, temps.get(f"{d}@{seed}", 1.0), hc)))
        print(f"[stress] image family {fam} done", flush=True)
    img = pd.DataFrame(rows)
    img.to_csv(out / "image_stress.csv", index=False)
    clean_loader = build_loader(bundle, ref, test, None, text_base)
    lg, y = multi_logits(models, clean_loader)
    pd.DataFrame([dict(design=d, seed=seed, **row_metrics(lg[d], y, temps.get(f"{d}@{seed}", 1.0), hc)) for d in designs]).to_csv(out / "clean_subsample.csv", index=False)
    if len(img):
        s = img.assign(status=img["status"]).groupby(["design", "status", "severity"])[["macro_f1_after", "high_cost_recall_after", "ece_after"]].mean().reset_index()
        s.to_csv(out / "image_stress_seen_vs_heldout.csv", index=False)
        plot_severity(img, out / "image_stress.png")
    trows = []                                                       # ---- text stress (fused designs; image-only are flat)
    kinds = cfg["text"]["conditions"]
    nsev = {"typos": 4, "slang": 2, "truncation": 4}
    for kind in kinds:
        for sev in range(1, nsev.get(kind, 1) + 1):
            text = PerturbedText(kind, sev, text_base, ref["text"], bundle.mapping, cfg, ref["text"]["bank_path"], test)
            lg, y = multi_logits(models, build_loader(bundle, ref, test, None, text))
            for d in designs:
                trows.append(dict(condition=kind, severity=sev, design=d, seed=seed, text_design=d in fused,
                                  **row_metrics(lg[d], y, temps.get(f"{d}@{seed}", 1.0), hc)))
        print(f"[stress] text condition {kind} done", flush=True)
    pd.DataFrame(trows).to_csv(out / "text_stress.csv", index=False)
    wc = cfg["combined_worst_case"]                                  # ---- combined worst case
    text = PerturbedText("mismatched", 1, text_base, ref["text"], bundle.mapping, cfg, ref["text"]["bank_path"], test)
    lg, y = multi_logits(models, build_loader(bundle, ref, test, family_transform(wc["image"][0], wc["image"][1], cfg, levels, hard, replacer), text))
    pd.DataFrame([dict(case="composite_sev5+mismatched_note", design=d, seed=seed, **row_metrics(lg[d], y, temps.get(f"{d}@{seed}", 1.0), hc))
                  for d in designs]).to_csv(out / "combined_worst_case.csv", index=False)
    print(f"stress tests written to {out} (ID-test subsample of {len(test)} images, seed {seed}; reporting only)")


if __name__ == "__main__":
    main()
