"""Logits inventory and (re)generation by INFERENCE (Phase 4B). Never trains. Never touches PlantDoc.

Every later Phase 4B step (temperature, "not sure", ensembles, selection, stress summaries) works on SAVED LOGITS, so one
file set per (design, seed) must exist and line up row by row:
    logits_id_val  logits_id_test  logits_val_distorted  logits_val_hard      (+ the same four with `_flip`)
Each .npz holds `logits`, `labels` and `paths` (the source-image ids). The flip view is the model applied to the
horizontally flipped final image tensor (after the corruption), so plain and flip rows are the same images.

Missing files are regenerated from best.pt (FP32) or int8_model.pt (INT8). Existing files are never overwritten, so the
Phase 4A logits stay as they were. The inventory checks: same row count and path order as the saved split, flip == plain
paths, and prints a table (design, seed, files, rows, checksum), saved as results/efficiency/logits_inventory.csv.

Also here: the calibration/check split of the validation images and the corruption-family label of every dval / hval row.

Usage:  python -m src.logits_inventory --base <cfg.yaml> [--designs ...] [--seeds ...] [--check-only] [--smoke]
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .calibrate import SETS, calibration_split, logits_path
from .corruptions import (distorted_assignment, distorted_val_loader, hard_assignment, hard_val_loader,
                          load_corruption_config, load_hard_config)

FILES = [f"{s}{f}" for s in SETS for f in ("", "_flip")]


# ----------------------------------------------------------------------------------------------
# Design names
# ----------------------------------------------------------------------------------------------
def parse_design(name: str):
    """'q2_int8_x' -> ('int8', 'q2', 'x'); an FP32 experiment -> ('fp32', None, name)."""
    for prefix in ("q1", "q2"):
        if name.startswith(f"{prefix}_int8_"):
            return "int8", prefix, name[len(f"{prefix}_int8_"):]
    return "fp32", None, name


def source_of(name: str) -> str:
    return parse_design(name)[2]


# ----------------------------------------------------------------------------------------------
# Validation split and family labels (saved-file based: no images needed)
# ----------------------------------------------------------------------------------------------
def validation_split(results, cal_cfg: dict):
    """(is_cal mask over the validation rows, val dataframe). Also writes results/splits/calibration_split.csv."""
    val = pd.read_csv(Path(results) / "splits" / "val.csv")
    s = cal_cfg["split"]
    is_cal = calibration_split(val["path"].to_numpy(), val["label"].to_numpy(), s["seed"], s["fraction_calibration"])
    out = Path(results) / "splits" / "calibration_split.csv"
    pd.DataFrame(dict(path=val["path"], label=val["label"], half=np.where(is_cal, "calibration", "check"))).to_csv(out, index=False)
    return is_cal, val


def family_labels(results, val: pd.DataFrame, corr_cfg: dict = None) -> dict:
    """Corruption family of every validation row for dval (type) and hval (family)."""
    corr_cfg = corr_cfg or load_corruption_config()
    hard = load_hard_config()
    return dict(val_distorted=np.array([distorted_assignment(p, corr_cfg)[0] for p in val["path"]]),
                val_hard=np.array([hard_assignment(p, hard)["family"] for p in val["path"]]))


def class_names(results) -> list:
    m = pd.read_csv(Path(results) / "class_mapping.csv").sort_values("class_id")
    return m["class_name"].tolist()


def hc_indices(results, baseline: str = "configs/baseline.yaml") -> list:
    """Indices of the (unchanged) high-cost classes that exist in the class list; absent names are reported and ignored."""
    import yaml
    wanted = yaml.safe_load(open(baseline))["eval"]["high_cost_classes"]
    names = class_names(results)
    idx = [names.index(n) for n in wanted if n in names]
    missing = [n for n in wanted if n not in names]
    if missing:
        print(f"[WARNING] high-cost classes not in the class list (ignored): {missing}")
    return idx


def load_temps(results) -> dict:
    import json
    return json.loads((Path(results) / "calibration" / "temperatures.json").read_text())


# ----------------------------------------------------------------------------------------------
# Inference (only used for MISSING files)
# ----------------------------------------------------------------------------------------------
def split_loader(bundle, run_cfg: dict, split: str, seed: int = 0):
    """Plain eval-transform loader over an ID split (no augmentation pipeline is built)."""
    from .data import LeafDataset, _loader, build_transforms
    from .text import TextSource
    modality = run_cfg["model"].get("modality", "image")
    transform = build_transforms(run_cfg["data"]["image_size"], train=False) if modality in ("image", "both") else None
    text = TextSource(run_cfg["text"], bundle.mapping, train=False) if modality in ("text", "both") else None
    return _loader(LeafDataset(bundle.splits[split], bundle.pv_root, transform, text), run_cfg, shuffle=False, seed=seed)


@torch.no_grad()
def predict_views(model, loader, device, views=("plain", "flip")) -> dict:
    """{'plain': logits, 'flip': logits, 'labels': labels} in ONE pass over the loader (same decoded images)."""
    from .model import forward_batch
    model.eval()
    out = {v: [] for v in views}
    labels = []
    for batch in loader:
        for v in views:
            b = dict(batch)
            if v == "flip":
                b["image"] = torch.flip(batch["image"], dims=[3])
            lg = forward_batch(model, b, device)
            out[v].append((lg[0] if isinstance(lg, tuple) else lg).float().cpu())
        labels.append(batch["label"])
    res = {v: torch.cat(out[v]).numpy() for v in views}
    res["labels"] = torch.cat(labels).numpy()
    return res


def load_model(design: str, seed: int, base: str, plan: dict, smoke=False, previous_results=None):
    """(model, device, run_cfg of the SOURCE experiment, bundle-independent info). FP32 from best.pt, INT8 from the artifact."""
    from .evaluate import load_checkpoint
    from .plan import experiment_config
    from .quantize import ARTIFACT, load_int8
    from .utils import get_device, runs_root
    kind, prefix, src = parse_design(design)
    cfg = experiment_config(base, plan, src, smoke, previous_results, pretrained=False)
    if kind == "fp32":
        dev = get_device()
        path = runs_root(cfg, design) / f"seed_{seed}" / "best.pt"
        n = len(torch.load(path, map_location="cpu", weights_only=True)["class_names"])
        model, _ = load_checkpoint(cfg, path, n, dev)
        return model, dev, cfg
    return load_int8(runs_root(cfg, design) / f"seed_{seed}" / ARTIFACT), torch.device("cpu"), cfg


def build_loader(tag: str, bundle, cfg: dict, corr_cfg: dict):
    if tag == "id_val":
        return split_loader(bundle, cfg, "val")
    if tag == "id_test":
        return split_loader(bundle, cfg, "test")
    if tag == "val_distorted":
        return distorted_val_loader(bundle, cfg, corr_cfg)
    if tag == "val_hard":
        return hard_val_loader(bundle, cfg, corr_cfg)
    raise KeyError(tag)


def save_npz(path: Path, logits, labels, paths):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, logits=logits.astype(np.float32), labels=labels.astype(np.int64), paths=np.asarray(list(paths)))


def ensure_design(results, design: str, seed: int, bundle, base: str, plan: dict, corr_cfg: dict, smoke=False,
                  previous_results=None) -> list:
    """Generate every missing file of (design, seed). Returns the list of tags that were generated."""
    todo = [t for t in SETS if not (logits_path(results, design, seed, t).exists() and logits_path(results, design, seed, t, True).exists())]
    done = []
    if not todo:
        return done
    model, dev, cfg = load_model(design, seed, base, plan, smoke, previous_results)
    for t in todo:
        have_plain = logits_path(results, design, seed, t).exists()
        loader = build_loader(t, bundle, cfg, corr_cfg)
        r = predict_views(model, loader, dev, ("flip",) if have_plain else ("plain", "flip"))
        paths = loader.dataset.df["path"].to_numpy()
        if not have_plain:
            save_npz(logits_path(results, design, seed, t), r["plain"], r["labels"], paths)
        save_npz(logits_path(results, design, seed, t, True), r["flip"], r["labels"], paths)
        done.append(t)
        print(f"[logits] {design} seed {seed}: generated {t} ({len(paths)} rows)")
    return done


# ----------------------------------------------------------------------------------------------
# Inventory and alignment checks
# ----------------------------------------------------------------------------------------------
def expected_paths(results, tag: str) -> np.ndarray:
    split = "test" if tag == "id_test" else "val"
    return pd.read_csv(Path(results) / "splits" / f"{split}.csv")["path"].to_numpy().astype(str)


def inventory(results, designs, seeds) -> pd.DataFrame:
    """One row per (design, seed): which files exist, rows, and whether paths line up with the saved split and with the flip view."""
    rows = []
    for d in designs:
        for s in seeds:
            row = dict(design=d, seed=s)
            problems = []
            for t in SETS:
                for flip in (False, True):
                    f = logits_path(results, d, s, t, flip)
                    key = f"{t}{'_flip' if flip else ''}"
                    if not f.exists():
                        row[key] = 0
                        continue
                    z = np.load(f, allow_pickle=True)
                    row[key] = len(z["labels"])
                    if not np.array_equal(z["paths"].astype(str), expected_paths(results, t)):
                        problems.append(f"{key}: paths differ from the saved split")
                    if flip and logits_path(results, d, s, t).exists():
                        zp = np.load(logits_path(results, d, s, t), allow_pickle=True)
                        if not (np.array_equal(zp["paths"], z["paths"]) and np.array_equal(zp["labels"], z["labels"])):
                            problems.append(f"{key}: rows differ from the plain view")
            row["complete"] = all(row.get(k, 0) > 0 for k in FILES)
            row["problems"] = "; ".join(problems)
            sums = [hashlib.sha1(logits_path(results, d, s, t, fl).read_bytes()).hexdigest()[:8] for t in SETS for fl in (False, True)
                    if logits_path(results, d, s, t, fl).exists()]
            row["checksum"] = hashlib.sha1("".join(sums).encode()).hexdigest()[:12]
            rows.append(row)
    return pd.DataFrame(rows)


def inventory_hash(table: pd.DataFrame) -> str:
    """Hash of the inventory content (design, seed, rows, checksums) for the frozen plan."""
    t = table[["design", "seed", "checksum"] + FILES].sort_values(["design", "seed"]).to_csv(index=False)
    return hashlib.sha1(t.encode()).hexdigest()


def main():
    from .data import prepare_data
    from .plan import BASE_PATH, PLAN_PATH, experiment_config, load_plan
    from .utils import results_dir
    ap = argparse.ArgumentParser(description="Inventory (and regenerate by inference) the logits files of the candidate designs.")
    ap.add_argument("--base", default=BASE_PATH)
    ap.add_argument("--plan", default=PLAN_PATH)
    ap.add_argument("--designs", nargs="*", help="default: the singles of configs/final_plan_rules.yaml that exist")
    ap.add_argument("--seeds", type=int, nargs="*", default=[42, 123, 456])
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--previous-results", default=None)
    a = ap.parse_args()
    import yaml
    rules = yaml.safe_load(open("configs/final_plan_rules.yaml"))["final_plan_rules"]
    plan, corr = load_plan(a.plan), load_corruption_config()
    cfg0 = experiment_config(a.base, plan, "a0_image_only", a.smoke, a.previous_results, pretrained=False)
    res = results_dir(cfg0)
    designs = a.designs or rules["singles"]
    if not a.check_only:
        bundle = prepare_data(cfg0, verbose=False, plantdoc_listing=False)
        for d in designs:
            for s in a.seeds:
                kind, prefix, src = parse_design(d)
                art = res / "runs" / d / f"seed_{s}" / ("int8_model.pt" if kind == "int8" else "best.pt")
                if not art.exists():
                    print(f"[skip] {d} seed {s}: {art.name} not found")
                    continue
                ensure_design(res, d, s, bundle, a.base, plan, corr, a.smoke, a.previous_results)
    from .calibrate import load_config
    is_cal, _ = validation_split(res, load_config())               # writes results/splits/calibration_split.csv (also by every later step)
    print(f"[split] results/splits/calibration_split.csv written: {int(is_cal.sum())} calibration rows, {int((~is_cal).sum())} check rows")
    tab = inventory(res, designs, a.seeds)
    (res / "efficiency").mkdir(exist_ok=True)
    tab.to_csv(res / "efficiency" / "logits_inventory.csv", index=False)
    print(tab.to_string(index=False))
    bad = tab[tab["problems"] != ""]
    if len(bad):
        raise SystemExit(f"ALIGNMENT PROBLEMS in {len(bad)} row(s): see the table above")
    print(f"\ninventory hash: {inventory_hash(tab)}")


if __name__ == "__main__":
    main()
