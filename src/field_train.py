"""Field fine-tuning (Phase 4C, a DISCLOSED EXTENSION). Recipes, inits and settings are pre-registered in configs/field_adapt.yaml.

Reads: the field TRAIN slice (fine-tuning) and VALIDATION slice (checkpoint selection) through src.field_data, plus the PlantVillage
TRAIN split. The field TEST slice cannot be loaded here (field_data refuses non-shifted callers) and this module never imports src.shifted.
Usage:  python -m src.field_train --grid            # 2 inits x 5 recipes at seed 42 (resumable)
        python -m src.field_train --run FA_img R1 --seeds 42 123 456
"""
import argparse
import copy
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, RandomSampler, WeightedRandomSampler

from .data import LeafDataset, build_transforms, prepare_data
from .field_data import load_slice
from .metrics import macro_f1
from .model import build_model, count_parameters, forward_batch
from .text import TextSource
from .utils import config_hash, get_device, runs_root, run_dir, save_json, seed_worker, set_seed

FIELD_ADAPT_PATH = "configs/field_adapt.yaml"
PATIENCE = 3                                  # configs/field_adapt.yaml: "patience 3 epochs" (written there as text)


def load_field_adapt(path: str = FIELD_ADAPT_PATH) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)["field_adapt"]


def run_name(init: str, recipe: str) -> str:
    return f"{init.lower()}_{recipe}"                         # fa_img_R1, fa_fused_R3


def field_config(base: str, plan: dict, init: str, recipe: str, fa: dict = None, smoke=False, previous_results=None) -> dict:
    """The config of one field run: the init's source experiment + the recipe's image size + (fused) crop-only notes."""
    from .plan import experiment_config
    fa = fa or load_field_adapt()
    spec, rec = fa["inits"][init], fa["recipes"][recipe]
    cfg = experiment_config(base, plan, spec["from"], smoke, previous_results, pretrained=False)
    cfg["experiment_name"] = run_name(init, recipe)
    cfg["data"]["image_size"] = rec["image_size"]
    if spec.get("text_mode"):
        cfg["text"]["mode"] = spec["text_mode"]                # crop_only: the crop name, never a symptom phrase
    cfg["field_adapt"] = dict(init=init, recipe=recipe, source=spec["from"], **rec)
    return cfg


# ----------------------------------------------------------------------------------------------
# What is trainable
# ----------------------------------------------------------------------------------------------
def set_trainable(model: nn.Module, kind: str) -> list:
    """`all` or `last_two_blocks`. Returns the list of frozen modules (their BatchNorm statistics must stay fixed)."""
    for p in model.parameters():
        p.requires_grad = True
    if kind == "all":
        return []
    if kind != "last_two_blocks":
        raise ValueError(f"unknown trainable kind {kind!r}")
    blocks = list(model.features.children())
    frozen = blocks[:-2]
    for m in frozen:
        for p in m.parameters():
            p.requires_grad = False
    return frozen


def train_mode(model: nn.Module, frozen: list) -> None:
    model.train()
    for m in frozen:
        m.eval()


# ----------------------------------------------------------------------------------------------
# Batches: field_fraction field images + the rest PlantVillage-train images
# ----------------------------------------------------------------------------------------------
def _concat(a: dict, b: dict) -> dict:
    out = {}
    for k in a:
        out[k] = torch.cat([a[k], b[k]]) if torch.is_tensor(a[k]) else list(a[k]) + list(b[k])
    return out


class MixedBatches:
    """One epoch of `steps` batches. Field part: class-balanced sampling with replacement. Lab part: uniform with replacement."""

    def __init__(self, field_ds, lab_ds, field_weights, n_field, n_lab, steps, workers, seed):
        g1, g2 = torch.Generator(), torch.Generator()
        g1.manual_seed(seed)
        g2.manual_seed(seed + 7919)
        self.steps = steps
        fs = WeightedRandomSampler(torch.as_tensor(field_weights, dtype=torch.double), steps * n_field, replacement=True, generator=g1)
        self.fl = DataLoader(field_ds, batch_size=n_field, sampler=fs, num_workers=workers, worker_init_fn=seed_worker, drop_last=True)
        self.ll = None
        if n_lab > 0:
            ls = RandomSampler(lab_ds, replacement=True, num_samples=steps * n_lab, generator=g2)
            self.ll = DataLoader(lab_ds, batch_size=n_lab, sampler=ls, num_workers=workers, worker_init_fn=seed_worker, drop_last=True)

    def __len__(self):
        return self.steps

    def __iter__(self):
        if self.ll is None:
            yield from self.fl
        else:
            for fb, lb in zip(self.fl, self.ll):
                yield _concat(fb, lb)


def class_balanced_weights(labels: np.ndarray) -> np.ndarray:
    """Each image's weight = 1 / (images of its class in the field TRAIN slice)."""
    counts = pd.Series(labels).value_counts()
    return np.array([1.0 / counts[l] for l in labels])


def field_frames(bundle, results) -> dict:
    """The two field slices a training or selection step may read (never `test`)."""
    return dict(train=load_slice("train", results), val=load_slice("val", results))


def build_data(bundle, cfg: dict, fa: dict, frames: dict, seed: int, epoch: int = 0) -> tuple:
    """(train batches for one epoch, field-validation loader, number of steps)."""
    from .augment import build_train_pipeline
    rec = cfg["field_adapt"]
    size = cfg["data"]["image_size"]
    B, workers = cfg["data"]["batch_size"], cfg["data"]["num_workers"]
    modality = cfg["model"].get("modality", "image")
    n_field = max(1, int(round(B * rec["field_fraction"])))
    n_lab = B - n_field
    steps = int(math.ceil(len(frames["train"]) / (B * rec["field_fraction"])))
    pre, tfm = build_train_pipeline(cfg["augment"]["settings"], size, False)          # photometric group; no background replacement
    text_tr = TextSource(cfg["text"], bundle.mapping, train=True) if modality == "both" else None
    text_ev = TextSource(cfg["text"], bundle.mapping, train=False) if modality == "both" else None
    field_ds = LeafDataset(frames["train"], bundle.plantdoc_root, tfm, text_tr, pre_transform=pre)
    lab_ds = LeafDataset(bundle.splits["train"], bundle.pv_root, tfm, text_tr, pre_transform=pre)
    train = MixedBatches(field_ds, lab_ds, class_balanced_weights(frames["train"]["label"].to_numpy()), n_field, n_lab,
                         steps, workers, seed * 1000 + epoch)
    val_ds = LeafDataset(frames["val"], bundle.plantdoc_root, build_transforms(size, False), text_ev)
    val = DataLoader(val_ds, batch_size=B, shuffle=False, num_workers=workers)
    return train, val, steps


@torch.no_grad()
def predict_logits(model, loader, device) -> tuple:
    model.eval()
    out, ys = [], []
    for b in loader:
        lg, _ = forward_batch(model, b, device)
        out.append(lg.float().cpu())
        ys.append(b["label"])
    return torch.cat(out).numpy(), torch.cat(ys).numpy()


def save_val_logits(model, loader, device, out: Path) -> None:
    """logits_field_val.npz and logits_field_val_flip.npz (the same images, horizontally flipped), for temperature and the final design."""
    paths = loader.dataset.df["path"].to_numpy().astype(str)
    lg, y = predict_logits(model, loader, device)
    model.eval()
    flip = []
    with torch.no_grad():
        for b in loader:
            fb = dict(b)
            fb["image"] = torch.flip(b["image"], dims=[3])
            flip.append(forward_batch(model, fb, device)[0].float().cpu())
    np.savez_compressed(out / "logits_field_val.npz", logits=lg.astype(np.float32), labels=y.astype(np.int64), paths=paths)
    np.savez_compressed(out / "logits_field_val_flip.npz", logits=torch.cat(flip).numpy().astype(np.float32), labels=y.astype(np.int64), paths=paths)


def train_run(base: str, plan: dict, init: str, recipe: str, seed: int, fa: dict = None, smoke=False, previous_results=None,
              bundle=None, force=False, epochs: int = None) -> dict:
    """Fine-tune one (init, recipe, seed) and keep the checkpoint with the best field-VALIDATION macro F1."""
    fa = fa or load_field_adapt()
    cfg = field_config(base, plan, init, recipe, fa, smoke, previous_results)
    out = run_dir(cfg, seed)
    if (out / "train_summary.json").exists() and not force:
        print(f"[skip] {cfg['experiment_name']} seed {seed}: already trained")
        return __import__("json").loads((out / "train_summary.json").read_text())
    from .utils import results_dir
    res = results_dir(cfg)
    bundle = bundle or prepare_data(cfg, verbose=False)
    frames = field_frames(bundle, res)
    set_seed(seed)
    device = get_device()
    use_amp = device.type == "cuda"
    src_cfg_name = cfg["field_adapt"]["source"]
    init_ckpt = runs_root(cfg, src_cfg_name) / f"seed_{seed}" / "best.pt"
    ck = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    model = build_model(cfg, bundle.num_classes)
    model.load_state_dict(ck["model_state"])
    model.to(device)
    frozen = set_trainable(model, fa["recipes"][recipe]["trainable"])
    com = fa["common"]
    epochs = epochs or com["epochs"]
    params = count_parameters(model)
    train0, val_loader, steps = build_data(bundle, cfg, fa, frames, seed, 0)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=fa["recipes"][recipe]["lr"], weight_decay=com["weight_decay"])
    total = steps * epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / max(total, 1))))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    crit = nn.CrossEntropyLoss(label_smoothing=com["label_smoothing"])
    save_json({**cfg, "_seed": seed, "_config_hash": config_hash(cfg), "_init_checkpoint": str(init_ckpt),
               "_split_sha1": __import__("src.field_split", fromlist=["x"]).sha1_of(res / "field_split.csv")}, out / "config_used.json")
    print(f"[{cfg['experiment_name']} seed {seed}] steps/epoch {steps}, trainable {params['trainable'] / 1e6:.2f}M of {params['total'] / 1e6:.2f}M, "
          f"field train/val {len(frames['train'])}/{len(frames['val'])}")
    best, best_ep, bad, curve = -1.0, -1, 0, []
    for ep in range(1, epochs + 1):
        t0 = time.time()
        train = train0 if ep == 1 else build_data(bundle, cfg, fa, frames, seed, ep)[0]
        train_mode(model, frozen)
        tot, n = 0.0, 0
        for batch in train:
            y = batch["label"].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                lg, _ = forward_batch(model, batch, device)
                loss = crit(lg.float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(y)
            n += len(y)
        lg, yv = predict_logits(model, val_loader, device)
        f1 = macro_f1(yv, lg.argmax(1))
        curve.append(dict(epoch=ep, train_loss=tot / max(n, 1), val_macro_f1=f1, seconds=time.time() - t0))
        print(f"  epoch {ep:02d} train_loss {tot / max(n, 1):.4f} field_val_macro_F1 {f1:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if f1 > best:
            best, best_ep, bad = f1, ep, 0
            torch.save({"model_state": copy.deepcopy(model.state_dict()), "class_names": bundle.class_names, "epoch": ep,
                        "val_macro_f1": f1, "seed": seed, "config_hash": config_hash(cfg), "selected_on": "field_val_macro_f1",
                        "field_adapt": cfg["field_adapt"]}, out / "best.pt")
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f"  early stopping at epoch {ep} (best epoch {best_ep})")
                break
        pd.DataFrame(curve).to_csv(out / "training_curve.csv", index=False)
    pd.DataFrame(curve).to_csv(out / "training_curve.csv", index=False)
    ck = torch.load(out / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state"])
    save_val_logits(model, val_loader, device, out)
    summary = dict(seed=seed, experiment=cfg["experiment_name"], init=init, recipe=recipe, image_size=cfg["data"]["image_size"],
                   best_epoch=best_ep, best_field_val_macro_f1=best, epochs_run=len(curve), params=params["total"],
                   params_m=params["total"] / 1e6, train_seconds=float(sum(c["seconds"] for c in curve)), smoke=bool(smoke))
    save_json(summary, out / "train_summary.json")
    save_json(dict(field_val_macro_f1=best), out / "metrics.json")
    return summary


def main():
    from .plan import BASE_PATH, PLAN_PATH, load_plan
    ap = argparse.ArgumentParser(description="Field fine-tuning (field TRAIN + validation slices; never the test slice).")
    ap.add_argument("--base", default=BASE_PATH)
    ap.add_argument("--plan", default=PLAN_PATH)
    ap.add_argument("--grid", action="store_true", help="the 10 pre-registered runs at seed 42")
    ap.add_argument("--run", nargs=2, metavar=("INIT", "RECIPE"))
    ap.add_argument("--seeds", type=int, nargs="*", default=[42])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=int, default=None, help="smoke only")
    ap.add_argument("--previous-results", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    plan, fa = load_plan(a.plan), load_field_adapt()
    jobs = [(i, r, 42) for i in fa["inits"] for r in fa["recipes"]] if a.grid else [(a.run[0], a.run[1], s) for s in a.seeds]
    if not jobs:
        raise SystemExit("give --grid or --run INIT RECIPE")
    bundle = None
    for init, recipe, seed in jobs:
        if bundle is None:
            from .plan import experiment_config
            c0 = experiment_config(a.base, plan, fa["inits"][init]["from"], a.smoke, a.previous_results, pretrained=False)
            bundle = prepare_data(c0, verbose=False)
        train_run(a.base, plan, init, recipe, seed, fa, a.smoke, a.previous_results, bundle, a.force, a.epochs)


if __name__ == "__main__":
    main()
