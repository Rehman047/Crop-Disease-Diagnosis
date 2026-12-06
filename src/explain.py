"""Explanations (Phase 4B): Grad-CAM on the image branch, the leaf-mass metric, and occlusion-based text attribution.
Reporting only. PlantDoc is not read. FP32 models only (gradients).

Grad-CAM: weights = mean gradient of the predicted-class logit over the last feature map of the trunk; CAM = ReLU(sum_k w_k A_k),
upsampled to the model input and scaled to [0, 1].
Leaf-mass metric: share of CAM mass inside the leaf (PlantVillage `segmented` mask, same resize and centre crop as the model input),
mean over the ID-test subsample. A model that looks at the background has a low value. Whatever comes out is reported.
Text attribution (fused designs): remove one word at a time from a note and measure the drop of the true-class probability;
aggregated by what the word belongs to (crop, stage, symptom, context). Modality dominance: how much the true-class probability falls
when the note is removed versus when the image is replaced by a heavily blurred grey-ish version.
Usage:  python -m src.explain --base <cfg.yaml> [--designs ...] [--smoke] [--skip-text]
"""
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image


class GradCAM:
    """Hook on `model.features` (the trunk); one call = one batch."""

    def __init__(self, model):
        self.model, self.fmap = model, None
        model.features.register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        self.fmap = out
        if out.requires_grad:
            out.retain_grad()

    def __call__(self, images, ids, mask, class_idx=None, size=None):
        self.model.zero_grad()
        images = images.clone().requires_grad_(True)
        # cuDNN RNN backward only works in training mode; the model stays in eval mode, so cuDNN is switched off for this
        # forward + backward only (the flag is restored on exit).
        with torch.backends.cudnn.flags(enabled=False):
            logits, _ = self.model(images, ids, mask)
            cls = logits.argmax(1) if class_idx is None else class_idx
            logits.gather(1, cls[:, None]).sum().backward()
        w = self.fmap.grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.fmap).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=size or images.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        mx = cam.flatten(1).max(1).values.clamp(min=1e-12)
        return (cam / mx[:, None, None]).detach(), logits.detach()


def leaf_mass(cam: np.ndarray, leaf: np.ndarray) -> float:
    """Share of CAM mass inside the leaf. cam, leaf: same-shaped 2-D arrays (leaf is 0/1)."""
    tot = float(cam.sum())
    return float((cam * leaf).sum() / tot) if tot > 1e-12 else float("nan")


def word_groups(note: str, crop: str, condition: str, bank: dict) -> list:
    """Label every word of a note: symptom (in a phrase of the TRUE condition), crop, stage, context, other."""
    from .text import CONTEXT_PHRASES, CROP_TEMPLATES, STAGE_PHRASES
    sym = {w for p in bank.get(condition, []) for w in p.split()}
    stage = {w for p in STAGE_PHRASES for w in p.split()}
    ctx = {w for p in CONTEXT_PHRASES for w in p.split()}
    cropw = {w for p in CROP_TEMPLATES for w in p.format(crop=crop).split()} | {crop}
    out = []
    for w in note.split():
        out.append("symptom" if w in sym and w not in stage | ctx | cropw else "crop" if w in cropw else "stage" if w in stage
                   else "context" if w in ctx else "other")
    return out


def eval_leaf_tf(image_size: int):
    from torchvision import transforms
    return transforms.Compose([transforms.Resize(int(round(image_size * 256 / 224))), transforms.CenterCrop(image_size)])


def gradcam_grid(model, dev, cases: list, size: int, text_cfg: dict, out_png, title: str):
    """cases: [(tag, PIL image, ids, mask)] -> grid PNG of image + Grad-CAM overlay; returns [(tag, predicted class, confidence)]."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cam = GradCAM(model)
    tfm = build_eval_transform(size)
    fig, ax = plt.subplots(4, 8, figsize=(20, 10))
    info = []
    for k, (tag, img, ids, mask) in enumerate(cases[:16]):
        x = tfm(img.convert("RGB"))[None].to(dev)
        cm, lg = cam(x, ids[None].to(dev), mask[None].to(dev), size=(size, size))
        p = torch.softmax(lg.float(), 1)[0]
        r, c = divmod(k, 4)
        base = np.asarray(eval_leaf_tf(size)(img.convert("RGB")))
        ax[r, 2 * c].imshow(base)
        ax[r, 2 * c + 1].imshow(base)
        ax[r, 2 * c + 1].imshow(cm[0].cpu().numpy(), cmap="jet", alpha=0.45)
        ax[r, 2 * c].set_title(tag, fontsize=7)
        ax[r, 2 * c + 1].set_title(f"pred {int(p.argmax())} conf {float(p.max()):.2f}", fontsize=7)
        info.append((tag, int(p.argmax()), float(p.max())))
    for a_ in ax.ravel():
        a_.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    return info


def build_eval_transform(size: int):
    from .data import build_transforms
    return build_transforms(size, False)


def pick_cases(model, dev, bundle, test, c, size, corr, hard, replacer, seed=0, n=4):
    """4 correct, 4 wrong, 4 damaged (hard-val damage), 4 near-OOD (images of a dropped class)."""
    from .corruptions import all_levels, hard_val_transform, load_stress_config
    from .ood import near_ood_paths
    from .text import TextSource
    src = TextSource(c["text"], bundle.mapping, train=False)
    tfm = build_eval_transform(size)
    ok, bad = [], []
    for r in test.itertuples():
        img = Image.open(bundle.pv_root / r.path).convert("RGB")
        ids, mask, _ = src(r.crop, r.condition, r.path)
        with torch.no_grad():
            lg, _ = model(tfm(img)[None].to(dev), ids[None].to(dev), mask[None].to(dev))
        (ok if int(lg.argmax()) == r.label else bad).append(("", img, ids, mask, r))
        if len(ok) >= n and len(bad) >= n:
            break
    lv = all_levels(corr, load_stress_config())
    cases = [("correct", i, a, b) for _, i, a, b, _ in ok[:n]] + [("wrong", i, a, b) for _, i, a, b, _ in bad[:n]]
    for _, i, a, b, r in (ok + bad)[:n]:
        cases.append(("damaged", hard_val_transform(i, r.path, hard, lv, replacer), a, b))
    dropped = pd.read_csv(bundle.cfg["paths"]["results_dir"] + "/class_dropped.csv")
    folders = dropped[dropped["side"] == "plantvillage_only"]["folder"].tolist()
    if folders:
        a0, b0 = cases[0][2], cases[0][3]
        for _, rel in near_ood_paths(bundle.pv_root, folders[:1], n, seed):
            cases.append(("near-OOD", Image.open(bundle.pv_root / rel).convert("RGB"), a0, b0))
    return cases


def main():
    from .corruptions import load_corruption_config, load_hard_config, make_replacer
    from .data import LeafDataset, _loader, build_transforms, prepare_data
    from .logits_inventory import load_model
    from .plan import BASE_PATH, PLAN_PATH, experiment_config, load_plan
    from .stress import load_stress_config, subsample_test
    from .text import TextSource, encode_note, load_symptom_bank
    from .utils import results_dir
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE_PATH)
    ap.add_argument("--plan", default=PLAN_PATH)
    ap.add_argument("--designs", nargs="*", default=["a0_image_only", "r2_bgmix_fused", "r1b_bgmix_image"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-leaf-mass", type=int, default=300)
    ap.add_argument("--n-text", type=int, default=200)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip-text", action="store_true")
    ap.add_argument("--previous-results", default=None)
    a = ap.parse_args()
    cfg, corr, hard, plan = load_stress_config(), load_corruption_config(), load_hard_config(), load_plan(a.plan)
    cfg0 = experiment_config(a.base, plan, a.designs[0], a.smoke, a.previous_results, pretrained=False)
    res = results_dir(cfg0)
    out = res / "explain"
    out.mkdir(exist_ok=True)
    bundle = prepare_data(cfg0, verbose=False, plantdoc_listing=False)
    test = subsample_test(bundle.splits["test"], cfg)
    test = test.iloc[: (6 if a.smoke else a.n_leaf_mass)]
    replacer = make_replacer(bundle, corr["background_replacement"], test["path"], hard)
    size = cfg0["data"]["image_size"]
    tf_leaf = eval_leaf_tf(size)
    rows, maps = [], {}
    for d in a.designs:
        model, dev, c = load_model(d, a.seed, a.base, plan, a.smoke, a.previous_results)
        model.eval()
        cam = GradCAM(model)
        ds = LeafDataset(test, bundle.pv_root, build_transforms(size, False), TextSource(c["text"], bundle.mapping, train=False))
        masses = []
        for batch in _loader(ds, c, shuffle=False, seed=0):
            x, ids, mk = batch["image"].to(dev), batch["text_ids"].to(dev), batch["text_mask"].to(dev)
            cm, _ = cam(x, ids, mk, size=(size, size))
            for i in range(len(x)):
                p = test.iloc[len(masses)]["path"]
                lm = replacer.leaf_mask(p, Image.open(bundle.pv_root / p).size)
                if lm is None:
                    masses.append(float("nan"))
                    continue
                leaf = (np.asarray(tf_leaf(lm)) > 127).astype(np.float32)
                masses.append(leaf_mass(cm[i].cpu().numpy(), leaf))
                maps.setdefault(d, []).append(cm[i].cpu().numpy())
        rows.append(dict(design=d, seed=a.seed, n=len(masses), leaf_mass_mean=float(np.nanmean(masses)),
                         leaf_mass_std=float(np.nanstd(masses)), images_without_mask=int(np.isnan(masses).sum()),
                         note="share of Grad-CAM mass inside the leaf (higher = looks at the leaf, lower = looks at the background)"))
        cases = pick_cases(model, dev, bundle, test, c, size, corr, hard, replacer)
        gradcam_grid(model, dev, cases, size, c["text"], out / f"gradcam_grid_{d}.png", f"Grad-CAM {d} (seed {a.seed}): correct, wrong, damaged, near-OOD")
        print(f"[explain] {d}: leaf mass {rows[-1]['leaf_mass_mean']:.3f} +/- {rows[-1]['leaf_mass_std']:.3f} (n={len(masses)})")
    pd.DataFrame(rows).to_csv(out / "leaf_mass.csv", index=False)
    np.savez_compressed(out / "gradcam_maps.npz", **{d: np.stack(v) for d, v in maps.items()})
    if a.skip_text:
        return
    bank = load_symptom_bank(cfg0["text"]["bank_path"])
    trows, dom = [], []
    for d in [d for d in a.designs if d != "a0_image_only"]:
        model, dev, c = load_model(d, a.seed, a.base, plan, a.smoke, a.previous_results)
        if c["model"].get("modality", "image") not in ("both", "text"):
            continue
        src = TextSource(c["text"], bundle.mapping, train=False)
        tfm = build_transforms(size, False)
        sub = test.iloc[: (4 if a.smoke else a.n_text)]
        with torch.no_grad():
            for r in sub.itertuples():
                img = tfm(Image.open(bundle.pv_root / r.path).convert("RGB"))[None].to(dev)
                ids, mask, info = src(r.crop, r.condition, r.path)
                words = info["note"].split()
                groups = word_groups(info["note"], r.crop, r.condition, bank)

                def p_true(note, image=img):
                    i2, m2 = encode_note(note, c["text"])
                    lg, _ = model(image, i2[None].to(dev), m2[None].to(dev))
                    return float(torch.softmax(lg.float(), 1)[0, r.label])
                base = p_true(info["note"])
                for k, g in enumerate(groups):
                    trows.append(dict(design=d, group=g, drop=base - p_true(" ".join(words[:k] + words[k + 1:]))))
                blurred = torch.full_like(img, 0.0)                  # normalised zero = mean image colour: an image carrying no information
                dom.append(dict(design=d, base=base, drop_note_removed=base - p_true(""), drop_image_blanked=base - p_true(info["note"], blurred)))
    if trows:
        t = pd.DataFrame(trows).groupby(["design", "group"])["drop"].agg(["mean", "count"]).reset_index()
        t.to_csv(out / "text_attribution.csv", index=False)
        dm = pd.DataFrame(dom).groupby("design").mean().reset_index()
        dm.to_csv(out / "modality_dominance.csv", index=False)
        print(t.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        print(dm.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
