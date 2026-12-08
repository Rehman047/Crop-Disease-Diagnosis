"""Out-of-distribution detection scores and metrics (Phase 4B, configs/ood.yaml). Reporting only. No PlantDoc, no external data.

ID = clean ID-test (positive class). Scores (higher = more in-distribution): max softmax (after T), -entropy, max logit,
and -energy... written as logsumexp(logits / T) so that higher = more ID. Metrics: AUROC, FPR at 95% TPR (share of OOD images
accepted when 95% of ID images are accepted) and the share of OOD images REJECTED at a design's own "not sure" threshold.

Far-OOD images are procedural (uniform noise, solid colours, gradients, checkerboards, blurred blobs). Near-OOD images are
PlantVillage images of the classes that were dropped before splitting (the models never saw them).
"""
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from .calibrate import softmax


def ood_scores(logits: np.ndarray, T: float = 1.0) -> dict:
    p = softmax(logits, T)
    pc = np.clip(p, 1e-12, 1)
    z = logits / T
    zmax = z.max(1)
    return dict(max_softmax=p.max(1), entropy=(pc * np.log(pc)).sum(1), max_logit=logits.max(1),
                energy=zmax + np.log(np.exp(z - zmax[:, None]).sum(1)))


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(score_pos > score_neg), ties counted half (Mann-Whitney U with average ranks)."""
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="stable")
    sv = allv[order]
    r = np.empty(len(allv))
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1                  # average rank of a run of equal scores
        i = j + 1
    n1, n2 = len(pos), len(neg)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n2))


def fpr_at_tpr(pos: np.ndarray, neg: np.ndarray, tpr: float = 0.95) -> float:
    """Share of NEG (OOD) accepted at the threshold that accepts `tpr` of POS (ID)."""
    thr = np.quantile(pos, 1.0 - tpr)
    return float((neg >= thr).mean())


def ood_report(id_logits, ood_logits, T: float = 1.0, tau_max_softmax: float = None) -> dict:
    a, b = ood_scores(id_logits, T), ood_scores(ood_logits, T)
    out = {s: dict(auroc=auroc(a[s], b[s]), fpr_at_95_tpr=fpr_at_tpr(a[s], b[s])) for s in a}
    if tau_max_softmax is not None:
        out["rejected_at_own_tau"] = float((b["max_softmax"] < tau_max_softmax).mean())
        out["id_rejected_at_own_tau"] = float((a["max_softmax"] < tau_max_softmax).mean())
    return out


# ----------------------------------------------------------------------------------------------
# Image sources
# ----------------------------------------------------------------------------------------------
def procedural_ood_image(kind: str, seed: int, size: int = 224) -> Image.Image:
    r = np.random.RandomState(seed)
    if kind == "uniform_noise":
        a = r.randint(0, 256, (size, size, 3), dtype=np.uint8)
    elif kind == "solid_colour":
        a = np.ones((size, size, 3), np.uint8) * r.randint(0, 256, 3, dtype=np.uint8)
    elif kind == "gradient":
        c0, c1 = r.randint(0, 256, 3), r.randint(0, 256, 3)
        t = np.linspace(0, 1, size)[None, :, None] if r.rand() < .5 else np.linspace(0, 1, size)[:, None, None]
        a = (c0 + (c1 - c0) * t * np.ones((size, size, 1))).astype(np.uint8)
    elif kind == "checkerboard":
        k = int(r.choice([8, 16, 32]))
        c0, c1 = r.randint(0, 256, 3), r.randint(0, 256, 3)
        m = (np.indices((size, size)).sum(0) // k % 2)[..., None]
        a = np.where(m == 0, c0, c1).astype(np.uint8)
    elif kind == "blurred_blobs":
        a = np.zeros((size, size, 3), np.uint8)
        im = Image.fromarray(a)
        from PIL import ImageDraw
        d = ImageDraw.Draw(im)
        for _ in range(int(r.randint(5, 15))):
            x, y = r.randint(0, size, 2)
            rad = int(r.randint(10, 60))
            d.ellipse([x - rad, y - rad, x + rad, y + rad], fill=tuple(int(v) for v in r.randint(0, 256, 3)))
        return im.filter(ImageFilter.GaussianBlur(12))
    else:
        raise KeyError(kind)
    return Image.fromarray(a)


def near_ood_paths(pv_root, dropped_classes: list, per_class: int, seed: int = 0) -> list:
    """First `per_class` images per dropped class by sha1(seed:path). `dropped_classes` are PlantVillage folder names."""
    out = []
    for c in dropped_classes:
        files = sorted(p for p in (Path(pv_root) / c).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        files.sort(key=lambda p: hashlib.sha1(f"{seed}:{p}".encode()).hexdigest())
        out += [(c, str(p.relative_to(pv_root))) for p in files[:per_class]]
    return out


# ----------------------------------------------------------------------------------------------
# Entry point (inference on near- and far-OOD images; ID scores come from the SAVED id_test logits)
# ----------------------------------------------------------------------------------------------
def main():
    import argparse
    import json

    import pandas as pd
    import torch
    import yaml

    from .calibrate import load_logits
    from .data import _loader, build_transforms, prepare_data
    from .logits_inventory import load_model, load_temps
    from .plan import BASE_PATH, PLAN_PATH, experiment_config, load_plan
    from .stress import multi_logits
    from .text import TextSource
    from .utils import results_dir
    ap = argparse.ArgumentParser(description="Near- and far-OOD scores (reporting only).")
    ap.add_argument("--base", default=BASE_PATH)
    ap.add_argument("--plan", default=PLAN_PATH)
    ap.add_argument("--config", default="configs/ood.yaml")
    ap.add_argument("--designs", nargs="*", help="default: the report set of results/final_design.json (single designs, seed 42)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--previous-results", default=None)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))["ood"]
    plan = load_plan(a.plan)
    cfg0 = experiment_config(a.base, plan, "a0_image_only", a.smoke, a.previous_results, pretrained=False)
    res = results_dir(cfg0)
    if a.designs:
        designs = a.designs
    else:
        from .hc_adjust import report_set
        designs = sorted({n.replace("+flip", "") for n in report_set(res) if not n.startswith("ENS")} | {"r2_bgmix_fused"})
    bundle = prepare_data(cfg0, verbose=False, plantdoc_listing=False)
    dropped = pd.read_csv(res / "class_dropped.csv")
    folders = dropped[dropped["side"] == "plantvillage_only"]["folder"].tolist()
    per_near = 3 if a.smoke else cfg["near_ood"]["images_per_class"]
    near = near_ood_paths(bundle.pv_root, folders, per_near, cfg["seed"])
    test = bundle.splits["test"].reset_index(drop=True)
    rng = np.random.RandomState(cfg["seed"])
    models, cfgs = {}, {}
    for d in designs:
        m, dev, c = load_model(d, a.seed, a.base, plan, a.smoke, a.previous_results)
        models[d], cfgs[d] = (m, dev), c
    ref = cfgs[designs[0]]
    size = ref["data"]["image_size"]
    tfm = build_transforms(size, False)
    text = TextSource(ref["text"], bundle.mapping, train=False)

    class Items(torch.utils.data.Dataset):
        """OOD images (path or PIL) paired with the note of a random ID-test image (seeded)."""

        def __init__(self, items):
            self.items = items
            self.donors = test.iloc[rng.randint(0, len(test), len(items))].reset_index(drop=True)

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            kind, src = self.items[i]
            img = Image.open(bundle.pv_root / src).convert("RGB") if kind == "file" else src
            r = self.donors.iloc[i]
            ids, mask, _ = text(r["crop"], r["condition"], r["path"])
            return dict(image=tfm(img), text_ids=ids, text_mask=mask, label=-1, crop="", condition="", note="")

    def run(items):
        return multi_logits(models, _loader(Items(items), ref, shuffle=False, seed=0))[0]
    near_logits = run([("file", rel) for _, rel in near])
    far_items = [("img", procedural_ood_image(t, cfg["seed"] * 1000 + i)) for t in cfg["far_ood"]["types"]
                 for i in range(3 if a.smoke else cfg["far_ood"]["per_type"])]
    far_logits = run(far_items)
    temps = load_temps(res)
    taus = json.loads((res / "selective" / "taus.json").read_text()) if (res / "selective" / "taus.json").exists() else {}
    rows = []
    for d in designs:
        idl = load_logits(res, d, a.seed, "id_test")["logits"]
        T = temps.get(f"{d}@{a.seed}", 1.0)
        tau = next((v["tau"] for k, v in taus.items() if k.startswith(f"{d}#0#max_softmax")), None)
        for name, lg in (("near_ood", near_logits[d]), ("far_ood", far_logits[d])):
            for score, vals in ood_report(idl, lg, T, tau).items():
                if isinstance(vals, dict):
                    rows.append(dict(design=d, seed=a.seed, set=name, score=score, n_ood=len(lg), **vals))
                else:
                    rows.append(dict(design=d, seed=a.seed, set=name, score=score, n_ood=len(lg), value=vals))
    out = res / "ood"
    out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "ood_metrics.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nNear-OOD = dropped PlantVillage classes (other diseases, partly of crops in training); far-OOD = procedural images (easy). "
          "This does not show robustness to real field clutter.")


if __name__ == "__main__":
    main()
