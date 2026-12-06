"""Image corruptions and the DISTORTED VALIDATION SET (Phase 4A). Training side: never imports shifted.py.

Eight deterministic, seedable corruptions with 5 severity levels each (definitions: configs/augment_strong.yaml,
pre-registered). They act on decoded PIL images, so they need no external data.

  seen_types     also used by the training augmentation (src/augment.py)
  heldout_types  NEVER used in training, so Phase 4B can report generalisation to unseen corruptions

Distorted validation set: every ID-VALIDATION image gets one fixed pseudo-random (type, severity) derived from
sha1(path, seed), severities 2-4. It is the same for every model, so models are compared on identical inputs. It
never touches test or PlantDoc images. WHY it exists: clean validation F1 is about 0.996 for every image model and
cannot tell models apart on robustness; the distorted set can, and it is cheap because it is validation data.

Usage (evaluation only, merges `val_distorted` into each run's metrics.json, never overwrites other keys):
  python -m src.corruptions --evaluate-all [--only exp ...] [--smoke] [--base cfg.yaml] [--previous-results DIR]
"""
import argparse
import hashlib
import io
import time

import numpy as np
import yaml
from PIL import Image, ImageFilter

CONFIG_PATH = "configs/augment_strong.yaml"
ALL_TYPES = ["gaussian_blur", "motion_blur", "low_light", "jpeg", "occlusion", "gaussian_noise", "contrast_loss",
             "color_shift"]
N_LEVELS = 5


def load_corruption_config(path: str = CONFIG_PATH) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def _level(levels: dict, ctype: str, key: str, severity: int):
    """Parameter `key` of corruption `ctype` at severity 1..5."""
    if not 1 <= severity <= N_LEVELS:
        raise ValueError(f"severity must be 1..{N_LEVELS}, got {severity}")
    return levels[ctype][key][severity - 1]


def _to_array(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB"), dtype=np.float32)


def _to_image(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


# ----------------------------------------------------------------------------------------------
# The eight corruptions. Each takes (img, severity, rng: np.random.RandomState, levels) -> img.
# ----------------------------------------------------------------------------------------------
def gaussian_blur(img, sev, rng, levels):
    return img.filter(ImageFilter.GaussianBlur(_level(levels, "gaussian_blur", "sigma", sev)))


def motion_blur(img, sev, rng, levels):
    """Average the image along a line of `length` pixels at a random angle (camera shake)."""
    n = int(_level(levels, "motion_blur", "length", sev))
    angle = rng.uniform(0, np.pi)
    arr = _to_array(img)
    pad = n
    padded = np.pad(arr, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    h, w = arr.shape[:2]
    acc = np.zeros_like(arr)
    for t in np.linspace(-(n - 1) / 2, (n - 1) / 2, n):
        dy, dx = int(round(t * np.sin(angle))), int(round(t * np.cos(angle)))
        acc += padded[pad + dy:pad + dy + h, pad + dx:pad + dx + w]
    return _to_image(acc / n)


def low_light(img, sev, rng, levels):
    """Gamma darkening + lower brightness + sensor noise (what a dim field photo looks like)."""
    gamma = _level(levels, "low_light", "gamma", sev)
    bright = _level(levels, "low_light", "brightness", sev)
    sigma = _level(levels, "low_light", "noise_sigma", sev)
    arr = (_to_array(img) / 255.0) ** gamma * bright * 255.0
    return _to_image(arr + rng.normal(0, sigma, arr.shape))


def jpeg(img, sev, rng, levels):
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=int(_level(levels, "jpeg", "quality", sev)))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def occlusion(img, sev, rng, levels):
    """1-3 grey rectangles that together cover `area_fraction` of the image (fingers, other leaves, tools)."""
    frac = _level(levels, "occlusion", "area_fraction", sev)
    arr = _to_array(img)
    h, w = arr.shape[:2]
    n = rng.randint(1, 4)
    for share in rng.dirichlet(np.ones(n)):
        area = frac * share * h * w
        aspect = rng.uniform(0.5, 2.0)
        rh, rw = int(min(h, max(1, np.sqrt(area / aspect)))), int(min(w, max(1, np.sqrt(area * aspect))))
        y, x = rng.randint(0, h - rh + 1), rng.randint(0, w - rw + 1)
        arr[y:y + rh, x:x + rw] = 114.0
    return _to_image(arr)


def gaussian_noise(img, sev, rng, levels):
    arr = _to_array(img)
    return _to_image(arr + rng.normal(0, _level(levels, "gaussian_noise", "sigma", sev), arr.shape))


def contrast_loss(img, sev, rng, levels):
    """Blend towards the image's mean grey level (haze, glare)."""
    f = _level(levels, "contrast_loss", "factor", sev)
    arr = _to_array(img)
    return _to_image(arr.mean() + (arr - arr.mean()) * f)


def color_shift(img, sev, rng, levels):
    """Per-channel additive shift with random signs (white-balance / lighting colour cast)."""
    m = _level(levels, "color_shift", "magnitude", sev)
    return _to_image(_to_array(img) + m * rng.choice([-1.0, 1.0], size=3))


CORRUPTIONS = dict(gaussian_blur=gaussian_blur, motion_blur=motion_blur, low_light=low_light, jpeg=jpeg,
                   occlusion=occlusion, gaussian_noise=gaussian_noise, contrast_loss=contrast_loss,
                   color_shift=color_shift)


def apply_corruption(img: Image.Image, ctype: str, severity: int, seed: int, levels: dict) -> Image.Image:
    """Corrupt one image. The same (image, type, severity, seed) always gives the same pixels."""
    if ctype not in CORRUPTIONS:
        raise KeyError(f"unknown corruption {ctype!r}; choose from {ALL_TYPES}")
    return CORRUPTIONS[ctype](img.convert("RGB"), severity, np.random.RandomState(seed % 2 ** 32), levels)


def _hash_int(*parts) -> int:
    """Process-independent integer from strings (sha1, not Python hash(), which is salted per process)."""
    return int(hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def check_type_lists(cfg: dict) -> None:
    """seen and held-out lists must be disjoint and together cover exactly the eight corruptions."""
    seen, held = set(cfg["corruptions"]["seen_types"]), set(cfg["corruptions"]["heldout_types"])
    if seen & held:
        raise ValueError(f"seen_types and heldout_types overlap: {sorted(seen & held)}")
    if seen | held != set(ALL_TYPES):
        raise ValueError("seen_types + heldout_types must list all eight corruptions")


# ----------------------------------------------------------------------------------------------
# Distorted validation set
# ----------------------------------------------------------------------------------------------
def distorted_assignment(path: str, cfg: dict) -> tuple:
    """(corruption type, severity) for one validation image: fixed by sha1(path, seed), same for every model."""
    d = cfg["distorted_val"]
    types = ALL_TYPES if d["types"] == "all" else list(d["types"])
    h = _hash_int(path, d["seed"], "assign")
    return types[h % len(types)], d["severities"][(h // len(types)) % len(d["severities"])]


def distort_for_val(img: Image.Image, path: str, cfg: dict) -> Image.Image:
    """The `pre_transform` hook of LeafDataset for the distorted validation set."""
    ctype, sev = distorted_assignment(path, cfg)
    return apply_corruption(img, ctype, sev, _hash_int(path, cfg["distorted_val"]["seed"], "pixels"),
                            cfg["corruptions"]["levels"])


def distorted_val_loader(bundle, run_cfg: dict, corr_cfg: dict, seed: int = 0):
    """DataLoader over the ID-VALIDATION split with the fixed distortions. Never touches test or PlantDoc."""
    from .data import LeafDataset, _loader, build_transforms
    from .text import TextSource
    modality = run_cfg["model"].get("modality", "image")
    transform = build_transforms(run_cfg["data"]["image_size"], train=False) if modality in ("image", "both") else None
    text = TextSource(run_cfg["text"], bundle.mapping, train=False) if modality in ("text", "both") else None
    ds = LeafDataset(bundle.splits["val"], bundle.pv_root, transform, text,
                     pre_transform=lambda img, path: distort_for_val(img, path, corr_cfg))
    return _loader(ds, run_cfg, shuffle=False, seed=seed)


def evaluate_distorted_val(model, bundle, run_cfg: dict, corr_cfg: dict, device, out_dir=None, tag="val_distorted") -> dict:
    """Macro F1, high-cost recall and ECE of any model object on the distorted validation set (+ accuracy per type).

    Evaluation only: nothing here trains or selects. If out_dir is given, the per-class CSV, reliability bins and plots
    are written there with the given tag, and the logits are saved as logits_<tag>.npz.
    """
    import tempfile
    from pathlib import Path

    from .evaluate import full_metrics, predict
    from .metrics import resolve_high_cost
    pred = predict(model, distorted_val_loader(bundle, run_cfg, corr_cfg), device)
    hc = resolve_high_cost(run_cfg, bundle.class_names)
    out = Path(out_dir) if out_dir else Path(tempfile.mkdtemp())
    res = full_metrics(pred, bundle.class_names, hc, run_cfg["eval"]["ece_bins"], out, tag)
    val = bundle.splits["val"]
    types = np.array([distorted_assignment(p, corr_cfg)[0] for p in val["path"]])
    correct = pred["preds"] == pred["labels"]
    res["accuracy_by_type"] = {t: float(correct[types == t].mean()) for t in sorted(set(types))}
    res["n_by_type"] = {t: int((types == t).sum()) for t in sorted(set(types))}
    res["distorted_val"] = dict(seed=corr_cfg["distorted_val"]["seed"], severities=corr_cfg["distorted_val"]["severities"])
    if out_dir:
        np.savez_compressed(out / f"logits_{tag}.npz", logits=pred["logits"], labels=pred["labels"],
                            paths=val["path"].to_numpy())
    return res


def evaluate_distorted_run(cfg, seed: int, bundle, corr_cfg: dict, force: bool = False):
    """Evaluate one FP32 run's best.pt on the distorted validation set; merge `val_distorted` into metrics.json."""
    from .evaluate import load_checkpoint
    from .utils import get_device, load_json, merge_into_json, results_dir
    out = results_dir(cfg) / "runs" / cfg["experiment_name"] / f"seed_{seed}"    # no mkdir: do not create empty run folders
    mf = out / "metrics.json"
    if not (out / "best.pt").exists() or not mf.exists():
        print(f"[skip] {cfg['experiment_name']} seed {seed}: no checkpoint or metrics.json")
        return None
    if "val_distorted" in load_json(mf) and not force:
        print(f"[skip] {cfg['experiment_name']} seed {seed}: val_distorted already stored")
        return load_json(mf)["val_distorted"]
    device = get_device()
    model, _ = load_checkpoint(cfg, out / "best.pt", bundle.num_classes, device)
    res = evaluate_distorted_val(model, bundle, cfg, corr_cfg, device, out)
    merge_into_json(mf, {"val_distorted": res})            # merge: every other key stays as it was
    print(f"[distorted val] {cfg['experiment_name']} seed {seed}: macro F1 {res['macro_f1']:.4f}")
    return res


# ----------------------------------------------------------------------------------------------
# Phase 4B: extra operations and the HARD validation set (hval). Everything above is unchanged (a test locks its output).
# ----------------------------------------------------------------------------------------------
STRESS_PATH = "configs/stress.yaml"
CALIBRATION_PATH = "configs/calibration.yaml"


def defocus(img, sev, rng, levels):
    """Disc blur (out-of-focus camera): a flat circular kernel of the given radius, per colour channel."""
    from scipy.ndimage import convolve
    r = _level(levels, "defocus", "radius", sev)
    k = int(np.ceil(r))
    yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
    disc = (xx ** 2 + yy ** 2 <= r ** 2).astype(np.float32)
    disc /= disc.sum()
    a = _to_array(img)
    return _to_image(np.stack([convolve(a[..., c], disc, mode="reflect") for c in range(3)], axis=-1))


def glare(img, sev, rng, levels):
    """Overexposure / sun glare: a bright soft blob at a seeded position plus a global brightening (gamma < 1)."""
    a = _to_array(img)
    h, w = a.shape[:2]
    cy, cx = rng.uniform(0.15, 0.85) * h, rng.uniform(0.15, 0.85) * w
    r = _level(levels, "glare", "radius_frac", sev) * min(h, w)
    yy, xx = np.mgrid[0:h, 0:w]
    blob = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * (r / 2) ** 2))[..., None]
    a = a + _level(levels, "glare", "intensity", sev) * 255.0 * blob
    a = 255.0 * (np.clip(a, 0, 255) / 255.0) ** _level(levels, "glare", "gamma", sev)
    return _to_image(a)


def rotation_zoom(img, sev, rng, levels):
    """Rotate by +-angle (seeded sign) and zoom into the centre, so no empty corners remain at moderate angles."""
    ang = _level(levels, "rotation_zoom", "angle", sev) * (1 if rng.rand() < 0.5 else -1)
    z = _level(levels, "rotation_zoom", "zoom", sev)
    w, h = img.size
    r = img.rotate(ang, resample=Image.BILINEAR)
    cw, ch = int(round(w / z)), int(round(h / z))
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    return r.crop((x0, y0, x0 + cw, y0 + ch)).resize((w, h), Image.BILINEAR)


EXTRA = dict(defocus=defocus, glare=glare, rotation_zoom=rotation_zoom)


def load_stress_config(path: str = STRESS_PATH) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)["stress"]


def all_levels(corr_cfg: dict, stress_cfg: dict) -> dict:
    """Level tables of the eight Phase 4A corruptions plus the extra operations (background_replacement excluded)."""
    lv = dict(corr_cfg["corruptions"]["levels"])
    lv.update({k: v for k, v in stress_cfg["extra_ops"].items() if k in EXTRA})
    return lv


def apply_any(img: Image.Image, ctype: str, severity: int, seed: int, levels: dict) -> Image.Image:
    """Like apply_corruption, but also knows the Phase 4B extra operations."""
    if ctype in EXTRA:
        return EXTRA[ctype](img.convert("RGB"), severity, np.random.RandomState(seed % 2 ** 32), levels)
    return apply_corruption(img, ctype, severity, seed, levels)


def hard_assignment(path: str, hard_cfg: dict) -> dict:
    """What hval does to one validation image: kind (single | composite | background), the operations and a pixel seed.
    Fixed by sha1(path, seed); the same for every model."""
    seed, mix = hard_cfg["seed"], hard_cfg["mix"]
    u = (_hash_int(path, seed, "hard-kind") % 10 ** 6) / 10 ** 6
    h = _hash_int(path, seed, "hard-pick")
    if u < mix["single"]:
        types = hard_cfg["single"]["types"]
        ops, kind = [(types[h % len(types)], hard_cfg["single"]["severity"])], "single"
    elif u < mix["single"] + mix["composite"]:
        pair = hard_cfg["composite"]["pairs"][h % len(hard_cfg["composite"]["pairs"])]
        ops, kind = [(t, hard_cfg["composite"]["severity"]) for t in pair], "composite"
    else:
        t = hard_cfg["background"]["then_corrupt"]
        ops, kind = [(t["type"], t["severity"])], "background"
    return dict(kind=kind, ops=ops, pixel_seed=_hash_int(path, seed, "hard-pixels"),
                family="background_replacement" if kind == "background" else "+".join(o for o, _ in ops))


def hard_val_transform(img: Image.Image, path: str, hard_cfg: dict, levels: dict, replacer=None) -> Image.Image:
    """The pre_transform hook of hval. `replacer` is an augment.BackgroundReplacer with p = 1 (or None: then a
    background item falls back to its blur only, which is reported by the caller through `missing_mask`)."""
    import random
    a = hard_assignment(path, hard_cfg)
    if a["kind"] == "background" and replacer is not None:
        replacer.rng = random.Random(a["pixel_seed"])
        img = replacer(img, path)
    for k, (t, sev) in enumerate(a["ops"]):
        img = apply_any(img, t, sev, a["pixel_seed"] + k, levels)
    return img


def load_hard_config(path: str = CALIBRATION_PATH) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)["calibration"]["hard_val"]


def make_replacer(bundle, bg_cfg: dict, paths, hard_cfg: dict):
    """BackgroundReplacer for hval / stress / shortcut tests: masks of `paths`, backgrounds from TRAIN images only, p = 1."""
    import copy
    from .augment import BackgroundReplacer, build_mask_index
    cfg = copy.deepcopy(bg_cfg)
    cfg["p"] = 1.0
    cfg["procedural_share"] = hard_cfg["background"]["procedural_share"]
    masks = build_mask_index(bundle.pv_root, list(paths), cfg)
    return BackgroundReplacer(bundle.pv_root, bundle.splits["train"]["path"].tolist(), cfg, masks)


def hard_val_loader(bundle, run_cfg: dict, corr_cfg: dict, seed: int = 0, split: str = "val"):
    """DataLoader over an ID split (default ID-VALIDATION) with the hard transformations. Never PlantDoc."""
    from .data import LeafDataset, _loader, build_transforms
    from .text import TextSource
    hard, stress = load_hard_config(), load_stress_config()
    levels = all_levels(corr_cfg, stress)
    modality = run_cfg["model"].get("modality", "image")
    df = bundle.splits[split]
    replacer = make_replacer(bundle, corr_cfg["background_replacement"], df["path"], hard)
    transform = build_transforms(run_cfg["data"]["image_size"], train=False) if modality in ("image", "both") else None
    text = TextSource(run_cfg["text"], bundle.mapping, train=False) if modality in ("text", "both") else None
    ds = LeafDataset(df, bundle.pv_root, transform, text,
                     pre_transform=lambda img, path: hard_val_transform(img, path, hard, levels, replacer))
    return _loader(ds, run_cfg, shuffle=False, seed=seed)


def main():
    from .data import prepare_data
    from .plan import BASE_PATH, PLAN_PATH, experiment_config, load_plan
    ap = argparse.ArgumentParser(description="Evaluate trained FP32 designs on the distorted validation set.")
    ap.add_argument("--evaluate-all", action="store_true", required=True)
    ap.add_argument("--only", nargs="*", help="experiments to evaluate (default: all FP32 designs of the plan)")
    ap.add_argument("--plan", default=PLAN_PATH)
    ap.add_argument("--base", default=BASE_PATH)
    ap.add_argument("--corruptions", default=CONFIG_PATH)
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--previous-results", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    plan, corr = load_plan(a.plan), load_corruption_config(a.corruptions)
    check_type_lists(corr)
    exps = a.only or list(plan["experiments"])
    bundle, t0, done = None, time.time(), 0
    jobs = []
    for e in exps:
        cfg = experiment_config(a.base, plan, e, a.smoke, a.previous_results, pretrained=False)
        jobs += [(cfg, s) for s in (a.seeds or cfg["seeds"])]
    for i, (cfg, s) in enumerate(jobs, 1):
        bundle = bundle or prepare_data(cfg, verbose=False)
        if evaluate_distorted_run(cfg, s, bundle, corr, a.force) is not None:
            done += 1
        print(f"[{i}/{len(jobs)}] elapsed {(time.time() - t0) / 60:.1f} min | ETA {(time.time() - t0) / i * (len(jobs) - i) / 60:.1f} min")
    print(f"evaluated or found {done} run(s)")


if __name__ == "__main__":
    main()
