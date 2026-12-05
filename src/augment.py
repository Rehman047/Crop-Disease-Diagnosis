"""Strong training augmentation and background replacement (Phase 4A, group A5). Training side: no shifted.py.

WHY: round one showed a large lab-to-field gap (PlantVillage photos have plain backgrounds, PlantDoc photos are cluttered
and uneven). This module trains models under (a) strong photometric/geometric augmentation and (b) leaves pasted onto
new backgrounds, so we can measure how much of the gap such training closes. All strengths are FIXED in
configs/augment_strong.yaml (pre-registered, no sweeps, nothing tuned on PlantDoc).

Order of one training sample:
  pre_transform (on the decoded original-size PIL image):  background replacement (optional) -> seen-type corruptions
  transform:  RandomResizedCrop -> flips -> rotation -> colour jitter -> ToTensor -> Normalize -> RandomErasing
Corruptions are applied at original size, like the distorted validation set, so artefacts (JPEG blocks, noise) are
resized together with the image exactly as they would be in a real photo.

DATA RULES: backgrounds are crops of other PlantVillage TRAIN images or procedural. Nothing from val, test or PlantDoc
is ever read here (tests/test_augment.py checks which files are opened).

Leaf masks: PlantVillage ships `segmented/` next to `color/`: the same photos with the background painted black.
`build_mask_index` matches colour images to masks by file name and `check_mask_coverage` STOPS the run if fewer than
`coverage_min` (95%) of the train images have a mask, instead of silently training with fewer replaced backgrounds.

Usage:  python -m src.augment --check-masks [--base cfg.yaml]      # prints the matched fraction, no training
"""
import argparse
import random
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageFilter
from torchvision import transforms

from .corruptions import apply_corruption, check_type_lists

SETTINGS_PATH = "configs/augment_strong.yaml"
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def load_settings(path: str = SETTINGS_PATH) -> dict:
    """The pre-registered settings (corruptions, distorted_val, augment, background_replacement). Validated on load."""
    with open(path, "r") as f:
        s = yaml.safe_load(f)
    check_type_lists(s)
    return s


# ----------------------------------------------------------------------------------------------
# Leaf masks
# ----------------------------------------------------------------------------------------------
def segmented_root(pv_root, bg_cfg: dict):
    """The `segmented` folder next to the colour folder (first name in the config that exists), or None."""
    for name in bg_cfg["segmented_dir_names"]:
        for base in (Path(pv_root).parent, Path(pv_root)):
            if (base / name).is_dir():
                return base / name
    return None


def build_mask_index(pv_root, rel_paths, bg_cfg: dict) -> dict:
    """{relative colour path: absolute mask path} for every path that has a mask (file-name match, case-insensitive).

    Only directory listings are read, so this is fast even for 27k images. The mask of `<stem>.<ext>` is
    `<stem><suffix>.<any image ext>` for the suffixes listed in the config (real PlantVillage: `_final_masked`).
    """
    seg = segmented_root(pv_root, bg_cfg)
    if seg is None:
        return {}
    listing = {}                                              # class folder -> {lower stem: file name}
    for rel in rel_paths:
        folder = rel.split("/")[0]
        if folder not in listing:
            d = seg / folder
            listing[folder] = {Path(f.name).stem.lower(): f.name for f in d.iterdir()} if d.is_dir() else {}
    index = {}
    for rel in rel_paths:
        folder, fname = rel.split("/", 1)
        stem = Path(fname).stem.lower()
        for suf in bg_cfg["mask_name_suffixes"]:
            hit = listing[folder].get(stem + suf.lower())
            if hit:
                index[rel] = str(seg / folder / hit)
                break
    return index


def check_mask_coverage(pv_root, train_paths, bg_cfg: dict, verbose=True) -> dict:
    """Fraction of TRAIN images that have a leaf mask. Raises if it is below `coverage_min` (never degrade silently)."""
    index = build_mask_index(pv_root, list(train_paths), bg_cfg)
    frac = len(index) / max(len(train_paths), 1)
    seg = segmented_root(pv_root, bg_cfg)
    if verbose:
        print(f"[mask coverage] segmented folder: {seg} | matched {len(index)}/{len(train_paths)} train images = {frac:.1%}")
    if frac < bg_cfg["coverage_min"]:
        raise RuntimeError(
            f"Only {frac:.1%} of the train images have a leaf mask (need >= {bg_cfg['coverage_min']:.0%}). "
            f"Segmented folder tried: {seg}. Check the file-name pattern (mask_name_suffixes) in the settings; "
            "background replacement is NOT run with partial coverage.")
    return dict(fraction=frac, matched=len(index), total=len(train_paths), segmented_dir=str(seg), index=index)


# ----------------------------------------------------------------------------------------------
# Backgrounds
# ----------------------------------------------------------------------------------------------
def procedural_background(size, rng: random.Random) -> Image.Image:
    """A gradient, blotchy texture or noisy flat colour in earthy/green/grey tones. No external data."""
    w, h = size
    kind = rng.choice(["gradient", "blotchy", "flat_noise"])
    base = np.array([rng.randint(40, 200) for _ in range(3)], dtype=np.float32)
    if kind == "gradient":
        other = np.array([rng.randint(40, 200) for _ in range(3)], dtype=np.float32)
        t = np.linspace(0, 1, h)[:, None, None] if rng.random() < 0.5 else np.linspace(0, 1, w)[None, :, None]
        arr = base + (other - base) * t * np.ones((h, w, 1))
    elif kind == "blotchy":                                   # a few octaves of upsampled noise = soil / foliage clutter
        nrs = np.random.RandomState(rng.randrange(2 ** 31))
        arr = np.zeros((h, w, 3), dtype=np.float32)
        for cells, amp in ((4, 60), (10, 30), (24, 15)):
            small = nrs.uniform(-1, 1, (cells, cells, 3)).astype(np.float32)
            arr += amp * np.asarray(Image.fromarray(((small + 1) * 127.5).astype(np.uint8)).resize((w, h), Image.BICUBIC),
                                    dtype=np.float32) / 127.5 - amp
        arr += base
    else:
        arr = np.ones((h, w, 3), dtype=np.float32) * base + np.random.RandomState(rng.randrange(2 ** 31)).normal(0, 10, (h, w, 3))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


class BackgroundReplacer:
    """pre_transform(img, rel_path): paste the leaf onto a new background with probability p.

    Leaf mask = non-black pixels of the matching `segmented` image (threshold in the config), feathered so the leaf has
    no hard halo. Backgrounds: `procedural_share` procedural, the rest a zoomed, rotated, blurred crop of ANOTHER TRAIN
    image. `train_paths` is the only pool backgrounds are drawn from.
    """

    def __init__(self, pv_root, train_paths, bg_cfg: dict, mask_index: dict, rng=None):
        self.root, self.paths, self.cfg, self.masks = Path(pv_root), list(train_paths), bg_cfg, mask_index
        self.rng = rng or random

    def _crop_background(self, size, own_path) -> Image.Image:
        c = self.cfg
        other = own_path
        while other == own_path and len(self.paths) > 1:
            other = self.rng.choice(self.paths)
        img = Image.open(self.root / other).convert("RGB")
        img = img.rotate(self.rng.uniform(-c["rotation_deg"], c["rotation_deg"]), resample=Image.BILINEAR)
        z = self.rng.uniform(*c["zoom_range"])
        w, h = img.size
        cw, ch = int(w / z), int(h / z)
        x, y = self.rng.randint(0, w - cw), self.rng.randint(0, h - ch)
        bg = img.crop((x, y, x + cw, y + ch)).resize(size, Image.BILINEAR)
        return bg.filter(ImageFilter.GaussianBlur(self.rng.uniform(*c["blur_radius"])))

    def leaf_mask(self, rel_path, size):
        m = self.masks.get(rel_path)
        if m is None:
            return None
        seg = Image.open(m).convert("RGB")
        if seg.size != size:
            seg = seg.resize(size, Image.NEAREST)
        leaf = (np.asarray(seg).max(axis=2) > self.cfg["leaf_mask_threshold"]).astype(np.uint8) * 255
        return Image.fromarray(leaf).filter(ImageFilter.GaussianBlur(self.cfg["mask_feather_radius"]))

    def __call__(self, img: Image.Image, rel_path: str) -> Image.Image:
        if self.rng.random() >= self.cfg["p"]:
            return img
        mask = self.leaf_mask(rel_path, img.size)
        if mask is None:                                      # coverage was checked up front; this is a rare single miss
            return img
        bg = (procedural_background(img.size, self.rng) if self.rng.random() < self.cfg["procedural_share"]
              else self._crop_background(img.size, rel_path))
        return Image.composite(img, bg, mask)                 # leaf where mask is white, background elsewhere


# ----------------------------------------------------------------------------------------------
# Corruption augmentation and the full pipeline
# ----------------------------------------------------------------------------------------------
class SeenCorruptions:
    """Each SEEN corruption type is applied independently with its own probability, severity uniform in the range.
    Held-out types are never reachable from here (the type list comes from `seen_types` only)."""

    def __init__(self, settings: dict, rng=None):
        self.seen = settings["corruptions"]["seen_types"]
        self.levels = settings["corruptions"]["levels"]
        self.probs = settings["augment"]["corrupt"]["p"]
        self.sev = settings["augment"]["corrupt"]["severity_range"]
        self.rng = rng or random
        assert set(self.probs) <= set(self.seen), "augmentation probabilities name a type outside seen_types"

    def __call__(self, img: Image.Image) -> Image.Image:
        for t in self.seen:
            if self.rng.random() < self.probs.get(t, 0.0):
                img = apply_corruption(img, t, self.rng.randint(*self.sev), self.rng.randrange(2 ** 31), self.levels)
        return img


def build_train_pipeline(settings: dict, image_size: int, background: bool, pv_root=None, train_paths=None,
                         verbose=True):
    """(pre_transform, transform) for the A5 training loader.

    background=False -> r1a (photometric only); background=True -> r1b / r2 (adds background replacement, after the
    mask-coverage check)."""
    corrupt = SeenCorruptions(settings)
    bg_cfg = settings["background_replacement"]
    replacer = None
    if background:
        cov = check_mask_coverage(pv_root, train_paths, bg_cfg, verbose)
        replacer = BackgroundReplacer(pv_root, train_paths, bg_cfg, cov["index"])

    def pre_transform(img, rel_path):
        if replacer is not None:
            img = replacer(img, rel_path)
        return corrupt(img)

    a = settings["augment"]
    cj = a["color_jitter"]
    erase = a["random_erasing"]
    transform = transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=tuple(a["random_resized_crop"]["scale"]),
                                     ratio=tuple(a["random_resized_crop"]["ratio"])),
        transforms.RandomHorizontalFlip(a["hflip_p"]),
        transforms.RandomVerticalFlip(a["vflip_p"]),                 # leaves have no canonical "up"
        transforms.RandomRotation(a["rotation_deg"]),
        transforms.RandomApply([transforms.ColorJitter(cj["brightness"], cj["contrast"], cj["saturation"], cj["hue"])],
                               p=cj["p"]),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        transforms.RandomErasing(p=erase["p"], scale=tuple(erase["scale"]), ratio=tuple(erase["ratio"]), value=0.0),
    ])
    return pre_transform, transform


def main():
    from .data import prepare_data
    from .plan import BASE_PATH
    from .utils import load_config
    ap = argparse.ArgumentParser(description="Check how many train images have a leaf mask (no training).")
    ap.add_argument("--check-masks", action="store_true", required=True)
    ap.add_argument("--base", default=BASE_PATH)
    ap.add_argument("--settings", default=SETTINGS_PATH)
    ap.add_argument("--previous-results", default=None)
    a = ap.parse_args()
    cfg = load_config(a.base)
    if a.previous_results:
        cfg["paths"]["previous_results"] = a.previous_results
    bundle = prepare_data(cfg, verbose=False)
    try:
        check_mask_coverage(bundle.pv_root, bundle.splits["train"]["path"], load_settings(a.settings)["background_replacement"])
        print("Mask coverage OK: background replacement can run.")
    except RuntimeError as e:
        raise SystemExit(f"STOP: {e}")


if __name__ == "__main__":
    main()
