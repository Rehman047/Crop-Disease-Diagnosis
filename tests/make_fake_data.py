"""Tiny SYNTHETIC PlantVillage-style and PlantDoc-style folders, for testing the code on a laptop CPU.

WARNING: the images are random coloured blobs. Any metric computed on them is meaningless. Smoke results must never
be copied into results/ as findings. The folder NAMES follow the real PlantVillage and PlantDoc patterns, so the
class-intersection and note-writing code is exercised the same way it is on Kaggle.

Usage:  python tests/make_fake_data.py /path/to/outdir
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# (PlantVillage folder, PlantDoc folder): the pairs produce a non-trivial intersection.
PAIRS = [
    ("Tomato___Late_blight", "Tomato leaf late blight"),
    ("Tomato___healthy", "Tomato leaf"),
    ("Potato___Early_blight", "Potato leaf early blight"),
    ("Corn_(maize)___Common_rust_", "Corn rust leaf"),
    ("Corn_(maize)___Northern_Leaf_Blight", "Corn leaf blight"),
    ("Apple___Cedar_apple_rust", "Apple rust leaf"),
    ("Tomato___Tomato_mosaic_virus", "Tomato leaf mosaic virus"),
    ("Tomato___Target_Spot", "Tomato leaf target spot"),
    ("Tomato___Leaf_Mold", "Tomato mold leaf"),
]
# Folders that exist in ONE dataset only: the code must report them as dropped, not crash.
PV_ONLY = ["Grape___Esca_(Black_Measles)", "Strawberry___Leaf_scorch"]
PD_ONLY = ["Peach leaf"]


def _leaf(seed: int, cls_i: int, bg: int, size: int = 64) -> Image.Image:
    """A coloured blob pattern. Colour depends on the class so the model has something to learn (or not)."""
    r = np.random.RandomState(seed)
    im = Image.new("RGB", (size, size), (bg, bg, bg))
    d = ImageDraw.Draw(im)
    col = (40 + cls_i * 37 % 200, 200 - cls_i * 23 % 150, 60 + cls_i * 41 % 180)
    for _ in range(3 + cls_i % 4):
        x, y = r.randint(8, size - 24, 2)
        d.ellipse([x, y, x + r.randint(8, 20), y + r.randint(8, 20)], fill=col)
    return im


def _segmented(img: Image.Image, bg: int) -> Image.Image:
    """Like PlantVillage's `segmented/` folder: the same photo with the background replaced by black."""
    a = np.asarray(img).copy()
    a[(a == bg).all(axis=2)] = 0
    return Image.fromarray(a)


def make(out: Path, n_pv: int = 24, n_pd: int = 6, seed: int = 0, masks: bool = True, mask_keep: float = 1.0) -> tuple:
    """Create the folders under `out`. Returns (plantvillage_root, plantdoc_root).

    masks=True also writes a sibling `segmented/` folder (`<stem>_final_masked.jpg`, black background), the way the real
    PlantVillage ships it. mask_keep < 1 leaves some masks out, to test the coverage check.
    """
    rng = np.random.RandomState(seed)
    pv_root = out / "plantvillage" / "color"
    seg_root = out / "plantvillage" / "segmented"
    pd_root = out / "plantdoc"
    for i, (pv, _) in enumerate(PAIRS + [(p, None) for p in PV_ONLY]):
        d = pv_root / pv
        d.mkdir(parents=True, exist_ok=True)
        for k in range(n_pv):
            # Images come in pairs (k // 2 shares a base); the odd ones are rotated copies: near-duplicates.
            base = _leaf(1000 * i + k // 2, i, 240)
            if k % 2:
                base = base.rotate(90)
            base.save(d / f"{k}.jpg")
            if masks and (k % 10) / 10 < mask_keep:
                (seg_root / pv).mkdir(parents=True, exist_ok=True)
                _segmented(base, 240).save(seg_root / pv / f"{k}_final_masked.jpg")
    for split in ("train", "test"):
        for i, (_, pd_name) in enumerate(PAIRS + [(None, p) for p in PD_ONLY]):
            d = pd_root / split / pd_name
            d.mkdir(parents=True, exist_ok=True)
            for k in range(n_pd if split == "train" else max(2, n_pd // 2)):
                _leaf(5000 + 100 * i + k, i, int(rng.randint(60, 200))).save(d / f"{k}.jpg")
    return pv_root, pd_root


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    pv, pdr = make(Path(sys.argv[1]))
    print("PlantVillage-style root:", pv)
    print("PlantDoc-style root:    ", pdr)
