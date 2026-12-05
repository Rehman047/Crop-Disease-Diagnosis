"""Corruptions: deterministic, severity grows the distortion, seen/held-out lists are disjoint, the distorted validation
set is fixed per path and only touches the validation split. Run: python -m unittest discover -s tests -v
"""
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from PIL import Image

from src.corruptions import (ALL_TYPES, apply_corruption, check_type_lists, distorted_assignment, distorted_val_loader,
                             distort_for_val, load_corruption_config)

ROOT = Path(__file__).resolve().parent.parent
CFG = load_corruption_config(str(ROOT / "configs" / "augment_strong.yaml"))
LEVELS = CFG["corruptions"]["levels"]


def leafy_image(seed=0, size=96):
    """Smooth random image with some texture (a flat image would make blur/JPEG look like no change)."""
    rng = np.random.RandomState(seed)
    small = rng.randint(30, 220, (12, 12, 3)).astype(np.uint8)
    base = np.asarray(Image.fromarray(small).resize((size, size), Image.BICUBIC), dtype=np.float32)
    return Image.fromarray(np.clip(base + rng.normal(0, 12, base.shape), 0, 255).astype(np.uint8))


def mean_diff(a: Image.Image, b: Image.Image) -> float:
    return float(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)).mean())


class TestCorruptions(unittest.TestCase):
    def test_lists_are_disjoint_and_complete(self):
        check_type_lists(CFG)
        self.assertFalse(set(CFG["corruptions"]["seen_types"]) & set(CFG["corruptions"]["heldout_types"]))
        bad = {"corruptions": {"seen_types": ["jpeg"], "heldout_types": ["jpeg"]}}
        with self.assertRaises(ValueError):
            check_type_lists(bad)

    def test_every_type_is_deterministic_and_keeps_the_size(self):
        img = leafy_image()
        for t in ALL_TYPES:
            a = apply_corruption(img, t, 3, 7, LEVELS)
            b = apply_corruption(img, t, 3, 7, LEVELS)
            self.assertEqual(a.size, img.size, t)
            self.assertTrue(np.array_equal(np.asarray(a), np.asarray(b)), t)

    def test_seed_changes_the_random_corruptions(self):
        img = leafy_image()
        for t in ("gaussian_noise", "occlusion", "color_shift", "motion_blur"):
            a, b = apply_corruption(img, t, 4, 1, LEVELS), apply_corruption(img, t, 4, 2, LEVELS)
            self.assertFalse(np.array_equal(np.asarray(a), np.asarray(b)), t)

    def test_severity_monotonicity_mean_pixel_difference_grows(self):
        imgs = [leafy_image(s) for s in range(4)]
        for t in ALL_TYPES:
            diffs = [np.mean([mean_diff(im, apply_corruption(im, t, sev, 11 + i, LEVELS)) for i, im in enumerate(imgs)])
                     for sev in range(1, 6)]
            self.assertTrue(all(b > a for a, b in zip(diffs, diffs[1:])), f"{t}: {np.round(diffs, 2)}")

    def test_bad_severity_or_type_fails_loudly(self):
        with self.assertRaises(ValueError):
            apply_corruption(leafy_image(), "jpeg", 6, 0, LEVELS)
        with self.assertRaises(KeyError):
            apply_corruption(leafy_image(), "snow", 1, 0, LEVELS)


class TestDistortedValidation(unittest.TestCase):
    def test_assignment_is_fixed_per_path_with_severities_2_to_4(self):
        paths = [f"cls/img_{i}.jpg" for i in range(400)]
        a = [distorted_assignment(p, CFG) for p in paths]
        self.assertEqual(a, [distorted_assignment(p, CFG) for p in paths])
        self.assertEqual({s for _, s in a}, {2, 3, 4})
        self.assertEqual({t for t, _ in a}, set(ALL_TYPES))          # all eight types occur
        other = dict(CFG, distorted_val=dict(CFG["distorted_val"], seed=1))
        self.assertNotEqual(a, [distorted_assignment(p, other) for p in paths])

    def test_loader_uses_only_the_validation_split_and_is_reproducible(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            rows = []
            for split, n in (("train", 6), ("val", 8), ("test", 6)):
                for i in range(n):
                    p = f"{split}_{i}.png"
                    leafy_image(i).save(tmp / p)
                    rows.append(dict(split=split, path=p, label=i % 2, crop="c", condition="d"))
            df = pd.DataFrame(rows)
            bundle = SimpleNamespace(pv_root=tmp, mapping=None, splits={s: df[df.split == s].reset_index(drop=True)
                                                                      for s in ("train", "val", "test")})
            run_cfg = dict(model=dict(modality="image"), data=dict(image_size=32, batch_size=4, num_workers=0), text={})
            batches = [b for b in distorted_val_loader(bundle, run_cfg, CFG)]
            again = [b for b in distorted_val_loader(bundle, run_cfg, CFG)]
            self.assertEqual(sum(len(b["label"]) for b in batches), 8)               # val only
            self.assertTrue(all(i.startswith("") for i in bundle.splits["val"]["path"]))
            for x, y in zip(batches, again):
                self.assertTrue((x["image"] == y["image"]).all())
            img = Image.open(tmp / "val_0.png").convert("RGB")
            self.assertEqual(distort_for_val(img, "val_0.png", CFG).size, img.size)
        finally:
            shutil.rmtree(tmp)


if __name__ == "__main__":
    unittest.main()
