"""Augmentation: background replacement keeps shape and label, reads only TRAIN images, the mask-coverage check stops
partial coverage, only seen corruption types are used in training. Run: python -m unittest discover -s tests -v
"""
import random
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_fake_data import make                                    # noqa: E402

import src.augment as augment                                      # noqa: E402
from src.augment import (BackgroundReplacer, SeenCorruptions, build_mask_index, build_train_pipeline,
                         check_mask_coverage, load_settings, procedural_background)   # noqa: E402
from src.data import LeafDataset                                   # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SET = load_settings(str(ROOT / "configs" / "augment_strong.yaml"))
BG = SET["background_replacement"]


def listing(pv_root: Path) -> pd.DataFrame:
    rows = [dict(path=f"{d.name}/{f.name}", label=i % 3, crop="c", condition="d")
            for i, d in enumerate(sorted(p for p in pv_root.iterdir() if p.is_dir())) for f in sorted(d.iterdir())]
    return pd.DataFrame(rows)


class TestAugment(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.pv, _ = make(self.tmp, n_pv=10, n_pd=2)
        self.df = listing(self.pv)
        self.train = self.df.iloc[::2].reset_index(drop=True)          # every second image is "train"
        self.other = self.df.iloc[1::2].reset_index(drop=True)         # the rest stands in for val / test

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_mask_index_matches_the_final_masked_naming(self):
        idx = build_mask_index(self.pv, self.train["path"].tolist(), BG)
        self.assertEqual(len(idx), len(self.train))
        self.assertTrue(all("_final_masked" in v for v in idx.values()))

    def test_coverage_below_threshold_stops_the_run(self):
        shutil.rmtree(self.tmp)
        self.tmp = Path(tempfile.mkdtemp())
        pv, _ = make(self.tmp, n_pv=10, n_pd=2, mask_keep=0.5)
        train = listing(pv)["path"].tolist()
        with self.assertRaises(RuntimeError) as cm:
            check_mask_coverage(pv, train, BG, verbose=False)
        self.assertIn("NOT run", str(cm.exception))
        with self.assertRaises(RuntimeError):                            # no segmented folder at all -> 0%
            shutil.rmtree(self.tmp / "plantvillage" / "segmented")
            check_mask_coverage(pv, train, BG, verbose=False)

    def test_full_coverage_passes(self):
        cov = check_mask_coverage(self.pv, self.train["path"].tolist(), BG, verbose=False)
        self.assertGreaterEqual(cov["fraction"], 0.95)

    def test_replacement_keeps_shape_and_label_and_changes_pixels(self):
        cov = check_mask_coverage(self.pv, self.train["path"].tolist(), BG, verbose=False)
        always = dict(BG, p=1.0)
        rep = BackgroundReplacer(self.pv, self.train["path"].tolist(), always, cov["index"], random.Random(0))
        ds = LeafDataset(self.train, self.pv, transform=None, text=None, pre_transform=rep)
        rel = self.train.loc[0, "path"]
        orig = Image.open(self.pv / rel).convert("RGB")
        new = rep(orig, rel)
        self.assertEqual(new.size, orig.size)
        self.assertNotEqual(list(new.getdata()), list(orig.getdata()))
        self.assertEqual(ds[0]["label"], int(self.train.loc[0, "label"]))     # the label travels with the row, untouched

    def test_backgrounds_are_drawn_only_from_train_images(self):
        cov = check_mask_coverage(self.pv, self.train["path"].tolist(), BG, verbose=False)
        rep = BackgroundReplacer(self.pv, self.train["path"].tolist(), dict(BG, p=1.0, procedural_share=0.0),
                                 cov["index"], random.Random(1))
        opened, real_open = [], Image.open

        def spy(fp, *a, **k):
            opened.append(str(fp))
            return real_open(fp, *a, **k)
        with mock.patch.object(augment.Image, "open", spy):
            for rel in self.train["path"][:15]:
                rep(real_open(self.pv / rel).convert("RGB"), rel)
        colour = [p for p in opened if f"{Path(self.pv)}" in p]
        train_full = {str(self.pv / r) for r in self.train["path"]}
        forbidden = {str(self.pv / r) for r in self.other["path"]}
        self.assertTrue(colour)
        self.assertTrue(set(colour) <= train_full, "a non-train image was opened")
        self.assertFalse(set(colour) & forbidden)

    def test_pipeline_output_shape_with_and_without_background(self):
        for bg in (False, True):
            pre, tf = build_train_pipeline(SET, 48, bg, self.pv, self.train["path"].tolist(), verbose=False)
            rel = self.train.loc[0, "path"]
            x = tf(pre(Image.open(self.pv / rel).convert("RGB"), rel))
            self.assertEqual(tuple(x.shape), (3, 48, 48))
            self.assertTrue(torch.isfinite(x).all())

    def test_training_corruptions_use_seen_types_only(self):
        used = []
        real = augment.apply_corruption
        with mock.patch.object(augment, "apply_corruption", lambda img, t, sev, seed, lv: used.append(t) or img):
            sc = SeenCorruptions(dict(SET, augment=dict(SET["augment"], corrupt=dict(SET["augment"]["corrupt"],
                                 p={t: 1.0 for t in SET["corruptions"]["seen_types"]}))), random.Random(0))
            for _ in range(20):
                sc(Image.new("RGB", (16, 16)))
        self.assertEqual(set(used), set(SET["corruptions"]["seen_types"]))
        self.assertFalse(set(used) & set(SET["corruptions"]["heldout_types"]))
        self.assertIs(real, augment.apply_corruption)

    def test_procedural_backgrounds_have_the_requested_size(self):
        rng = random.Random(3)
        for _ in range(12):
            self.assertEqual(procedural_background((40, 30), rng).size, (40, 30))


if __name__ == "__main__":
    unittest.main()
