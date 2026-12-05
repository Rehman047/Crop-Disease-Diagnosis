"""Text sweep: deterministic notes, wrong-rate behaviour, mismatched pairs, and that the image-feature shortcut gives
exactly the logits of the full forward pass. Run: python -m unittest discover -s tests -v
"""
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.model import build_model
from src.plan import BASE_PATH, experiment_config, load_plan
from src.quantize import load_efficiency
from src.text import TextSource, load_symptom_bank
from src.text_sweep import (build_conditions, crossing_statement, empty_tensors, logits_from_features,
                            mismatch_pairs, modified_text_cfg, text_tensors)

ROOT = Path(__file__).resolve().parent.parent
PLAN = load_plan(str(ROOT / "configs" / "ablations.yaml"))
EFF = load_efficiency(str(ROOT / "configs" / "efficiency.yaml"))
CFG = experiment_config(str(ROOT / BASE_PATH), PLAN, "a1_image_text_full", pretrained=False)
TEXT = dict(CFG["text"], bank_path=str(ROOT / "configs" / "symptom_bank.yaml"))


def fake_frame(n=40):
    conds = sorted(load_symptom_bank(TEXT["bank_path"]))[:5]
    rows = [dict(path=f"img_{i}.jpg", label=i % 5, crop="tomato", condition=conds[i % 5]) for i in range(n)]
    df = pd.DataFrame(rows)
    mapping = pd.DataFrame(dict(crop=["tomato"] * 5, condition=conds))
    return df, mapping


class TestNotes(unittest.TestCase):
    def test_conditions_are_deterministic_and_do_not_touch_the_config(self):
        df, mapping = fake_frame()
        before = dict(TEXT)
        a = build_conditions(df, mapping, TEXT, EFF["text_sweep"])
        b = build_conditions(df, mapping, TEXT, EFF["text_sweep"])
        self.assertEqual(TEXT, before)                               # the stored text config is untouched
        for x, y in zip(a, b):
            self.assertEqual(x[0], y[0])
            self.assertTrue(torch.equal(x[3], y[3]) and torch.equal(x[4], y[4]), x[0])
        self.assertEqual([c[0] for c in a][-2:], ["empty", "mismatched"])
        self.assertEqual(len(a), 6 + 5 + 2)

    def test_default_noise_point_is_the_same_in_both_sweeps(self):
        df, mapping = fake_frame()
        c = {x[0]: x for x in build_conditions(df, mapping, TEXT, EFF["text_sweep"])}
        self.assertTrue(torch.equal(c["wrong_0.15"][3], c["missing_0.2"][3]))   # wrong .15 + missing .2 is one setting

    def test_wrong_rate_zero_gives_no_wrong_notes_and_one_gives_all(self):
        df, mapping = fake_frame(60)
        for p, expect in ((0.0, 0), (1.0, "all")):
            src = TextSource(modified_text_cfg(TEXT, p, 0.0), mapping, train=False)
            kinds = [src(r.crop, r.condition, r.path)[2]["symptom_kind"] for r in df.itertuples()]
            self.assertEqual(kinds.count("wrong"), 0 if expect == 0 else len(kinds))
        src = TextSource(modified_text_cfg(TEXT, 0.0, 1.0), mapping, train=False)
        self.assertTrue(all(src(r.crop, r.condition, r.path)[2]["symptom_kind"] == "missing" for r in df.itertuples()))

    def test_empty_note_has_no_words(self):
        ids, mask = empty_tensors(3, TEXT)
        self.assertEqual(float(mask.sum()), 0.0)
        self.assertEqual(int(ids.sum()), 0)

    def test_mismatched_pairs_always_cross_classes_and_are_reproducible(self):
        labels = np.arange(100) % 7
        p1, p2 = mismatch_pairs(labels, 0), mismatch_pairs(labels, 0)
        self.assertTrue(np.array_equal(p1, p2))
        self.assertTrue((labels[p1] != labels).all())
        self.assertFalse(np.array_equal(p1, mismatch_pairs(labels, 1)))

    def test_text_tensors_differ_between_noise_levels(self):
        df, mapping = fake_frame()
        a, _ = text_tensors(df, mapping, modified_text_cfg(TEXT, 0.0, 0.0))
        b, _ = text_tensors(df, mapping, modified_text_cfg(TEXT, 1.0, 0.0))
        self.assertFalse(torch.equal(a, b))


class TestFeatureShortcut(unittest.TestCase):
    def test_shortcut_equals_the_full_forward_pass(self):
        cfg = experiment_config(str(ROOT / BASE_PATH), PLAN, "a4_mobilenet_v3_small", pretrained=False)
        torch.manual_seed(0)
        model = build_model(cfg, 6).eval()
        x = torch.randn(5, 3, 64, 64)
        T, G, B = TEXT["max_tokens"], TEXT["max_ngrams"], TEXT["buckets"]
        ids, mask = torch.randint(1, B, (5, T, G)), torch.ones(5, T)
        ids[0, 8:], mask[0, 8:] = 0, 0
        with torch.no_grad():
            full = model(x, ids, mask)[0]
            img = torch.flatten(model.pool(model.features(x)), 1)
        fast = logits_from_features(model, img, ids, mask, torch.device("cpu"), batch=2)
        self.assertTrue(torch.allclose(full, fast, atol=1e-6))


class TestStatement(unittest.TestCase):
    def rows(self, ys, std=0.0005):
        return pd.DataFrame(dict(model="m", kind="wrong", param=[0.0, 0.5, 1.0], macro_f1_mean=ys, macro_f1_std=std))

    def test_crossing_is_interpolated_between_grid_points(self):
        r = crossing_statement(self.rows([0.99, 0.97, 0.90]), "m", "img", 0.95, 0.001)
        self.assertAlmostEqual(r["crossing"], 0.5 + (0.97 - 0.95) / (0.97 - 0.90) * 0.5)
        self.assertIn("between wrong-symptom rates 0.50 and 1.00", r["text"])

    def test_never_below_and_always_below(self):
        self.assertIsNone(crossing_statement(self.rows([0.99, 0.98, 0.97]), "m", "img", 0.90, 0.0)["crossing"])
        self.assertEqual(crossing_statement(self.rows([0.8, 0.7, 0.6]), "m", "img", 0.90, 0.0)["crossing"], 0.0)

    def test_a_gap_inside_the_noise_is_not_reported_as_a_crossing(self):
        # 0.001 below the reference with std 0.002: not > 2 std, and below min_effect 0.002 -> "within noise"
        r = crossing_statement(self.rows([0.99, 0.95, 0.949], std=0.002), "m", "img", 0.95, 0.002)
        self.assertIsNone(r["crossing"])
        self.assertIn("within noise", r["text"])
        # a big gap but huge std is also noise
        self.assertIsNone(crossing_statement(self.rows([0.99, 0.97, 0.90], std=0.05), "m", "img", 0.95, 0.001)["crossing"])
        # a tiny std but a gap smaller than min_effect is noise too
        self.assertIsNone(crossing_statement(self.rows([0.99, 0.951, 0.9495], std=0.0001), "m", "img", 0.95, 0.0)["crossing"])

    def test_a_clear_gap_is_still_reported_with_the_real_bracket(self):
        r = crossing_statement(self.rows([0.99, 0.96, 0.90]), "m", "img", 0.95, 0.0005)
        self.assertIsNotNone(r["crossing"])
        self.assertGreater(r["crossing"], 0.5)


if __name__ == "__main__":
    unittest.main()
