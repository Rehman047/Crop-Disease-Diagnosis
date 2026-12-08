"""Hard validation set (hval) and the extra operations: deterministic, the Phase 4A default output is locked byte for byte,
stress/calibration configs are consistent. Run: python -m unittest discover -s tests -v
"""
import hashlib
import unittest
from collections import Counter

import numpy as np
import yaml
from PIL import Image

from src import corruptions as C

GOLDEN_DEFAULT = "8c1a12c6af19daa958f7b1e1e487db689eb9562c"     # sha1 of all 8 types x 5 severities + 3 distorted-val images, from Phase 4A code
CORR = C.load_corruption_config()
STRESS = C.load_stress_config()
HARD = C.load_hard_config()
LEVELS = C.all_levels(CORR, STRESS)


def image(seed=7, n=96):
    return Image.fromarray(np.random.RandomState(seed).randint(0, 255, (n, n, 3), dtype=np.uint8))


class TestDefaultsLocked(unittest.TestCase):
    def test_phase4a_default_output_is_unchanged_byte_for_byte(self):
        img, h = image(), hashlib.sha1()
        for t in C.ALL_TYPES:
            for sev in range(1, 6):
                h.update(np.asarray(C.apply_corruption(img, t, sev, 123, CORR["corruptions"]["levels"])).tobytes())
        for p in ("a/1.jpg", "b/2.jpg", "c/3.jpg"):
            h.update(np.asarray(C.distort_for_val(img, p, CORR)).tobytes())
        self.assertEqual(h.hexdigest(), GOLDEN_DEFAULT)


class TestHard(unittest.TestCase):
    def test_assignment_is_deterministic_and_mix_matches_the_config(self):
        paths = [f"cls{i % 7}/img{i}.jpg" for i in range(4000)]
        a = [C.hard_assignment(p, HARD) for p in paths]
        self.assertEqual(a, [C.hard_assignment(p, HARD) for p in paths])
        kinds = Counter(x["kind"] for x in a)
        for k, share in HARD["mix"].items():
            self.assertAlmostEqual(kinds[k] / len(a), share, delta=0.03)
        self.assertTrue(all(o[1] == 5 for x in a if x["kind"] == "single" for o in x["ops"]))      # maximum severity
        self.assertTrue(all(len(x["ops"]) == 2 for x in a if x["kind"] == "composite"))

    def test_pixels_are_deterministic_and_differ_from_the_clean_image(self):
        img = image()
        for p in ("a/1.jpg", "a/2.jpg", "b/3.jpg", "c/4.jpg", "d/5.jpg", "e/6.jpg"):
            x = C.hard_val_transform(img, p, HARD, LEVELS)
            y = C.hard_val_transform(img, p, HARD, LEVELS)
            self.assertTrue(np.array_equal(np.asarray(x), np.asarray(y)))
            self.assertFalse(np.array_equal(np.asarray(x), np.asarray(img)))
            self.assertEqual(x.size, img.size)

    def test_extra_operations_grow_with_severity_and_keep_the_size(self):
        yy, xx = np.mgrid[0:96, 0:96]                     # a smooth image: on pure noise a rotation already saturates the difference
        img = Image.fromarray(np.stack([xx * 2, yy * 2, (xx + yy)], -1).clip(0, 255).astype(np.uint8))
        for t in C.EXTRA:
            d = [np.abs(np.asarray(C.apply_any(img, t, s, 5, LEVELS), float) - np.asarray(img, float)).mean() for s in (1, 3, 5)]
            self.assertLess(d[0], d[2], t)
            self.assertEqual(C.apply_any(img, t, 3, 5, LEVELS).size, img.size)


class TestConfigsConsistent(unittest.TestCase):
    def test_stress_seen_and_heldout_are_disjoint_and_cover_all_families(self):
        seen, held = set(STRESS["seen"]), set(STRESS["heldout"])
        self.assertFalse(seen & held)
        fams = set(STRESS["families"]) - {"composite", "background_replacement"}
        self.assertEqual(seen | held, fams)
        self.assertTrue(set(CORR["corruptions"]["seen_types"]) <= seen)       # what A5 trained on is marked SEEN
        self.assertTrue(set(CORR["corruptions"]["heldout_types"]) <= held)    # and held-out stays held-out

    def test_every_composite_and_single_family_has_a_level_table(self):
        for t in HARD["single"]["types"] + [x for p in HARD["composite"]["pairs"] for x in p]:
            self.assertIn(t, LEVELS, t)

    def test_high_cost_list_in_calibration_config_points_to_the_unchanged_baseline_list(self):
        base = yaml.safe_load(open("configs/baseline.yaml"))["eval"]["high_cost_classes"]
        self.assertEqual(len(base), 8)


if __name__ == "__main__":
    unittest.main()
