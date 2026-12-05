"""Dominance on hand-built cases (strict and noise-aware) and the table reasons. Run: python -m unittest discover -s tests -v"""
import unittest

import pandas as pd

from src.pareto import dominates, dominators, front_mask, pareto_table


class TestDominance(unittest.TestCase):
    # points are (quality, cost): higher quality and lower cost are better
    def test_strict_basic_cases(self):
        self.assertTrue(dominates((0.99, 10), (0.98, 20)))          # better and cheaper
        self.assertTrue(dominates((0.99, 10), (0.99, 20)))          # equal quality, cheaper
        self.assertTrue(dominates((0.99, 10), (0.98, 10)))          # better, equal cost
        self.assertFalse(dominates((0.99, 10), (0.99, 10)))         # identical: nobody dominates
        self.assertFalse(dominates((0.99, 20), (0.98, 10)))         # trade-off: neither dominates
        self.assertFalse(dominates((0.98, 10), (0.99, 20)))

    def test_noise_aware_treats_small_quality_gaps_as_ties(self):
        a, b = (0.9970, 10.0), (0.9980, 20.0)                       # a is faster, 0.001 worse
        self.assertFalse(dominates(a, b, 0.0))                      # strict: a trade-off
        self.assertTrue(dominates(a, b, 0.002))                     # noise-aware: a gap inside tol -> a is just faster
        self.assertFalse(dominates(b, a, 0.002))
        c = (0.9900, 10.0)                                          # 0.008 worse: a real loss, still a trade-off
        self.assertFalse(dominates(c, b, 0.002))

    def test_equal_cost_within_tolerance_is_a_tie(self):
        self.assertFalse(dominates((0.9990, 10), (0.9980, 10), 0.002))
        self.assertFalse(dominates((0.9980, 10), (0.9990, 10), 0.002))
        self.assertTrue(dominates((0.9990, 10), (0.9950, 10), 0.002))

    def test_front_strict_vs_noise_aware(self):
        pts = [(0.9990, 30.0), (0.9985, 10.0), (0.9900, 5.0), (0.9900, 40.0)]
        strict = front_mask(pts, 0.0)
        noise = front_mask(pts, 0.002)
        self.assertEqual(strict, [True, True, True, False])         # the 40 ms one is dominated either way
        self.assertEqual(noise, [False, True, True, False])         # 0.0005 F1 gap no longer justifies 3x latency
        self.assertEqual(dominators(pts, 0.0)[3], [0, 1, 2])

    def test_table_columns_and_reasons_use_real_numbers(self):
        df = pd.DataFrame(dict(design=["big", "small", "slow"], strategy=["baseline", "INT8", "baseline"],
                               f1_mean=[0.9990, 0.9985, 0.9900], f1_std=[0.001] * 3, cpu_ms=[30.0, 10.0, 40.0],
                               size_mb=[20.0, 5.0, 25.0], hc_mean=[0.99] * 3, ece_mean=[0.01, 0.01, 0.02]))
        t = pareto_table(df, 0.002).set_index("design")
        self.assertTrue(t.loc["big", "is_on_front"] and not t.loc["big", "is_on_front_noise_aware"])
        self.assertIn("Dominated by small", t.loc["big", "reason"])
        self.assertEqual(t.loc["slow", "dominated_by"], "big, small")
        self.assertIn("40.0 ms", t.loc["slow", "reason"])
        for c in ("front_f1_size_strict", "front_ece_latency_noise_aware", "front_recall_latency_strict"):
            self.assertIn(c, t.columns)

    def test_non_viable_design_is_marked_and_never_on_the_front_or_a_dominator(self):
        df = pd.DataFrame(dict(design=["good", "text_only"], strategy=["baseline"] * 2, f1_mean=[0.99, 0.55],
                               f1_std=[0.001] * 2, cpu_ms=[30.0, 2.0], size_mb=[20.0, 1.0], hc_mean=[0.9, 0.5],
                               ece_mean=[0.01, 0.2]))
        t = pareto_table(df, 0.002).set_index("design")
        self.assertFalse(t.loc["text_only", "is_on_front"])
        self.assertIn("non-viable (clean ID F1 < 0.9)", t.loc["text_only", "reason"])
        self.assertTrue(t.loc["good", "is_on_front"])                # the 2 ms non-viable design does not dominate it
        self.assertEqual(t.loc["good", "dominated_by"], "")

    def test_effectively_tied_needs_both_f1_and_latency_within_tolerance(self):
        mk = lambda lat_b: pd.DataFrame(dict(design=["a", "b"], strategy=["baseline"] * 2, f1_mean=[0.9990, 0.9985],
                                             f1_std=[0.001] * 2, cpu_ms=[30.0, lat_b], size_mb=[20.0] * 2,
                                             hc_mean=[0.99] * 2, ece_mean=[0.01] * 2))
        near = pareto_table(mk(29.0), 0.002).set_index("design")        # 0.0005 F1, 3.3% latency -> tied
        self.assertIn("Effectively tied", near.loc["a", "reason"])
        far = pareto_table(mk(15.0), 0.002).set_index("design")         # same F1 gap but half the latency -> not tied
        self.assertNotIn("Effectively tied", far.loc["a", "reason"])
        self.assertIn("Dominated by b", far.loc["a", "reason"])


if __name__ == "__main__":
    unittest.main()
