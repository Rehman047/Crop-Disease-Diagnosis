"""Operating-point invariants: only ID-val F1, latency, size and params matter; deterministic; ties and tol behave.
Run: python -m unittest discover -s tests -v
"""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.operating_point import ALLOWED, gather_inputs, load_rule, select

ROOT = Path(__file__).resolve().parent.parent
RULE = load_rule(str(ROOT / "configs" / "operating_point.yaml"))


def row(name, val, cpu, size=10.0, params=1e6, **extra):
    return dict(design=name, val_macro_f1=val, params=params, cpu_ms=cpu, size_mb=size, **extra)


class TestRule(unittest.TestCase):
    def test_winner_is_fastest_within_tol_of_the_best_feasible(self):
        rows = [row("a0_image_only", 0.9990, 50), row("a1_text_only", 0.9975, 5),      # 0.0015 below best: a candidate
                row("a1_image_text_crop_only", 0.9960, 1)]                              # 0.003 below best: not a candidate
        r = select(rows, RULE)
        self.assertEqual(r["best"], "a0_image_only")
        self.assertEqual(r["candidates"], ["a0_image_only", "a1_text_only"])
        self.assertEqual(r["winner"], "a1_text_only")

    def test_infeasible_designs_are_excluded_even_if_best(self):
        rows = [row("a0_image_only", 0.99, 150), row("a1_text_only", 0.97, 50, params=30e6),
                row("a1_image_text_crop_only", 0.90, 20)]
        self.assertEqual(select(rows, RULE)["winner"], "a1_image_text_crop_only")
        self.assertIsNone(select([row("a0_image_only", 0.9, 500)], RULE)["winner"])

    def test_ties_go_to_smaller_size_then_listing_order(self):
        rows = [row("a2_late", 0.99, 10, size=9), row("a0_image_only", 0.99, 10, size=9),
                row("a1_text_only", 0.99, 10, size=12)]
        self.assertEqual(select(rows, RULE)["winner"], "a0_image_only")                # listed first among equals
        rows[0]["size_mb"] = 8
        self.assertEqual(select(rows, RULE)["winner"], "a2_late")                      # smaller size wins first

    def test_deterministic_and_tol_zero_picks_the_best(self):
        rows = [row("a0_image_only", 0.9990, 50), row("a1_text_only", 0.9985, 5)]
        self.assertEqual(select(rows, RULE), select(list(reversed(rows))[::-1], RULE))
        self.assertEqual(select(rows, RULE, tol=0.0)["winner"], "a0_image_only")
        self.assertEqual(select(rows, RULE, tol=0.005)["winner"], "a1_text_only")

    def test_extra_columns_such_as_test_or_shifted_scores_cannot_change_the_winner(self):
        base = [row("a0_image_only", 0.9990, 50), row("a1_text_only", 0.9985, 5), row("a2_late", 0.9990, 40)]
        noisy = [dict(r, id_test_macro_f1=x, shifted_macro_f1=1 - x) for r, x in zip(base, (0.1, 0.9, 0.5))]
        other = [dict(r, id_test_macro_f1=x, shifted_macro_f1=1 - x) for r, x in zip(base, (0.9, 0.1, 0.2))]
        w = select(base, RULE)["winner"]
        self.assertEqual(select(noisy, RULE)["winner"], w)
        self.assertEqual(select(other, RULE)["winner"], w)
        self.assertEqual(set(select(noisy, RULE)["table"][0]) - {"feasible", "is_candidate"}, set(ALLOWED))

    def test_gather_reads_only_validation_f1_from_metrics_files(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            for exp, val in (("a0_image_only", 0.99), ("a1_text_only", 0.98)):
                for s, test, shifted in ((1, 0.1, 0.9), (2, 0.9, 0.1)):
                    d = tmp / "runs" / exp / f"seed_{s}"
                    d.mkdir(parents=True)
                    (d / "metrics.json").write_text(json.dumps(dict(
                        val_macro_f1=val, id_test=dict(macro_f1=test), shifted_test=dict(macro_f1=shifted))))
            cfg = dict(paths=dict(results_dir=str(tmp), previous_results=None), experiment_name="x")
            bench = pd.DataFrame([dict(design="a0_image_only", params=1e6, cpu_ms_t1_mean=9.0, size_mb=4.0),
                                  dict(design="a1_text_only", params=2e5, cpu_ms_t1_mean=3.0, size_mb=1.0)])
            rows = gather_inputs(cfg, ["a0_image_only", "a1_text_only", "a2_late"], bench, RULE)
            self.assertEqual([r["design"] for r in rows], ["a0_image_only", "a1_text_only"])   # a2_late: not available
            self.assertTrue(all(set(r) == set(ALLOWED) for r in rows))
            self.assertAlmostEqual(rows[0]["val_macro_f1"], 0.99)
        finally:
            shutil.rmtree(tmp)

    def test_preregistered_defaults(self):
        self.assertEqual((RULE["params_m_max"], RULE["cpu_latency_ms_max"], RULE["tol"], RULE["latency_threads"]),
                         (25, 100, 0.002, 1))
        self.assertEqual(RULE["sensitivity_tols"], [0, 0.001, 0.002, 0.005])


if __name__ == "__main__":
    unittest.main()
