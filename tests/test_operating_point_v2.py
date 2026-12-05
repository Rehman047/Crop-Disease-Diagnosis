"""Operating point v2 (robustness-aware): hand-built cases, the structural input guarantee, and the pre-registered defaults.
ID-test and PlantDoc values must never change the winner. Run: python -m unittest discover -s tests -v
"""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.operating_point import ALLOWED_V2, gather_inputs_v2, load_rule_v2, select_v2

ROOT = Path(__file__).resolve().parent.parent
RULE = load_rule_v2(str(ROOT / "configs" / "operating_point_v2.yaml"))


def row(name, clean, dist, cpu, size=10.0, params=1e6, **extra):
    return dict(design=name, val_macro_f1=clean, dval_macro_f1=dist, params=params, cpu_ms=cpu, size_mb=size, **extra)


class TestRuleV2(unittest.TestCase):
    def test_robust_design_beats_the_fragile_clean_winner(self):
        rows = [row("a0_image_only", 0.9990, 0.80, 25), row("r1b_bgmix_image", 0.9970, 0.93, 26),
                row("a4_mobilenet_v3_small", 0.9930, 0.99, 12)]       # 0.006 below the best clean: dropped
        r = select_v2(rows, RULE)
        self.assertEqual(r["kept"], ["a0_image_only", "r1b_bgmix_image"])
        self.assertEqual(r["winner"], "r1b_bgmix_image")

    def test_clean_margin_filters_before_robustness_is_considered(self):
        rows = [row("a0_image_only", 0.9990, 0.70, 25), row("a4_resnet18", 0.9800, 0.99, 40)]   # 0.019 below: not kept
        self.assertEqual(select_v2(rows, RULE)["winner"], "a0_image_only")

    def test_lowest_latency_among_candidates_within_tol_d(self):
        rows = [row("a0_image_only", 0.999, 0.900, 30), row("a4_resnet18", 0.998, 0.897, 20), row("a2_late", 0.998, 0.880, 5)]
        r = select_v2(rows, RULE)
        self.assertEqual(r["candidates"], ["a0_image_only", "a4_resnet18"])    # a2_late is 0.02 below the best distorted F1
        self.assertEqual(r["winner"], "a4_resnet18")
        self.assertEqual(select_v2(rows, RULE, tol_d=0.0)["winner"], "a0_image_only")
        self.assertEqual(select_v2(rows, RULE, tol_d=0.05)["winner"], "a2_late")

    def test_infeasible_designs_are_excluded_and_ties_follow_size_then_listing(self):
        rows = [row("a0_image_only", 0.99, 0.9, 150), row("a1_text_only", 0.99, 0.9, 50, params=30e6)]
        self.assertIsNone(select_v2(rows, RULE)["winner"])
        rows = [row("a2_late", 0.99, 0.9, 10, size=9), row("a0_image_only", 0.99, 0.9, 10, size=9),
                row("a1_text_only", 0.99, 0.9, 10, size=12)]
        self.assertEqual(select_v2(rows, RULE)["winner"], "a0_image_only")     # listed first among equals
        rows[0]["size_mb"] = 8
        self.assertEqual(select_v2(rows, RULE)["winner"], "a2_late")           # smaller size first

    def test_test_and_plantdoc_columns_cannot_change_the_winner(self):
        base = [row("a0_image_only", 0.999, 0.90, 30), row("a4_resnet18", 0.998, 0.897, 20), row("a2_late", 0.995, 0.91, 40)]
        w = select_v2(base, RULE)["winner"]
        for x in (0.0, 0.5, 1.0):
            noisy = [dict(r, id_test_macro_f1=x * (i + 1) % 1, shifted_macro_f1=1 - x, shifted_ece=x) for i, r in enumerate(base)]
            res = select_v2(noisy, RULE)
            self.assertEqual(res["winner"], w)
            self.assertEqual(set(res["table"][0]) - {"feasible", "kept", "is_candidate"}, set(ALLOWED_V2))

    def test_gather_reads_validation_numbers_only_and_needs_distorted_metrics(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            for exp, val, dist in (("a0_image_only", 0.99, 0.80), ("a1_text_only", 0.98, None)):
                for s, test, shifted in ((1, 0.1, 0.9), (2, 0.9, 0.1)):
                    d = tmp / "runs" / exp / f"seed_{s}"
                    d.mkdir(parents=True)
                    m = dict(val_macro_f1=val, id_test=dict(macro_f1=test), shifted_test=dict(macro_f1=shifted))
                    if dist is not None:
                        m["val_distorted"] = dict(macro_f1=dist)
                    (d / "metrics.json").write_text(json.dumps(m))
            cfg = dict(paths=dict(results_dir=str(tmp), previous_results=None), experiment_name="x")
            bench = pd.DataFrame([dict(design=n, params=1e6, cpu_ms_t1_mean=9.0, size_mb=4.0) for n in ("a0_image_only", "a1_text_only")])
            rows, missing = gather_inputs_v2(cfg, ["a0_image_only", "a1_text_only", "a2_late"], bench, RULE)
            self.assertEqual([r["design"] for r in rows], ["a0_image_only"])
            self.assertEqual(dict(missing), {"a1_text_only": "no distorted-validation metrics", "a2_late": "no runs"})
            self.assertEqual(set(rows[0]), set(ALLOWED_V2))
            self.assertAlmostEqual(rows[0]["dval_macro_f1"], 0.80)
        finally:
            shutil.rmtree(tmp)

    def test_preregistered_defaults_and_design_list(self):
        self.assertEqual((RULE["params_m_max"], RULE["cpu_latency_ms_max"], RULE["clean_margin"], RULE["tol_d"],
                          RULE["latency_threads"]), (25, 100, 0.005, 0.005, 1))
        self.assertEqual(RULE["sensitivity_tol_d"], [0, 0.0025, 0.005, 0.01])
        self.assertEqual(len(RULE["designs"]), len(set(RULE["designs"])))


if __name__ == "__main__":
    unittest.main()
