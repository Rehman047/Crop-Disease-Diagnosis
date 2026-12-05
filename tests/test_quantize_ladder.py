"""INT8 repair ladder: stops at the first level that meets the criteria, never loosens them, and decisions read the
ID-VALIDATION split only (no ID-test, no PlantDoc). Uses fakes, so it runs in a second. Run: python -m unittest discover -s tests
"""
import inspect
import unittest
from unittest import mock

from src import quantize_diagnose as qd

FIX = qd.load_fix_config()
CRIT = FIX["choose_on_seed_42"]


def res(gap, size_ok=True, fast=True):
    return dict(val_f1=0.9 - gap, fp32_val_f1=0.9, val_gap=gap, size_int8=1 if size_ok else 3, size_fp32=2,
                lat_int8=1.0 if fast else 3.0, lat_fp32=2.0, float_islands=0)


class TestCriteria(unittest.TestCase):
    def test_meets_requires_all_three_conditions(self):
        self.assertTrue(qd.meets(res(0.004), CRIT))
        self.assertFalse(qd.meets(res(0.006), CRIT))                      # criteria are not loosened
        self.assertFalse(qd.meets(res(0.0, size_ok=False), CRIT))
        self.assertFalse(qd.meets(res(0.0, fast=False), CRIT))


class TestLadder(unittest.TestCase):
    def run_ladder(self, gaps, source="a4_mobilenet_v3_small"):
        """gaps: gap returned by each successive candidate (L1, L2 K=1, ...). Returns (decision, n_candidates, qat_called)."""
        it = iter(gaps)
        eff = dict(benchmark=dict(repeats=1, warmup=1, runs=1))
        fake_fp32 = mock.Mock()
        with mock.patch.object(qd, "load_checkpoint", return_value=(fake_fp32, {})), \
             mock.patch.object(qd, "predict", return_value=dict(labels=[0, 1], preds=[0, 1])), \
             mock.patch.object(qd, "macro_f1", return_value=0.9), \
             mock.patch.object(qd, "cpu_latency", return_value=dict(mean=2.0)), \
             mock.patch.object(qd, "val_loader", return_value=None), \
             mock.patch.object(qd, "calibration_batches", return_value=([mock.MagicMock()], "h")), \
             mock.patch.object(qd, "quantize_model", return_value=(mock.Mock(), dict(trunk={}))) as qm, \
             mock.patch.object(qd, "evaluate_candidate", side_effect=lambda *a, **k: res(next(it))), \
             mock.patch.object(qd, "qat_int8", return_value=(mock.Mock(), dict(trunk={}))) as qat, \
             mock.patch.object(qd, "runs_root", return_value=__import__("pathlib").Path("/nonexistent")), \
             mock.patch.object(qd, "set_seed"):
            out = qd.run_ladder(source, dict(data=dict(image_size=64), text={}), mock.Mock(), FIX, eff, list(range(13)))
            return out, qm.call_count, qat.call_count

    def test_stops_at_the_first_success(self):
        out, n, qat = self.run_ladder([0.02, 0.02, 0.003])               # L1 fails, K=1 fails, K=2 works
        self.assertEqual(out["chosen"]["name"], "L2(K=2)")
        self.assertEqual(n, 3)
        self.assertEqual(qat, 0)                                          # L3 skipped when L1/L2 succeeded

    def test_l1_success_skips_everything_else(self):
        out, n, qat = self.run_ladder([0.001])
        self.assertEqual(out["chosen"]["level"], "L1")
        self.assertEqual((n, qat), (1, 0))

    def test_qat_only_for_the_allowed_source_and_only_after_l1_l2_fail(self):
        k = len(FIX["ladder"]["L2"]["k_candidates"])
        out, n, qat = self.run_ladder([0.05] * (1 + k) + [0.001])
        self.assertEqual(out["chosen"]["level"], "L3")
        self.assertEqual(qat, 1)
        out, n, qat = self.run_ladder([0.05] * (1 + k), source="a1_image_text_full")
        self.assertIsNone(out["chosen"])                                  # nothing met the criteria: reported as FAILED
        self.assertEqual(qat, 0)


class TestNoForbiddenData(unittest.TestCase):
    def test_decision_code_never_builds_test_or_plantdoc_loaders(self):
        for fn in (qd.val_loader, qd.diagnose, qd.run_ladder, qd.evaluate_candidate, qd.qat_int8):
            src = inspect.getsource(fn)
            for bad in ('splits["test"]', "splits['test']", "plantdoc", "shifted"):
                self.assertNotIn(bad, src.lower() if bad.islower() else src, f"{fn.__name__} touches {bad}")


if __name__ == "__main__":
    unittest.main()
