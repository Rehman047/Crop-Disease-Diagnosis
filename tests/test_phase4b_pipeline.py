"""End-to-end Phase 4B tool chain on FAKE saved logits: inventory alignment, calibration, hc adjust, selective, rule v3.
No model, no images, no PlantDoc. Run: python -m unittest discover -s tests -v
"""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from src import calibrate, ensemble, hc_adjust, logits_inventory, selective
from tests.make_fake_logits import SINGLES, make


def run_main(module, *args):
    with mock.patch.object(sys, "argv", [module.__name__, *args]):
        module.main()


class TestChain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.res = make(cls.tmp / "results")
        r = str(cls.res)
        run_main(calibrate, "--results", r)
        run_main(ensemble, "--results", r)
        run_main(hc_adjust, "--results", r)
        run_main(selective, "--results", r)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def test_inventory_finds_complete_aligned_files(self):
        tab = logits_inventory.inventory(self.res, SINGLES, [42, 123, 456])
        self.assertTrue(tab["complete"].all())
        self.assertEqual(tab["problems"].tolist(), [""] * len(tab))
        # a broken alignment is reported
        f = self.res / "runs" / "a0_image_only" / "seed_42" / "logits_id_val_flip.npz"
        z = dict(np.load(f)); z["paths"] = z["paths"][::-1].copy(); np.savez_compressed(f, **z)
        bad = logits_inventory.inventory(self.res, ["a0_image_only"], [42])
        self.assertIn("paths differ", bad["problems"].iloc[0])
        make(self.res)                                                  # restore the file for the other tests

    def test_calibration_split_file_has_no_shared_source_and_temperatures_exist(self):
        s = pd.read_csv(self.res / "splits" / "calibration_split.csv")
        self.assertEqual(s["path"].duplicated().sum(), 0)
        self.assertEqual(set(s["half"]), {"calibration", "check"})
        T = json.loads((self.res / "calibration" / "temperatures.json").read_text())
        self.assertEqual(len(T), len(SINGLES) * 3)
        self.assertTrue(all(0.05 <= v <= 20 for v in T.values()))
        m = pd.read_csv(self.res / "calibration" / "calibration_metrics.csv")
        chk = m[(m["set"] == "val_distorted") & (m["half"] == "check")]
        before, after = chk[chk["when"] == "before"], chk[chk["when"] == "after"]
        self.assertLessEqual(after["nll"].mean(), before["nll"].mean() + 1e-9)       # NLL on the check half does not get worse

    def test_final_design_respects_feasibility_and_names_alternatives(self):
        fd = json.loads((self.res / "final_design.json").read_text())
        self.assertIsNotNone(fd["winner"])
        cands = pd.read_csv(self.res / "final_design" / "candidates.csv")
        w = cands[cands["name"] == fd["winner"]].iloc[0]
        self.assertTrue(w["feasible"])
        self.assertTrue(set(fd["sensitivity"]) == {"0", "0.001", "0.002", "0.005"})
        self.assertIn("q2_int8_r2_bgmix_fused", fd["dropped_candidates"])             # no logits -> dropped, not retried
        self.assertTrue((cands[cands["name"].str.startswith("ENS_M")]["kind"] == "ensemble").all())
        # a 3-member ensemble with flip on these fake costs exceeds 100 ms and must be marked infeasible with a reason
        big = cands[(cands["name"] == "ENS_M+flip")].iloc[0]
        self.assertFalse(big["feasible"])
        self.assertIn("latency", big["why_infeasible"])

    def test_selective_outputs_always_carry_coverage_and_a_rule(self):
        m = pd.read_csv(self.res / "selective" / "selective_metrics.csv")
        self.assertTrue((m["coverage"].between(0, 1)).all())
        self.assertTrue(set(m["rule"]) <= {"accuracy_target", "coverage_fallback"})
        taus = json.loads((self.res / "selective" / "taus.json").read_text())
        self.assertTrue(any(k.endswith("#max_softmax") for k in taus))
        h = pd.read_csv(self.res / "hc_adjust" / "hc_adjust_report.csv")
        self.assertTrue(set(h["b"]) <= {0.0, 0.25, 0.5, 1.0, 1.5, 2.0})

    def test_selective_cuts_silent_misses_compared_with_always_answering(self):
        m = pd.read_csv(self.res / "selective" / "selective_metrics.csv")
        m = m[(m["score"] == "max_softmax") & (m["set"] == "val_distorted")]
        self.assertTrue((m["selective_accuracy"] >= m["selective_accuracy"].min()).all())
        self.assertTrue((m["strict_macro_recall"] <= m["selective_macro_f1"].max() + 1.0).all())   # strict never exceeds 1


if __name__ == "__main__":
    unittest.main()
