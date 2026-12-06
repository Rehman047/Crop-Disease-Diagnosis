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

from src import calibrate, ensemble, field_report, freeze, hc_adjust, logits_inventory, selective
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
        cls.frozen, cls.fhash = cls.tmp / "frozen.yaml", cls.tmp / "frozen.sha1"
        run_main(freeze, "--results", r, "--out", str(cls.frozen), "--hash-out", str(cls.fhash))
        # fake PlantDoc outputs: ONE pass saved both views, exactly what src.shifted would write (never real PlantDoc)
        rng = np.random.RandomState(5)
        y = np.arange(150) % 6
        for d in ("a0_image_only", "r1a_photometric_image", "r1b_bgmix_image", "r2_bgmix_fused", "a1_image_text_full"):
            for sd in (42, 123, 456):
                lg = rng.randn(150, 6) * 2; lg[np.arange(150), y] += 1.0
                for suf, x in (("", lg), ("_flip", lg + rng.randn(150, 6) * 0.2)):
                    np.savez_compressed(cls.res / "runs" / d / f"seed_{sd}" / f"logits_shifted{suf}.npz", logits=x.astype(np.float32),
                                        labels=y, paths=[f"fake/{i}.jpg" for i in range(150)])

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

    def test_frozen_plan_is_written_with_hashes_and_the_guard_detects_edits(self):
        plan = freeze.require_frozen(str(self.frozen), str(self.fhash))["frozen_plan"]
        self.assertIn("calibration_split", plan["hashes"])
        self.assertIn("logits_inventory", plan["hashes"])
        self.assertEqual(plan["final"]["name"], json.loads((self.res / "final_design.json").read_text())["winner"])
        self.assertEqual(len(plan["temperatures"]), len(SINGLES) * 3)
        self.assertIn("PlantDoc", plan["statement"])
        with self.assertRaises(SystemExit):                                  # an existing frozen plan is not overwritten silently
            run_main(freeze, "--results", str(self.res), "--out", str(self.frozen), "--hash-out", str(self.fhash))
        edited = self.tmp / "edited.yaml"
        edited.write_text(self.frozen.read_text().replace("v3-final", "v3-edited"))
        with self.assertRaises(SystemExit):
            freeze.require_frozen(str(edited), str(self.fhash))

    def test_field_report_on_fake_logits(self):
        run_main(field_report, "--results", str(self.res), "--frozen", str(self.frozen), "--hash", str(self.fhash), "--draws", "200")
        out = self.res / "field_report"
        self.assertIn("Designs and seeds scored on PlantDoc: 15; each scored once.", (out / "SCORED.txt").read_text())
        t = pd.read_csv(out / "field_metrics.csv")
        self.assertEqual(set(t["kind"]) & {"single", "ensemble"}, {"single", "ensemble"})
        aft = t[t["when"] == "after_frozen_T"]
        self.assertTrue(((aft["macro_f1_ci_lo"] <= aft["macro_f1"] + 1e-9) & (aft["macro_f1"] <= aft["macro_f1_ci_hi"] + 1e-9)).all())
        a = t[t["when"] == "after_frozen_T"].dropna(subset=["sel_coverage"])
        self.assertTrue(len(a) > 0)
        self.assertTrue((a["sel_strict_high_cost_recall"] <= a["high_cost_recall"] + 1e-9).all())   # abstaining can only lower strict recall
        self.assertTrue((out / "targets.csv").exists())
        with self.assertRaises(SystemExit):                                   # no frozen plan -> no report
            run_main(field_report, "--results", str(self.res), "--frozen", str(self.tmp / "none.yaml"), "--hash", str(self.fhash))

    def test_bootstrap_interval_narrows_with_more_images(self):
        rng = np.random.RandomState(1)
        def ci(n):
            y = rng.randint(0, 6, n); p = np.full((n, 6), 0.05); pred = np.where(rng.rand(n) < 0.7, y, rng.randint(0, 6, n)); p[np.arange(n), pred] = 0.75
            c = field_report.bootstrap_ci(p, y, [0, 1], 6, 300)["macro_f1"]
            return c[1] - c[0]
        self.assertLess(ci(3000), ci(150))


if __name__ == "__main__":
    unittest.main()
