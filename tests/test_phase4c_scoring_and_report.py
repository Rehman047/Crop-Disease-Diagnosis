"""Phase 4C end to end on fake data: final design -> freeze + guard -> scoring plan (dry run) -> once-only scoring of the field-adapted
members on the TEST slice only -> field report extension from saved logits. Ordered tests share one fixture (numbers are meaningless)."""
import contextlib
import io
import json
import unittest

import numpy as np
import pandas as pd
import yaml

import src.field_report as FR
import src.field_select as SEL
import src.field_train as FT
import src.freeze_field as FF
import src.shifted as SH
from tests.phase4c_fixture import Env
from tests.test_phase4c_training import tiny_fa

ENV = None
STATE = {}


def setUpModule():
    global ENV
    ENV = Env()


def tearDownModule():
    ENV.close()


class TestEndToEnd(unittest.TestCase):
    def test_1_final_design_freeze_and_guard(self):
        fa = tiny_fa()
        for s in (42, 123, 456):
            FT.train_run(ENV.base, ENV.plan, "FA_img", "R1", s, fa, True, None, ENV.bundle, epochs=1)
        out = ENV.res / "field"
        out.mkdir(exist_ok=True)
        pd.DataFrame([dict(init="FA_img", recipe="R1", val_f1=0.1, params_m=4.0, latency_ms=10.0)]).to_csv(out / "grid_table.csv", index=False)
        (out / "grid_winner.json").write_text(json.dumps(dict(winner=dict(init="FA_img", recipe="R1"))))
        bench = {n: dict(params_m=4.0 * (1 if n.startswith("single") else 3), latency_ms=10.0 * (1 if n.startswith("single") else 3) * (2 if n.endswith("flip") else 1))
                 for n in SEL.design_names()}
        sel = SEL.select_final(ENV.res, dict(init="FA_img", recipe="R1"), (42, 123, 456), bench)
        (out / "final_field_design.json").write_text(json.dumps(sel))
        self.assertIn(sel["final_design"], SEL.design_names())
        self.assertEqual(len(sel["temperatures"]), 3)
        self.assertTrue(all(0.05 <= t <= 20 for t in sel["temperatures"].values()))
        self.assertEqual(set(sel["crossfit_ece"]), {"42", "123", "456"})
        op = sel["operating_point"]
        self.assertTrue(op and all(o["b"] in (0, 0.25, 0.5, 1.0, 1.5, 2.0) for o in op))
        self.assertTrue(all(o["taus"]["max_softmax"]["rule"] in ("accuracy_target", "coverage_fallback") for o in op))
        plan = FF.build_plan(ENV.res)
        text = yaml.safe_dump(plan, sort_keys=True, default_flow_style=False)
        f, h = ENV.res / "frozen_field.yaml", ENV.res / "frozen_field.sha1"
        f.write_text(text)
        h.write_text(FF.hash_text(text) + "\n")
        fz = FF.require_frozen_field(str(f), str(h))
        self.assertEqual(fz["frozen_field_plan"]["final_design"]["name"], sel["final_design"])
        self.assertIn("field_split_csv", fz["frozen_field_plan"]["hashes"])
        STATE.update(fz=fz, f=f, h=h)
        f.write_text(text + "# edited\n")                                         # guard: edit after freezing is refused
        with self.assertRaises(SystemExit):
            FF.require_frozen_field(str(f), str(h))
        f.write_text(text)
        with self.assertRaises(SystemExit):
            FF.require_frozen_field(str(ENV.res / "missing.yaml"), str(h))

    def test_2_dry_run_prints_the_plan_and_changes_nothing(self):
        log = ENV.res / "shifted_access_log.csv"
        self.assertFalse(log.exists())
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            todo = SH.score_field_adapted(ENV.base, __import__("src.plan", fromlist=["x"]).PLAN_PATH, None, True, None, False, frozen_field=STATE["fz"], require_frozen_lab=False)
        out = buf.getvalue()
        self.assertEqual(len(todo), 3)
        self.assertIn("held-out TEST slice", out)
        self.assertIn("full field set", out)
        self.assertIn("Expected log lines after", out)
        self.assertIn("DRY RUN", out)
        self.assertFalse(log.exists(), "the dry run must not write the access log")

    def test_3_scoring_uses_only_the_test_slice_and_only_once(self):
        todo = SH.score_field_adapted(ENV.base, __import__("src.plan", fromlist=["x"]).PLAN_PATH, None, True, None, True,
                                      frozen_field=STATE["fz"], require_frozen_lab=False)
        self.assertEqual(len(todo), 3)
        log = pd.read_csv(ENV.res / "shifted_access_log.csv", dtype=str)
        split = pd.read_csv(ENV.res / "field_split.csv")
        n_test = int((split["slice"] == "test").sum())
        self.assertEqual(len(log), 3)
        self.assertTrue((log["n_images"].astype(int) == n_test).all())
        z = np.load(ENV.res / "runs" / "fa_img_R1" / "seed_42" / "logits_shifted.npz", allow_pickle=True)
        self.assertEqual(set(z["paths"].astype(str)), set(split.loc[split["slice"] == "test", "image_id"]))
        self.assertTrue((ENV.res / "runs" / "fa_img_R1" / "seed_42" / "logits_shifted_flip.npz").exists())
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):                                        # the once-only guard blocks a repeat
            again = SH.score_field_adapted(ENV.base, __import__("src.plan", fromlist=["x"]).PLAN_PATH, None, True, None, True,
                                           frozen_field=STATE["fz"], require_frozen_lab=False)
        self.assertEqual(again, [])
        self.assertIn("REFUSED: already in the log", buf.getvalue())
        self.assertEqual(len(pd.read_csv(ENV.res / "shifted_access_log.csv")), 3)

    def test_4_extension_report_from_saved_logits_only(self):
        split = pd.read_csv(ENV.res / "field_split.csv")
        names = list(pd.read_csv(ENV.res / "class_mapping.csv")["class_name"])
        label = {c: i for i, c in enumerate(names)}
        y = split["class"].map(label).to_numpy()
        rng = np.random.RandomState(0)
        temps = {}
        for d in ("a0_image_only", "a1_image_text_full", "r2_bgmix_fused"):                   # fake lab-only logits on the FULL field set
            for s in (42, 123, 456):
                z = rng.randn(len(y), len(names)) * 2
                z[np.arange(len(y)), y] += 3.0
                run = ENV.res / "runs" / d / f"seed_{s}"
                run.mkdir(parents=True, exist_ok=True)
                for tag, arr in (("", z), ("_flip", z + rng.randn(*z.shape) * 0.1)):
                    np.savez_compressed(run / f"logits_shifted{tag}.npz", logits=arr, labels=y, paths=split["image_id"].to_numpy())
                temps[f"{d}@{s}"] = 1.0
        lab = dict(final=dict(name="r2_bgmix_fused"), alternatives={}, temperatures=temps, high_cost_bias_b={}, thresholds_tau={})
        from src.logits_inventory import hc_indices
        res = FR.extension_report(ENV.res, lab, STATE["fz"]["frozen_field_plan"], names, hc_indices(ENV.res), draws=60)
        hdr = "\n".join(res["header"])
        self.assertIn("beyond the brief's rule", hdr)
        self.assertRegex(hdr, r"Designs and seeds scored: \d+; each scored once\.")
        n_scored = len(FR.scored_pairs(ENV.res))
        self.assertIn(f"scored: {n_scored};", hdr)
        t = res["table"]
        self.assertEqual(set(t["group"]), {"field-adapted", "lab-only"})
        after = t[(t["when"] == "after_frozen_T") & (t["group"] == "field-adapted")]
        self.assertTrue((after["macro_f1_ci_hi"] >= after["macro_f1_ci_lo"]).all())
        self.assertTrue((after["n"] == int((split["slice"] == "test").sum())).all())                # the SAME test images for every row
        self.assertEqual(set(t["n"]), {int((split["slice"] == "test").sum())})
        self.assertGreater(len(res["paired"]), 0)
        self.assertTrue({"lo", "hi", "mean"} <= set(res["paired"].columns))
        self.assertTrue(res["targets"]["macro_f1_status"].str.contains("MET").all())
        self.assertTrue((ENV.res / "field_report" / "per_class_field_adapted.csv").exists())
        self.assertTrue({"high_cost_recall_status", "ece_status"} <= set(res["targets"].columns))


if __name__ == "__main__":
    unittest.main()
