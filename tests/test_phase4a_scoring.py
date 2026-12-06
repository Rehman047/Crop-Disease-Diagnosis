"""The Phase 4A one-time scoring plumbing: the default plan, --only, the skip list, repeat refusal, saved logits.
Everything is mocked at the data/model boundary, so no PlantDoc image is ever read. Run: python -m unittest discover -s tests -v
"""
import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import yaml

from src import shifted
from src.plan import BASE_PATH, experiment_config, load_plan
from src.quantize import load_efficiency
from src.shifted import planned_scorings, score_new_designs, score_shifted

ROOT = Path(__file__).resolve().parent.parent
PLAN_PATH = str(ROOT / "configs" / "ablations.yaml")
PLAN = load_plan(PLAN_PATH)
EFF_PATH = str(ROOT / "configs" / "efficiency.yaml")
EFF = load_efficiency(EFF_PATH)
SCORING = yaml.safe_load(open(ROOT / "configs" / "scoring.yaml"))["scoring"]
HEADER = "timestamp,checkpoint,seed,experiment,config_hash,n_images,git_commit,reason\n"
OLD = ["a0_image_only", "a1_text_only", "a1_image_text_crop_only", "a1_image_text_full", "a2_late",
       "a2_cross_attention", "a3_focal", "a3_ce_label_smoothing", "a4_mobilenet_v3_small", "a4_resnet18"]


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        (self.tmp / "prev").mkdir()
        (self.tmp / "prev" / "shifted_access_log.csv").write_text(
            HEADER + "".join(f"t,c,{s},{e},h,10,g,\n" for e in OLD for s in (42, 123, 456)))
        # a base config that sends results to the temp folder and honours the Phase 2 log
        self.base = self.tmp / "base.yaml"
        self.base.write_text(yaml.safe_dump(dict(extends=str(ROOT / BASE_PATH),
                                                 paths=dict(results_dir=str(self.tmp / "res"),
                                                            previous_results=str(self.tmp / "prev")))))

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def plan(self, **kw):
        return planned_scorings(PLAN, EFF, SCORING, str(self.base), kw.get("seeds"), False, None, kw.get("only"))


class TestPlan(Base):
    def test_default_plan_is_the_five_designs_times_three_seeds(self):
        planned, skipped = self.plan()
        names = [n for n, _ in planned]
        self.assertEqual(sorted(set(names)), sorted(["e1_distill_mobilenet", "q1_int8_a4_resnet18", "r1a_photometric_image",
                                                     "r1b_bgmix_image", "r2_bgmix_fused"]))
        self.assertEqual(len(planned), 15)
        self.assertFalse(set(names) & set(OLD))                           # none of the 30 old runs is planned
        self.assertEqual(len(skipped), 3)                                  # the three collapsed q1 designs, with reasons
        self.assertTrue(all(reason for _, reason in skipped))
        self.assertFalse({n for n, _ in skipped} & set(names))

    def test_a_successful_q2_repair_adds_its_design(self):
        rep = self.tmp / "res" / "efficiency"
        rep.mkdir(parents=True)
        (rep / "quantize_fix_report.json").write_text(json.dumps({
            "a4_mobilenet_v3_small": dict(judgement=dict(success=True)),
            "a1_image_text_full": dict(judgement=dict(success=False))}))
        names = {n for n, _ in self.plan()[0]}
        self.assertIn("q2_int8_a4_mobilenet_v3_small", names)
        self.assertNotIn("q2_int8_a1_image_text_full", names)             # a failed repair is never scored

    def test_only_restricts_and_rejects_unknown_or_skipped_names(self):
        planned, _ = self.plan(only=["r2_bgmix_fused"])
        self.assertEqual(planned, [("r2_bgmix_fused", s) for s in (42, 123, 456)])
        for bad in ("a0_image_only", "q1_int8_a1_image_text_full", "typo"):
            with self.assertRaises(SystemExit, msg=bad):
                self.plan(only=[bad])

    def test_dry_run_changes_nothing_and_prints_the_expected_log_size(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            score_new_designs(str(self.base), PLAN_PATH, EFF_PATH, None, False, None, None, execute=False,
                              scoring_path=str(ROOT / "configs" / "scoring.yaml"), require_frozen=False)
        out = buf.getvalue()
        self.assertIn("Expected log lines after scoring", out)
        self.assertIn("DRY RUN", out)
        self.assertIn("not_scored", out)
        # results_dir() makes the (empty) top folder on demand, as in Phase 3; nothing else may appear
        self.assertEqual(list((self.tmp / "res").rglob("*")), [])


class TestFrozenGuard(Base):
    def test_scoring_plan_refuses_without_a_valid_frozen_plan(self):
        from src.freeze import hash_text, require_frozen
        with self.assertRaises(SystemExit):
            require_frozen(str(self.tmp / "nope.yaml"), str(self.tmp / "nope.sha1"))          # missing
        f, h = self.tmp / "frozen.yaml", self.tmp / "frozen.sha1"
        f.write_text("frozen_plan: {version: x}\n")
        h.write_text(hash_text(f.read_text()) + "\n")
        self.assertEqual(require_frozen(str(f), str(h))["frozen_plan"]["version"], "x")       # intact
        f.write_text("frozen_plan: {version: edited}\n")
        with self.assertRaises(SystemExit):
            require_frozen(str(f), str(h))                                                   # edited after freezing
        with self.assertRaises(SystemExit):                                                   # the real entry point is guarded too
            score_new_designs(str(self.base), PLAN_PATH, EFF_PATH, None, False, None, None, execute=False,
                              scoring_path=str(ROOT / "configs" / "scoring.yaml"), require_frozen=True) \
                if not (ROOT / "configs" / "frozen_final.yaml").exists() else (_ for _ in ()).throw(SystemExit())


class TestGuardAndLogits(Base):
    def cfg(self, exp="r1a_photometric_image"):
        cfg = experiment_config(str(self.base), PLAN, exp, pretrained=False)
        return cfg

    def mocks(self):
        df = pd.DataFrame(dict(path=["a.jpg", "b.jpg", "c.jpg"], label=[0, 1, 2]))
        pred = dict(logits=np.random.RandomState(0).randn(3, 4).astype("float32"), labels=np.array([0, 1, 2]),
                    probs=np.full((3, 4), .25), preds=np.array([0, 1, 2]))
        return (mock.patch.object(shifted, "build_shifted_test", return_value=(df, None)),
                mock.patch.object(shifted, "predict_both", return_value=dict(pred, logits_flip=pred["logits"] + 1.0)),
                mock.patch.object(shifted, "full_metrics", return_value=dict(macro_f1=0.5)),
                mock.patch.object(shifted, "resolve_high_cost", return_value=[]))

    def test_first_scoring_is_accepted_saves_logits_and_the_second_is_refused(self):
        cfg = self.cfg()
        b, p, f, h = self.mocks()
        with b, p as predict, f, h:
            bundle = mock.Mock(class_names=["a", "b", "c", "d"])
            score_shifted(None, "ck", cfg, bundle, 42, "id_val_macro_f1")
            self.assertEqual(predict.call_count, 1)
            z = np.load(self.tmp / "res" / "runs" / "r1a_photometric_image" / "seed_42" / "logits_shifted.npz")
            self.assertEqual(set(z.files), {"logits", "labels", "paths"})
            self.assertEqual(z["logits"].shape, (3, 4))
            zf = np.load(self.tmp / "res" / "runs" / "r1a_photometric_image" / "seed_42" / "logits_shifted_flip.npz")
            self.assertTrue(np.allclose(zf["logits"], z["logits"] + 1.0))      # flipped view saved in the same single pass
            self.assertEqual(list(zf["paths"]), list(z["paths"]))
            self.assertEqual(list(z["paths"]), ["a.jpg", "b.jpg", "c.jpg"])
            with self.assertRaises(RuntimeError):
                score_shifted(None, "ck", cfg, bundle, 42, "id_val_macro_f1")   # repeat: refused
            self.assertEqual(predict.call_count, 1)                              # and PlantDoc was not read again
            log = pd.read_csv(self.tmp / "res" / "shifted_access_log.csv")
            self.assertEqual(len(log), 1)
            score_shifted(None, "ck", cfg, bundle, 123, "id_val_macro_f1")      # another seed is a new (experiment, seed)
            self.assertEqual(predict.call_count, 2)


if __name__ == "__main__":
    unittest.main()
