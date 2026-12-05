"""The once-only PlantDoc guard for the Phase 3 experiment names, and the explicit-scoring plan.
Run: python -m unittest discover -s tests -v
"""
import shutil
import tempfile
import unittest
from pathlib import Path

from src.plan import BASE_PATH, experiment_config, load_plan
from src.quantize import load_efficiency, q_name, quantized_config
from src.shifted import _append_access_log, check_shifted_once, planned_new_scorings, score_shifted

ROOT = Path(__file__).resolve().parent.parent
PLAN = load_plan(str(ROOT / "configs" / "ablations.yaml"))
EFF = load_efficiency(str(ROOT / "configs" / "efficiency.yaml"))
BASE = str(ROOT / BASE_PATH)
HEADER = "timestamp,checkpoint,seed,experiment,config_hash,n_images,git_commit,reason\n"
OLD = ["a0_image_only", "a1_text_only", "a1_image_text_crop_only", "a1_image_text_full", "a2_late",
       "a2_cross_attention", "a3_focal", "a3_ce_label_smoothing", "a4_mobilenet_v3_small", "a4_resnet18"]


class TestPhase3Guard(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        prev = self.tmp / "prev"
        prev.mkdir()
        # the real Phase 2 log: 10 experiments x 3 seeds = 30 data lines
        (prev / "shifted_access_log.csv").write_text(
            HEADER + "".join(f"t,c,{s},{e},h,10,g,\n" for e in OLD for s in (42, 123, 456)))
        self.prev = prev

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def cfg(self, exp):
        if exp.startswith("q1_int8_"):                         # INT8 configs derive from their source, as in quantize.py
            cfg = quantized_config(experiment_config(BASE, PLAN, exp[len("q1_int8_"):], pretrained=False),
                                   exp[len("q1_int8_"):], EFF)
        else:
            cfg = experiment_config(BASE, PLAN, exp, pretrained=False)
        cfg["paths"]["results_dir"], cfg["paths"]["previous_results"] = str(self.tmp / "res"), str(self.prev)
        return cfg

    def test_new_names_are_accepted_once_then_refused(self):
        for exp in ("e1_distill_mobilenet", q_name("a4_resnet18")):
            cfg = self.cfg(exp)
            self.assertEqual(check_shifted_once(cfg, 42), 0)   # first scoring: accepted
            _append_access_log(cfg, dict(timestamp="t", checkpoint="c", seed=42, experiment=exp, config_hash="h",
                                         n_images=1, git_commit="g", reason=""))
            with self.assertRaises(RuntimeError):
                check_shifted_once(cfg, 42)                    # repeat: refused
            self.assertEqual(check_shifted_once(cfg, 123), 0)  # other seeds unaffected

    def test_old_runs_in_the_phase2_log_stay_protected(self):
        for exp in OLD:
            with self.assertRaises(RuntimeError, msg=exp):
                check_shifted_once(self.cfg(exp), 42)

    def test_plan_is_exactly_e1_plus_12_int8_runs_and_never_an_old_run(self):
        planned = planned_new_scorings(PLAN, EFF, BASE, None, False, None)
        self.assertEqual(len(planned), 3 + 12)
        names = {p[0] for p in planned}
        self.assertEqual(len(names), 5)
        self.assertFalse(names & set(OLD))                     # none of the 30 existing runs is rescored
        self.assertEqual(30 + len(planned), 45)                # the expected final log size

    def test_a_checkpoint_not_selected_on_id_validation_is_refused_before_anything_happens(self):
        with self.assertRaises(RuntimeError):
            score_shifted(None, "x", self.cfg("e1_distill_mobilenet"), None, 42, selected_on="test_macro_f1")
        self.assertFalse((self.tmp / "res" / "shifted_access_log.csv").exists())


if __name__ == "__main__":
    unittest.main()
