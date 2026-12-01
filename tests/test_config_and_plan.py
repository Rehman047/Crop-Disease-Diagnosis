"""Config inheritance, dotted overrides, the single-factor loss fix, the ablation plan, the once-guard, and that every
planned model builds, runs forward, and respects the parameter budget.

Run from the repo root:  python -m unittest discover -s tests -v
"""
import shutil
import tempfile
import unittest
from pathlib import Path

import torch

from src.model import build_model, count_parameters, forward_batch
from src.plan import BASE_PATH, PLAN_PATH, experiment_config, experiments_to_run, groups_to_run, load_plan
from src.train import FocalLoss, build_loss
from src.utils import load_config

ROOT = Path(__file__).resolve().parent.parent


class TestConfig(unittest.TestCase):
    def test_extends_inherits_baseline_and_overrides_win(self):
        cfg = load_config(ROOT / BASE_PATH)
        self.assertEqual(cfg["eval"]["targets"]["params_m"], 25)   # inherited from baseline.yaml
        self.assertEqual(cfg["data"]["image_size"], 160)           # overridden by ablation_base.yaml

    def test_dotted_override_sets_value_and_typo_fails(self):
        cfg = load_config(ROOT / BASE_PATH, {"model.fusion": "late"})
        self.assertEqual(cfg["model"]["fusion"], "late")
        with self.assertRaises(KeyError):
            load_config(ROOT / BASE_PATH, {"model.fusoin": "late"})   # typo must not create a silent new key

    def test_old_baseline_config_still_loads(self):
        cfg = load_config(ROOT / "configs" / "baseline.yaml")
        self.assertEqual(cfg["experiment_name"], "baseline_image_only")
        self.assertIn("previous_results", cfg["paths"])


class TestLossSingleFactor(unittest.TestCase):
    def test_all_three_losses_use_the_same_class_weights(self):
        counts = [100, 10, 1]
        cfg = load_config(ROOT / BASE_PATH)
        losses = {}
        for name in ("ce_weighted", "focal", "ce_label_smoothing"):
            cfg["loss"]["name"] = name
            losses[name] = build_loss(cfg, counts, torch.device("cpu"))
        w_ce = losses["ce_weighted"].weight
        self.assertTrue(torch.allclose(w_ce, losses["focal"].weight))
        self.assertTrue(torch.allclose(w_ce, losses["ce_label_smoothing"].weight))
        self.assertGreater(float(w_ce[2]), float(w_ce[0]))          # rare class weighs more

    def test_weighted_focal_with_gamma_zero_equals_weighted_cross_entropy(self):
        torch.manual_seed(0)
        logits = torch.randn(16, 3)
        y = torch.randint(0, 3, (16,))
        w = torch.tensor([0.5, 2.0, 1.0])
        focal = FocalLoss(gamma=0.0, weight=w)(logits, y)
        ce = torch.nn.functional.cross_entropy(logits, y, weight=w)
        self.assertTrue(torch.allclose(focal, ce, atol=1e-5))


class TestPlan(unittest.TestCase):
    def setUp(self):
        self.plan = load_plan(ROOT / PLAN_PATH)

    def test_every_group_experiment_is_defined_and_contains_its_control(self):
        for g, spec in self.plan["groups"].items():
            for exp in spec["experiments"]:
                self.assertIn(exp, self.plan["experiments"], f"{g} uses undefined experiment {exp}")
            self.assertIn(spec["control"], spec["experiments"], f"{g}: control missing from its own group")

    def test_shared_experiments_are_listed_once(self):
        exps = experiments_to_run(self.plan, groups_to_run(self.plan, "all"))
        self.assertEqual(len(exps), len(set(exps)))
        self.assertIn("a1_image_text_full", exps)
        self.assertEqual(len(exps), 10)          # 10 distinct trainings x 3 seeds = 30 runs

    def test_a2_to_a4_all_use_image_plus_full_text(self):
        # Regression: A3/A4 variants once silently trained on images only, so they were not comparable.
        for g in ("A2", "A3", "A4"):
            for exp in self.plan["groups"][g]["experiments"]:
                cfg = experiment_config(ROOT / BASE_PATH, self.plan, exp, pretrained=False)
                self.assertEqual(cfg["model"]["modality"], "both", f"{exp} in {g} must use image + text")
                self.assertEqual(cfg["text"]["mode"], "full", f"{exp} in {g} must use the full note")

    def test_every_experiment_config_builds_and_respects_budget(self):
        for exp in experiments_to_run(self.plan, groups_to_run(self.plan, "all")):
            cfg = experiment_config(ROOT / BASE_PATH, self.plan, exp, pretrained=False)
            self.assertEqual(cfg["experiment_name"], exp)
            model = build_model(cfg, num_classes=5)              # raises if over the 25M budget
            self.assertLessEqual(count_parameters(model)["total"], 25e6)

    def test_every_model_runs_forward_with_correct_shapes(self):
        for exp in experiments_to_run(self.plan, groups_to_run(self.plan, "all")):
            cfg = experiment_config(ROOT / BASE_PATH, self.plan, exp, pretrained=False)
            cfg["data"]["image_size"] = 64
            model = build_model(cfg, num_classes=5).eval()
            T, G = cfg["text"]["max_tokens"], cfg["text"]["max_ngrams"]
            batch = dict(image=torch.randn(2, 3, 64, 64), text_ids=torch.randint(1, 2048, (2, T, G)),
                         text_mask=torch.ones(2, T))
            with torch.no_grad():
                logits, feats = forward_batch(model, batch, "cpu")
            self.assertEqual(tuple(logits.shape), (2, 5), exp)
            self.assertEqual(feats.shape[0], 2, exp)


class TestOnceGuard(unittest.TestCase):
    def test_second_shifted_scoring_is_refused_without_reason(self):
        from src.shifted import _append_access_log, check_shifted_once
        tmp = Path(tempfile.mkdtemp())
        try:
            cfg = load_config(ROOT / BASE_PATH)
            cfg["paths"]["results_dir"] = str(tmp)
            cfg["paths"]["previous_results"] = None
            cfg["experiment_name"] = "exp_x"
            self.assertEqual(check_shifted_once(cfg, 42), 0)
            _append_access_log(cfg, dict(timestamp="t", checkpoint="c", seed=42, experiment="exp_x",
                                         config_hash="h", n_images=1, git_commit="g", reason=""))
            with self.assertRaises(RuntimeError):
                check_shifted_once(cfg, 42)
            self.assertEqual(check_shifted_once(cfg, 42, reason="crash during scoring"), 1)
            self.assertEqual(check_shifted_once(cfg, 123), 0)      # other seeds are not affected
        finally:
            shutil.rmtree(tmp)

    def test_phase1_log_in_previous_results_is_honoured(self):
        from src.shifted import check_shifted_once
        tmp = Path(tempfile.mkdtemp())
        prev = tmp / "phase1"
        prev.mkdir()
        try:
            (prev / "shifted_access_log.csv").write_text(
                "timestamp,checkpoint,seed,experiment,config_hash,n_images\n"
                "t,c,42,baseline_image_only,h,100\n")
            cfg = load_config(ROOT / "configs" / "baseline.yaml")
            cfg["paths"]["results_dir"] = str(tmp / "results")
            cfg["paths"]["previous_results"] = str(prev)
            with self.assertRaises(RuntimeError):
                check_shifted_once(cfg, 42)                         # the Phase 1 score counts as already reported
        finally:
            shutil.rmtree(tmp)


if __name__ == "__main__":
    unittest.main()
