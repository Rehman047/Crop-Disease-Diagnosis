"""Distillation loss, the E1 plan entry (single-factor), the teacher rule, and the verdict_practical column.

Fake metrics.json files only; no data, no GPU. Run: python -m unittest discover -s tests -v
"""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.distill import choose_teacher, distillation_loss
from src.evaluate import group_table
from src.plan import BASE_PATH, experiment_config, experiments_to_run, groups_to_run, load_plan
from src.utils import config_hash

ROOT = Path(__file__).resolve().parent.parent
BASE, PLAN = str(ROOT / BASE_PATH), str(ROOT / "configs" / "ablations.yaml")


class TestDistillationLoss(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.s = torch.randn(8, 5, requires_grad=True)
        self.t = torch.randn(8, 5)
        self.y = torch.randint(0, 5, (8,))
        self.ce = nn.CrossEntropyLoss(weight=torch.tensor([0.5, 2.0, 1.0, 1.0, 3.0]))

    def test_alpha_one_equals_plain_weighted_cross_entropy(self):
        got = distillation_loss(self.s, self.t, self.y, self.ce, temperature=4.0, alpha=1.0)
        self.assertTrue(torch.allclose(got, self.ce(self.s, self.y)))

    def test_student_equal_to_teacher_gives_zero_soft_term(self):
        got = distillation_loss(self.s, self.s.detach().clone(), self.y, self.ce, temperature=4.0, alpha=0.0)
        self.assertAlmostEqual(float(got.detach()), 0.0, places=6)

    def test_soft_term_matches_the_formula(self):
        T = 4.0
        p, q = F.softmax(self.t / T, 1), F.softmax(self.s / T, 1)
        kl = (p * (p.log() - q.log())).sum(1).mean()                 # KL(teacher || student), averaged over the batch
        got = distillation_loss(self.s, self.t, self.y, self.ce, temperature=T, alpha=0.0)
        self.assertTrue(torch.allclose(got, kl * T * T, atol=1e-5))

    def test_gradients_reach_only_the_student(self):
        student, teacher = nn.Linear(3, 5), nn.Linear(3, 5)
        for p in teacher.parameters():
            p.requires_grad_(False)
        x = torch.randn(8, 3)
        with torch.no_grad():
            t_logits = teacher(x)
        loss = distillation_loss(student(x), t_logits, self.y, self.ce, 4.0, 0.5)
        loss.backward()
        self.assertTrue(all(p.grad is not None and p.grad.abs().sum() > 0 for p in student.parameters()))
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        # even if teacher logits DO carry a graph, the loss detaches them
        t2 = torch.randn(8, 5, requires_grad=True)
        distillation_loss(self.s, t2, self.y, self.ce, 4.0, 0.5).backward()
        self.assertIsNone(t2.grad)


class TestE1Plan(unittest.TestCase):
    def setUp(self):
        self.plan = load_plan(PLAN)

    def test_e1_differs_from_its_control_only_by_the_distill_block(self):
        ctrl = experiment_config(BASE, self.plan, "a4_mobilenet_v3_small", pretrained=False)
        e1 = experiment_config(BASE, self.plan, "e1_distill_mobilenet", pretrained=False)
        self.assertEqual(e1["distill"], dict(temperature=4.0, alpha=0.5, teacher_experiment=None))
        a, b = dict(ctrl), dict(e1)
        for d in (a, b):
            d.pop("experiment_name")
        b.pop("distill")
        self.assertEqual(a, b)

    def test_all_means_a1_to_a4_only_and_hashes_of_old_experiments_have_no_distill_block(self):
        exps = experiments_to_run(self.plan, groups_to_run(self.plan, "all"))
        self.assertEqual(len(exps), 10)
        self.assertNotIn("e1_distill_mobilenet", exps)
        for e in exps:
            self.assertNotIn("distill", experiment_config(BASE, self.plan, e, pretrained=False))
        self.assertEqual(groups_to_run(self.plan, "E1"), ["E1"])

    def test_min_effect_does_not_change_the_config_hash(self):
        cfg = experiment_config(BASE, self.plan, "a1_image_text_full", pretrained=False)
        h = config_hash(cfg)
        cfg["eval"]["min_effect"] = 0.5
        self.assertEqual(config_hash(cfg), h)


def write_run(root: Path, exp: str, seed: int, val: float, test_f1: float, params=1e6, lat=10.0, shifted=None):
    d = root / "runs" / exp / f"seed_{seed}"
    d.mkdir(parents=True)
    m = dict(experiment=exp, seed=seed, config_hash=f"h_{exp}", val_macro_f1=val, params=dict(total=params),
             latency_ms=dict(cpu=dict(mean_ms=lat)), modality="both", fusion="concat", backbone="x", text_mode="full",
             id_test=dict(macro_f1=test_f1, high_cost_macro_recall=0.99, ece=0.01))
    if shifted is not None:
        m["shifted_test"] = dict(macro_f1=shifted, high_cost_macro_recall=0.5, ece=0.3)
    (d / "metrics.json").write_text(json.dumps(m))


class TestTeacherRuleAndVerdict(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.plan = load_plan(PLAN)
        self.cfg = experiment_config(BASE, self.plan, "e1_distill_mobilenet", pretrained=False)
        self.cfg["paths"]["results_dir"] = str(self.tmp)
        self.cfg["paths"]["previous_results"] = None

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _fill(self, best="a2_late", shifted_best="a4_resnet18"):
        for exp in self.plan["teacher_candidates"]:
            for s in (1, 2, 3):
                # val F1 is highest for `best`; the SHIFTED score is highest for another model on purpose
                write_run(self.tmp, exp, s, val=0.99 + (0.005 if exp == best else 0.0), test_f1=0.9,
                          shifted=0.9 if exp == shifted_best else 0.1)

    def test_teacher_is_chosen_by_id_validation_and_never_by_shifted(self):
        self._fill()
        d = choose_teacher(self.cfg, self.plan, BASE)
        self.assertEqual(d["experiment"], "a2_late")
        self.assertNotEqual(d["experiment"], self.cfg["experiment_name"])

    def test_student_experiment_is_not_in_the_pool_and_missing_candidates_fail_loudly(self):
        self.assertNotIn("a4_mobilenet_v3_small", self.plan["teacher_candidates"])
        with self.assertRaises(FileNotFoundError):
            choose_teacher(self.cfg, self.plan, BASE)               # nothing trained yet

    def test_verdict_practical_needs_noise_and_practical_size(self):
        ctrl = "a4_mobilenet_v3_small"
        for s, v in zip((1, 2, 3), (0.9900, 0.9910, 0.9890)):       # control std = 0.001
            write_run(self.tmp, ctrl, s, 0.99, v)
        for exp, base in (("tiny", 0.9915), ("big", 0.9990), ("noise", 0.9906)):
            for s, jitter in zip((1, 2, 3), (-0.0001, 0.0, 0.0001)):
                write_run(self.tmp, exp, s, 0.99, base + jitter)
        tbl = group_table(self.cfg, [ctrl, "tiny", "big", "noise"], ctrl).set_index("variant")
        self.assertEqual(tbl.loc[ctrl, "verdict_practical"], "control")
        # tiny: delta 0.0015 > std 0.001 (so verdict_id calls it better) but < min_effect 0.002 -> not practical
        self.assertIn("better", tbl.loc["tiny", "verdict_id"])
        self.assertEqual(tbl.loc["tiny", "verdict_practical"], "within noise / below practical size")
        self.assertIn("better", tbl.loc["big", "verdict_practical"])
        self.assertEqual(tbl.loc["noise", "verdict_practical"], "within noise / below practical size")


if __name__ == "__main__":
    unittest.main()
