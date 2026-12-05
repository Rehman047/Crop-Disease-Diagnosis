"""Phase 4A config: A5 experiments are single-factor against their controls, and EVERY pre-existing experiment keeps the
exact config hash it had (so restored checkpoints and logs still match). Run: python -m unittest discover -s tests -v
"""
import unittest
from pathlib import Path

from src.plan import BASE_PATH, experiment_config, experiments_to_run, groups_to_run, load_plan
from src.utils import config_hash

ROOT = Path(__file__).resolve().parent.parent
PLAN = load_plan(str(ROOT / "configs" / "ablations.yaml"))
BASE = str(ROOT / BASE_PATH)

# Config hashes of the Phase 1-3 experiments, computed from the Phase 2 / Phase 3 code (commits f177a3a, 48c9b96).
GOLDEN = {"a0_image_only": "d3042034e3", "a1_image_text_crop_only": "30ed4af2ea", "a1_image_text_full": "069187e980",
          "a1_text_only": "14e5c01546", "a2_cross_attention": "06cec10aff", "a2_late": "0782768712",
          "a3_ce_label_smoothing": "76bbb050a8", "a3_focal": "269ad64837", "a4_mobilenet_v3_small": "aa636a2359",
          "a4_resnet18": "c94b55e463", "e1_distill_mobilenet": "eb67f1b6ec"}


def cfg(exp):
    return experiment_config(BASE, PLAN, exp, pretrained=False)


class TestHashesAndA5(unittest.TestCase):
    def test_every_existing_experiment_keeps_its_config_hash(self):
        for exp, h in GOLDEN.items():
            self.assertEqual(config_hash(cfg(exp)), h, exp)

    def test_old_experiments_have_no_augment_block(self):
        for exp in GOLDEN:
            self.assertNotIn("augment", cfg(exp), exp)

    def test_a5_differs_from_its_control_only_by_the_augment_block(self):
        pairs = {"r1a_photometric_image": "a0_image_only", "r1b_bgmix_image": "a0_image_only",
                 "r2_bgmix_fused": "a1_image_text_full"}
        for new, control in pairs.items():
            a, b = dict(cfg(control)), dict(cfg(new))
            for d in (a, b):
                d.pop("experiment_name")
            augment = b.pop("augment")
            self.assertEqual(a, b, new)
            self.assertEqual(augment["preset"], "strong")
            self.assertIn("settings", augment)                         # the pre-registered strengths are inside the config
            self.assertNotEqual(config_hash(cfg(new)), config_hash(cfg(control)))
        self.assertFalse(cfg("r1a_photometric_image")["augment"]["background"])
        self.assertTrue(cfg("r1b_bgmix_image")["augment"]["background"])
        self.assertTrue(cfg("r2_bgmix_fused")["augment"]["background"])
        self.assertEqual(cfg("r1a_photometric_image")["augment"]["settings"],
                         cfg("r1b_bgmix_image")["augment"]["settings"])           # same strengths, only background differs

    def test_a5_alias_runs_both_groups_and_all_still_means_a1_to_a4(self):
        self.assertEqual(groups_to_run(PLAN, "A5"), ["A5a", "A5b"])
        exps = experiments_to_run(PLAN, groups_to_run(PLAN, "A5"))
        self.assertEqual(exps, ["a0_image_only", "r1a_photometric_image", "r1b_bgmix_image", "a1_image_text_full",
                                "r2_bgmix_fused"])
        self.assertEqual(len(experiments_to_run(PLAN, groups_to_run(PLAN, "all"))), 10)
        for g in ("A5a", "A5b"):
            spec = PLAN["groups"][g]
            self.assertIn(spec["control"], spec["experiments"])

    def test_selection_is_still_on_clean_validation(self):
        # the training loop's checkpoint rule is unchanged; the distorted score is logged, never selected on
        import inspect
        from src import train
        src = inspect.getsource(train.train_one_seed)
        self.assertIn("val_f1 > best_f1", src)
        self.assertNotIn("val_distorted_macro_f1 >", src)


if __name__ == "__main__":
    unittest.main()
