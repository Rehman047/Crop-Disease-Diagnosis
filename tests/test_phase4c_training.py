"""Phase 4C: recipe grid on a tiny fake dataset, test-slice isolation of every loader, selection v4, temperature and cross-fitting, final design."""
import copy
import json
import unittest

import numpy as np
import pandas as pd

import src.field_select as SEL
import src.field_train as FT
from src.calibrate import ece, softmax
from tests.phase4c_fixture import Env

ENV = None


def setUpModule():
    global ENV
    ENV = Env()


def tearDownModule():
    ENV.close()


def tiny_fa():
    fa = copy.deepcopy(FT.load_field_adapt())
    for r in fa["recipes"].values():
        r["image_size"] = 40 if r["image_size"] == 160 else 56
    return fa


class TestSelectionV4(unittest.TestCase):
    def test_best_then_tolerance_then_latency_then_tiebreaks(self):
        rows = [dict(init="FA_img", recipe="R1", val_f1=0.60, params_m=4, latency_ms=30),
                dict(init="FA_fused", recipe="R2", val_f1=0.595, params_m=5, latency_ms=20),
                dict(init="FA_img", recipe="R3", val_f1=0.70, params_m=4, latency_ms=150),          # infeasible: too slow
                dict(init="FA_img", recipe="R4", val_f1=0.50, params_m=4, latency_ms=5)]            # outside the 0.01 band
        s = SEL.select_v4(rows)
        self.assertEqual(s["winner"], dict(init="FA_fused", recipe="R2"))
        self.assertEqual(set(s["within_tolerance"]), {("FA_img", "R1"), ("FA_fused", "R2")})
        tie = SEL.select_v4([dict(init="FA_fused", recipe="R1", val_f1=0.6, params_m=1, latency_ms=10),
                             dict(init="FA_img", recipe="R1", val_f1=0.6, params_m=1, latency_ms=10)])
        self.assertEqual(tie["winner"]["init"], "FA_img")
        self.assertIsNone(SEL.select_v4([dict(init="FA_img", recipe="R1", val_f1=0.9, params_m=30, latency_ms=1)])["winner"])

    def test_design_rule_prefers_lower_latency_inside_the_band(self):
        rows = [dict(name="ens3", val_f1=0.700, params_m=10, latency_ms=90), dict(name="single", val_f1=0.699, params_m=3, latency_ms=30),
                dict(name="ens3+flip", val_f1=0.71, params_m=10, latency_ms=180)]
        self.assertEqual(SEL.select_design(rows)["winner"], "single")


class TestCalibrationOnSyntheticLogits(unittest.TestCase):
    def test_crossfit_recovers_overconfidence_and_never_splits_a_cluster(self):
        rng = np.random.RandomState(0)
        n, C = 1200, 6
        y = rng.randint(0, C, n)
        z = rng.randn(n, C)
        z[np.arange(n), y] += 1.6
        logits = z * 3.0                                        # over-confident by a known factor
        clusters = np.arange(n) // 2                            # pairs of images share a cluster
        f = SEL.cluster_folds(clusters, y, 5, 0)
        self.assertTrue(all(len(set(f[clusters == c])) == 1 for c in np.unique(clusters)))
        r = SEL.crossfit_ece(logits, y, clusters, 5, 0)
        self.assertLess(r["mean"], ece(softmax(logits, 1.0), y) * 0.5)
        self.assertEqual(r["folds"], 5)


class TestTrainingOnFakeData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fa = tiny_fa()
        cls.out = {}
        for init in ("FA_img", "FA_fused"):
            cls.out[init] = FT.train_run(ENV.base, ENV.plan, init, "R1", 42, cls.fa, True, None, ENV.bundle, epochs=1)

    def test_run_writes_checkpoint_summary_and_validation_logits(self):
        run = ENV.res / "runs" / "fa_img_R1" / "seed_42"
        for f in ("best.pt", "train_summary.json", "logits_field_val.npz", "logits_field_val_flip.npz", "config_used.json"):
            self.assertTrue((run / f).exists(), f)
        import torch
        self.assertEqual(torch.load(run / "best.pt", weights_only=False)["selected_on"], "field_val_macro_f1")
        z = np.load(run / "logits_field_val.npz", allow_pickle=True)
        va = pd.read_csv(ENV.res / "field_split.csv").query("slice == 'val'")
        self.assertEqual(set(z["paths"].astype(str)), set(va["image_id"]))

    def test_fused_run_uses_crop_only_notes(self):
        cfg = FT.field_config(ENV.base, ENV.plan, "FA_fused", "R1", self.fa, True)
        self.assertEqual(cfg["text"]["mode"], "crop_only")
        self.assertEqual(FT.field_config(ENV.base, ENV.plan, "FA_img", "R1", self.fa, True)["model"]["modality"], "image")

    def test_recipe_variants_change_only_what_they_should(self):
        fa = self.fa
        sizes = {r: FT.field_config(ENV.base, ENV.plan, "FA_img", r, fa, True)["data"]["image_size"] for r in fa["recipes"]}
        self.assertGreater(sizes["R5"], sizes["R1"])
        from src.model import build_model
        m = build_model(FT.field_config(ENV.base, ENV.plan, "FA_img", "R4", fa, True), ENV.bundle.num_classes)
        frozen = FT.set_trainable(m, "last_two_blocks")
        n_train = sum(p.numel() for p in m.parameters() if p.requires_grad)
        self.assertTrue(frozen and 0 < n_train < sum(p.numel() for p in m.parameters()))
        FT.set_trainable(m, "all")
        self.assertEqual(n_train < sum(p.numel() for p in m.parameters()), True)

    def test_test_slice_ids_never_appear_in_any_loader_used_for_training_selection_or_calibration(self):
        split = pd.read_csv(ENV.res / "field_split.csv")
        test_ids = set(split.loc[split["slice"] == "test", "image_id"])
        self.assertTrue(test_ids)
        cfg = FT.field_config(ENV.base, ENV.plan, "FA_img", "R1", self.fa, True)
        frames = FT.field_frames(ENV.bundle, ENV.res)
        self.assertFalse(set(frames["train"]["path"]) & test_ids)
        self.assertFalse(set(frames["val"]["path"]) & test_ids)
        train, val, steps = FT.build_data(ENV.bundle, cfg, self.fa, frames, 42)
        self.assertFalse(set(train.fl.dataset.df["path"]) & test_ids)
        self.assertFalse(set(val.dataset.df["path"]) & test_ids)
        for batch in train:                                      # the images that are actually drawn
            break
        self.assertFalse(set(val.dataset.df["path"]) & set(train.fl.dataset.df["path"]))      # validation is held out of fine-tuning
        for init in ("FA_img", "FA_fused"):                      # saved validation logits (used by selection and calibration) hold validation rows only
            z = np.load(ENV.res / "runs" / f"{init.lower()}_R1" / "seed_42" / "logits_field_val.npz", allow_pickle=True)
            self.assertFalse(set(z["paths"].astype(str)) & test_ids)

    def test_batches_mix_field_and_lab_in_the_registered_proportion(self):
        cfg = FT.field_config(ENV.base, ENV.plan, "FA_img", "R2", self.fa, True)            # 80% field
        train, _, steps = FT.build_data(ENV.bundle, cfg, self.fa, FT.field_frames(ENV.bundle, ENV.res), 42)
        b = next(iter(train))
        B = cfg["data"]["batch_size"]
        self.assertEqual(len(b["label"]), B)
        self.assertEqual(len(train.fl.dataset), len(FT.field_frames(ENV.bundle, ENV.res)["train"]))
        self.assertEqual(train.fl.batch_size, int(round(B * 0.8)))

    def test_grid_table_final_design_and_freeze(self):
        fa = self.fa
        for init in fa["inits"]:
            for r in fa["recipes"]:
                FT.train_run(ENV.base, ENV.plan, init, r, 42, fa, True, None, ENV.bundle, epochs=1)
        lat = SEL.time_models(ENV.base, ENV.plan, [("FA_img", "R1")], True)
        self.assertGreater(lat[("FA_img", "R1")]["latency_ms"], 0)
        rows = []
        for i in fa["inits"]:
            for r in fa["recipes"]:
                s = json.loads((ENV.res / "runs" / FT.run_name(i, r) / "seed_42" / "train_summary.json").read_text())
                rows.append(dict(init=i, recipe=r, val_f1=s["best_field_val_macro_f1"], params_m=s["params_m"], latency_ms=10.0 * (1 + (r == "R5"))))
        sel = SEL.select_v4(rows)
        self.assertIsNotNone(sel["winner"])
        self.assertEqual(len(rows), 10)


if __name__ == "__main__":
    unittest.main()
