"""Phase 4B helper tests: stress subsample, seen/held-out labels, text perturbations, ensemble timing wrapper, benchmark list."""
import unittest

import pandas as pd
import torch
import torch.nn as nn
import yaml

from src.stress import PerturbedText, is_seen, subsample_test
from src.text import TextSource, load_symptom_bank


def _cfg():
    return yaml.safe_load(open("configs/stress.yaml"))["stress"]


def _text_setup():
    text_cfg = dict(yaml.safe_load(open("configs/ablation_base.yaml"))["text"])
    bank = load_symptom_bank(text_cfg["bank_path"])
    mapping = pd.DataFrame([dict(crop="tomato", condition=c) for c in bank])
    return text_cfg, mapping, bank


class TestStressHelpers(unittest.TestCase):
    def test_subsample_is_deterministic_stratified_and_a_subset(self):
        df = pd.DataFrame([dict(path=f"c{c}/img{i}.jpg", label=c) for c in range(10) for i in range(300)])
        cfg = _cfg()
        a, b = subsample_test(df, cfg), subsample_test(df, cfg)
        self.assertEqual(list(a["path"]), list(b["path"]))
        self.assertTrue(set(a["path"]) <= set(df["path"]))
        self.assertEqual(a["label"].value_counts().nunique(), 1)               # equal per class
        self.assertLessEqual(len(a), cfg["test_subsample"]["images"] + 10)

    def test_seen_vs_heldout(self):
        cfg = _cfg()
        self.assertEqual(is_seen("gaussian_blur", "a0_image_only", cfg), "seen")
        self.assertEqual(is_seen("motion_blur", "r2_bgmix_fused", cfg), "held-out")
        self.assertEqual(is_seen("background_replacement", "r2_bgmix_fused", cfg), "seen")
        self.assertEqual(is_seen("background_replacement", "a0_image_only", cfg), "held-out")
        self.assertEqual(is_seen("composite", "r2_bgmix_fused", cfg), "held-out")      # contains held-out members

    def test_text_perturbations(self):
        text_cfg, mapping, bank = _text_setup()
        cfg = _cfg()
        base = TextSource(text_cfg, mapping, train=False)
        cond = sorted(bank)[0]
        df = pd.DataFrame([dict(path=f"p{i}", label=i % 2, crop="tomato", condition=sorted(bank)[i % 2]) for i in range(6)])
        notes = {}
        for kind in ("typos", "slang", "paraphrase", "truncation", "missing", "empty", "contradictory", "very_long", "mismatched"):
            pt = PerturbedText(kind, 1, base, text_cfg, mapping, cfg, text_cfg["bank_path"], df)
            ids, mask, info = pt("tomato", cond, "p0")
            self.assertEqual(ids.shape[0], text_cfg["max_tokens"])
            notes[kind] = info["note"]
            again = pt("tomato", cond, "p0")[2]["note"]
            self.assertEqual(again, info["note"], f"{kind} is not deterministic")
        self.assertEqual(notes["empty"], "")
        self.assertGreater(len(notes["very_long"].split()), len(notes["truncation"].split()))
        self.assertLessEqual(len(notes["truncation"].split()), cfg["text"]["truncation"]["keep_words"][0])

    def test_paraphrase_bank_does_not_reuse_training_sentences(self):
        text_cfg, _, bank = _text_setup()
        new = yaml.safe_load(open(_cfg()["text"]["phrase_bank"]))["conditions"]
        for cond, phrases in new.items():
            self.assertFalse(set(map(str, phrases)) & set(bank[str(cond).lower()]), cond)


class TestSavedLogitsFormat(unittest.TestCase):
    def test_older_phases_saved_paths_as_object_arrays_and_still_load(self):
        import tempfile
        from pathlib import Path

        import numpy as np

        from src.calibrate import load_logits, logits_path
        with tempfile.TemporaryDirectory() as t:
            f = logits_path(Path(t), "d", 42, "id_val")
            f.parent.mkdir(parents=True)
            np.savez_compressed(f, logits=np.zeros((2, 3), np.float32), labels=np.array([0, 1]),
                                paths=pd.Series(["a/1.jpg", "b/2.jpg"]).to_numpy())     # object dtype, as evaluate.save_logits writes it
            z = load_logits(Path(t), "d", 42, "id_val")
            self.assertEqual(list(z["paths"]), ["a/1.jpg", "b/2.jpg"])


class _Counter(nn.Module):
    has_text = False

    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, x, ids=None, mask=None):
        self.calls += 1
        return torch.zeros(x.shape[0], 3)


class TestEnsembleTiming(unittest.TestCase):
    def test_flip_runs_every_member_twice_and_members_run_sequentially(self):
        from src.ensemble import SeqEnsemble
        ms = [_Counter(), _Counter(), _Counter()]
        x = torch.randn(1, 3, 8, 8)
        SeqEnsemble(ms, flip=False)(x, None, None)
        self.assertEqual([m.calls for m in ms], [1, 1, 1])
        SeqEnsemble(ms, flip=True)(x, None, None)
        self.assertEqual([m.calls for m in ms], [3, 3, 3])

    def test_default_design_list_unchanged_and_extra_is_added(self):
        from src.benchmark import design_list
        from src.plan import PLAN_PATH, load_plan
        from src.quantize import EFFICIENCY_PATH, load_efficiency
        plan, eff = load_plan(PLAN_PATH), load_efficiency(EFFICIENCY_PATH)
        base = design_list(plan, eff)
        more = design_list(plan, eff, ("r2_bgmix_fused",))
        self.assertEqual(len(more), len(base) + 1)
        self.assertEqual([d["name"] for d in more[:len(base)]], [d["name"] for d in base])
        self.assertEqual(more[-1]["name"], "q2_int8_r2_bgmix_fused")


if __name__ == "__main__":
    unittest.main()
