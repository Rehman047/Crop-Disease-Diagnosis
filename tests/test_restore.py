"""restore.py: copies reports + checkpoints, verifies every run, refuses mismatches, never edits the access log.

Fake folders only (tiny checkpoints with the same keys real ones have). Run: python -m unittest discover -s tests -v
"""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import torch

from src.restore import restore

LOG = "timestamp,checkpoint,seed,experiment,config_hash,n_images,git_commit,reason\n" \
      "t,c,42,exp_a,h,10,g,\nt,c,123,exp_a,h,10,g,\n"


def make_run(reports: Path, ckpts: Path, exp: str, seed: int, ckpt_hash=None, ckpt_f1=None):
    """One fake run: reports side (config_used, train_summary, metrics) + checkpoint side (best.pt)."""
    h, f1 = f"hash_{exp}", 0.9 + seed / 1e5
    r = reports / "runs" / exp / f"seed_{seed}"
    r.mkdir(parents=True)
    (r / "config_used.json").write_text(json.dumps({"_config_hash": h}))
    (r / "train_summary.json").write_text(json.dumps({"best_val_macro_f1": f1}))
    (r / "metrics.json").write_text(json.dumps({"id_test": {"macro_f1": 0.99}}))
    c = ckpts / "runs" / exp / f"seed_{seed}"
    c.mkdir(parents=True)
    torch.save({"model_state": {"w": torch.zeros(2)}, "class_names": ["a", "b"], "config_hash": ckpt_hash or h,
                "val_macro_f1": f1 if ckpt_f1 is None else ckpt_f1, "selected_on": "id_val_macro_f1"}, c / "best.pt")


class TestRestore(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.rep, self.ck, self.out = self.tmp / "reports_ds" / "results", self.tmp / "ckpt_ds", self.tmp / "out"
        self.rep.mkdir(parents=True)
        (self.rep / "shifted_access_log.csv").write_text(LOG)
        (self.rep / "splits").mkdir()
        (self.rep / "splits" / "split.csv").write_text("x\n")

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_good_runs_are_copied_and_log_is_untouched(self):
        for s in (42, 123):
            make_run(self.rep, self.ck, "exp_a", s)
        r = restore(self.rep.parent, [self.ck], self.out)           # dataset root is one level above results/
        self.assertTrue(r["ok"])
        self.assertEqual((r["runs_found"], r["matched"], r["log_lines"]), (2, 2, 2))
        self.assertTrue((self.out / "runs" / "exp_a" / "seed_42" / "best.pt").exists())
        self.assertTrue((self.out / "runs" / "exp_a" / "seed_42" / "metrics.json").exists())
        self.assertEqual((self.out / "shifted_access_log.csv").read_text(), LOG)   # byte for byte

    def test_mismatched_checkpoint_fails_and_is_not_copied(self):
        make_run(self.rep, self.ck, "exp_a", 42)
        make_run(self.rep, self.ck, "exp_a", 123, ckpt_hash="other_hash")        # a different config's checkpoint
        make_run(self.rep, self.ck, "exp_b", 42, ckpt_f1=0.5)                    # a different epoch's checkpoint
        r = restore(self.rep, [self.ck], self.out)
        self.assertFalse(r["ok"])
        self.assertEqual(r["matched"], 1)
        status = {(a, b): s for a, b, s in zip(r["table"]["experiment"], r["table"]["seed"], r["table"]["status"])}
        self.assertEqual(status[("exp_a", 42)], "ok")
        self.assertEqual(status[("exp_a", 123)], "FAIL")
        self.assertEqual(status[("exp_b", 42)], "FAIL")
        self.assertFalse((self.out / "runs" / "exp_a" / "seed_123" / "best.pt").exists())
        self.assertFalse((self.out / "runs" / "exp_b" / "seed_42" / "best.pt").exists())

    def test_missing_checkpoint_fails_and_smoke_is_skipped(self):
        make_run(self.rep, self.ck, "exp_a", 42)
        shutil.rmtree(self.ck / "runs")                                          # reports exist, checkpoint does not
        make_run(self.rep / "smoke", self.tmp / "smoke_ck", "exp_s", 1)          # smoke folder inside the reports
        r = restore(self.rep, [self.ck], self.out)
        self.assertFalse(r["ok"])
        self.assertEqual(r["runs_found"], 1)                                     # the smoke run is not counted
        self.assertFalse((self.out / "smoke").exists())

    def test_existing_different_log_is_a_conflict_not_overwritten(self):
        make_run(self.rep, self.ck, "exp_a", 42)
        self.out.mkdir()
        (self.out / "shifted_access_log.csv").write_text("different\n")
        r = restore(self.rep, [self.ck], self.out)
        self.assertFalse(r["ok"])
        self.assertEqual((self.out / "shifted_access_log.csv").read_text(), "different\n")


if __name__ == "__main__":
    unittest.main()
