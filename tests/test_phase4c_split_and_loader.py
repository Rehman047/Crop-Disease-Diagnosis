"""Phase 4C: field split (disjoint, grouped, stratified, small-class rule, hash guard) and the guarded slice loader."""
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import src.field_split as FS
from src.field_data import FieldSplitError, load_slice, verify_split
from tests.make_fake_data import make

CFG = FS.load_split_config()


def toy_frame(sizes: dict) -> pd.DataFrame:
    rows = [dict(image_id=f"{c}/{i}.jpg", **{"class": c}) for c, n in sizes.items() for i in range(n)]
    return pd.DataFrame(rows)


class TestAssign(unittest.TestCase):
    def test_slices_are_disjoint_grouped_and_stratified(self):
        df = toy_frame({"a": 40, "b": 20, "c": 10})
        clusters = np.arange(len(df))
        clusters[:6] = 0                                   # one cluster of 6 images in class a
        clusters[45:49] = 45                               # one cluster of 4 images in class b
        d = FS.assign_slices(df, clusters, CFG)
        FS.verify_disjoint(d)
        self.assertEqual(len(d), len(df))
        for c in "abc":
            g = d[d["class"] == c]
            self.assertGreaterEqual((g["slice"] == "test").sum(), 1)
            self.assertGreaterEqual((g["slice"] == "train").sum(), 1)
        a = d[d["class"] == "a"]
        self.assertAlmostEqual((a["slice"] == "test").mean(), 0.30, delta=0.16)        # one 6-image cluster may overshoot
        self.assertAlmostEqual((a["slice"] == "train").mean(), 0.55, delta=0.16)

    def test_small_classes_go_to_train_and_are_listed(self):
        df = toy_frame({"big": 30, "tiny": 3, "four": 4})
        d = FS.assign_slices(df, np.arange(len(df)), CFG)
        self.assertTrue((d[d["class"] == "tiny"]["slice"] == "train").all())
        self.assertGreaterEqual((d[d["class"] == "four"]["slice"] == "test").sum(), 1)       # >= 4 images: at least 1 in test
        rep = FS.split_report(d)
        self.assertIn("tiny", rep["small_classes"])
        self.assertNotIn("four", rep["small_classes"])

    def test_a_class_that_is_one_cluster_cannot_empty_train(self):
        df = toy_frame({"x": 8, "y": 20})
        cl = np.array([0] * 8 + list(range(1, 21)))
        d = FS.assign_slices(df, cl, CFG)
        self.assertTrue((d[d["class"] == "x"]["slice"] == "train").all())
        self.assertIn("x", FS.split_report(d)["small_classes"])

    def test_cluster_spanning_two_classes_stays_in_one_slice(self):
        df = toy_frame({"a": 12, "b": 12})
        cl = np.arange(24)
        cl[0], cl[12] = 99, 99                             # one image of each class in the same cluster
        d = FS.assign_slices(df, cl, CFG)
        FS.verify_disjoint(d)
        self.assertEqual(d.attrs["clusters_spanning_two_classes"], 1)

    def test_deterministic(self):
        df = toy_frame({"a": 30, "b": 17})
        cl = np.arange(len(df))
        self.assertTrue(FS.assign_slices(df, cl, CFG).equals(FS.assign_slices(df, cl, CFG)))


class TestBuiltSplitAndLoader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        pv, pdr = make(root / "fake", n_pv=24, n_pd=12)
        (root / "results").mkdir()
        cls.base = root / "base.yaml"
        cls.base.write_text(yaml.safe_dump({"extends": str(Path("configs/ablation_base.yaml").resolve()),
                                            "paths": {"plantvillage_root": str(pv), "plantdoc_root": str(pdr), "results_dir": str(root / "results")}}))
        from src.data import prepare_data
        from src.utils import load_config
        cfg = load_config(str(cls.base))
        cfg["smoke"]["enabled"] = True
        prepare_data(cfg, verbose=False)                   # writes class_mapping.csv (needed by the split)
        cls.res = root / "results"
        cls.sha, cls.small = str(root / "split.sha1"), str(root / "small.txt")
        cls.report = FS.build(str(cls.base), cls.res, False, cls.sha, cls.small)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_split_file_hash_and_disjointness(self):
        d = pd.read_csv(self.res / "field_split.csv")
        FS.verify_disjoint(d)
        self.assertEqual(set(d.columns), {"image_id", "class", "slice", "cluster_id"})
        self.assertEqual(Path(self.sha).read_text().strip(), hashlib.sha1((self.res / "field_split.csv").read_bytes()).hexdigest())
        self.assertEqual(sum(self.report["images_per_slice"].values()), len(d))

    def test_loader_returns_train_and_val_and_checks_the_hash(self):
        tr, va = load_slice("train", self.res, self.sha), load_slice("val", self.res, self.sha)
        self.assertFalse(set(tr["path"]) & set(va["path"]))
        self.assertTrue({"path", "label", "crop", "condition"} <= set(tr.columns))
        Path(self.sha).write_text("0" * 40 + "\n")
        try:
            with self.assertRaises(FieldSplitError):
                verify_split(self.res, self.sha)
        finally:
            Path(self.sha).write_text(FS.sha1_of(self.res / "field_split.csv") + "\n")

    def test_test_slice_is_refused_for_everyone_but_shifted(self):
        with self.assertRaises(FieldSplitError):
            load_slice("test", self.res, self.sha)                                   # called from a test module
        import src.shifted as shifted
        df = shifted.field_test_frame(self.res, self.sha)                           # accepted: the caller module is src.shifted
        self.assertEqual(set(df["path"]), set(pd.read_csv(self.res / "field_split.csv").query("slice == 'test'")["image_id"]))
        self.assertGreater(len(df), 0)


if __name__ == "__main__":
    unittest.main()
