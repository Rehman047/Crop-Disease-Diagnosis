"""Phase 4B: the data pipeline must work when PlantDoc is not present at all (it is never opened in this phase)."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock


import src.data as data
from src.plan import BASE_PATH
from tests.make_fake_data import make


def _cfg(root: Path, pv, pd_root):
    from src.utils import load_config
    cfg = load_config(BASE_PATH)
    cfg["paths"] = dict(cfg["paths"], plantvillage_root=str(pv), plantdoc_root=str(pd_root), results_dir=str(root / "results"))
    cfg["smoke"] = dict(cfg["smoke"], enabled=True)
    return cfg


class TestNoPlantDoc(unittest.TestCase):
    def test_prepare_data_without_plantdoc_reads_saved_mapping_and_never_lists_plantdoc(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            pv, pd_root = make(root / "fake")
            cfg = _cfg(root, pv, pd_root)
            (root / "results").mkdir()
            b1 = data.prepare_data(cfg, verbose=False)                       # earlier phases: lists PlantDoc folder names
            self.assertIsNotNone(b1.plantdoc_root)
            cfg2 = _cfg(root, pv, root / "does_not_exist")                   # PlantDoc missing now
            with mock.patch.object(data, "plantdoc_class_folders", side_effect=AssertionError("PlantDoc was listed")):
                b2 = data.prepare_data(cfg2, verbose=False, plantdoc_listing=False)
                with mock.patch.dict(os.environ, {"PHASE4B_NO_PLANTDOC": "1"}):
                    b3 = data.prepare_data(cfg2, verbose=False)
            self.assertIsNone(b2.plantdoc_root)
            self.assertEqual(list(b1.splits["val"]["path"]), list(b2.splits["val"]["path"]))
            self.assertEqual(list(b1.class_names), list(b3.class_names))

    def test_missing_saved_mapping_is_an_error_not_a_silent_guess(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            pv, _ = make(root / "fake")
            (root / "results").mkdir()
            with self.assertRaises(FileNotFoundError):
                data.prepare_data(_cfg(root, pv, root / "none"), verbose=False, plantdoc_listing=False)


if __name__ == "__main__":
    unittest.main()
