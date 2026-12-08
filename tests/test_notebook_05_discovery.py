"""Run the discovery / merge cells of notebooks/05_scoring.ipynb against a fake /kaggle/input tree with the real layout
(<dataset>/results/runs, PlantVillage 'segmented' one level deep). Nothing here scores anything."""
import json
import os
import tempfile
import unittest
from pathlib import Path

NB = Path(__file__).resolve().parents[1] / "notebooks" / "05_scoring.ipynb"
LOG31 = "\n".join(["timestamp,checkpoint,seed,experiment,config_hash,n_images,git_commit,reason"] + [f"t,c,42,e{i},h,5,g,r" for i in range(30)]) + "\n"


def cells():
    return ["".join(c["source"]) for c in json.loads(NB.read_text())["cells"] if c["cell_type"] == "code"]


def touch(p: Path, text="x"):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def build_tree(ki: Path, names=("phase-3-result", "phase-4a-result", "phase-4b-results", "phase-4c-results"), skip_core_in=()):
    own = ki / "datasets" / "rehman047"
    for n in names:
        r = own / n / "results"
        touch(r / "runs" / "zz_marker" / "seed_42" / "metrics.json", "{}")
        if n.startswith("phase-3") and n not in skip_core_in:
            for d in ("a0_image_only", "a1_image_text_full"):
                touch(r / "runs" / d / "seed_42" / "metrics.json", "{}")
        if n.startswith("phase-4b") or n.startswith("phase-4c"):
            touch(r / "shifted_access_log.csv", LOG31)
        if n.startswith("phase-4c"):
            for e in ("fa_fused_R5", "r2_bgmix_fused"):
                for s in (42, 123, 456):
                    touch(r / "runs" / e / f"seed_{s}" / "best.pt")
            touch(r / "field_split.csv", "image_id,class,slice,cluster_id\n")
            touch(r / "class_mapping.csv", "class_id,class_name\n")
    touch(own / "plantdoc-dataset" / "train" / "Apple leaf" / "a.jpg")
    pvd = own / "plantvillage-dataset" / "plantvillage dataset"        # 'segmented' one level below the dataset root
    touch(pvd / "segmented" / "Apple___rust" / "a.jpg")
    touch(pvd / "color" / "Apple___rust" / "a.jpg")


class DiscoveryTests(unittest.TestCase):
    def run_cells(self, ki_names=None, **kw):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        root = Path(t.name)
        (root / "src").mkdir()
        ki = root / "kaggle_input"
        build_tree(ki, **({"names": ki_names} if ki_names else {}), **kw)
        old = os.getcwd()
        os.chdir(root)
        self.addCleanup(os.chdir, old)
        g = {}
        cs = cells()
        helpers = next(c for c in cs if "def log_lines" in c)
        disc = next(c for c in cs if 'KI = Path("/kaggle/input")' in c)
        sanity = next(c for c in cs if "need = [" in c)
        exec(helpers, g)
        exec(disc.replace('Path("/kaggle/input")', f'Path(r"{ki}")'), g)
        return g, sanity, root

    def test_real_layout_is_found_merged_and_log_is_31_lines(self):
        g, sanity, root = self.run_cells()
        self.assertEqual(set(g["found"]), {"phase-3-result", "phase-4a-result", "phase-4b-result", "phase-4c-result"})
        for p in g["found"].values():
            self.assertTrue((p / "runs").is_dir())                     # the <dataset>/results layout resolves to the folder holding runs/
        self.assertEqual(g["log_lines"](), 31)
        self.assertTrue((root / "results" / "runs" / "a0_image_only" / "seed_42" / "metrics.json").exists())
        self.assertIn("plantdoc", str(g["pdoc"][0]).lower())
        self.assertEqual(g["pv"][0].name, "plantvillage-dataset")        # found through 'segmented' one level deep
        exec(sanity, g)                                                # fa_fused_R5 / r2_bgmix_fused checkpoints are visible after the merge

    def test_singular_and_plural_both_match(self):
        g, _, _ = self.run_cells(ki_names=("phase-3-results", "phase-4a-results", "phase-4b-result", "phase-4c-result"))
        self.assertEqual(len(g["found"]), 4)

    def test_missing_dataset_stops_with_its_name(self):
        with self.assertRaises(AssertionError) as e:
            self.run_cells(ki_names=("phase-4a-result", "phase-4b-results", "phase-4c-results"))
        self.assertIn("phase-3-result", str(e.exception))

    def test_phase3_without_core_runs_stops(self):
        with self.assertRaises(AssertionError) as e:
            self.run_cells(skip_core_in=("phase-3-result",))
        self.assertIn("a0_image_only", str(e.exception))

    def test_no_leftover_old_matching_code(self):
        text = "\n".join(cells())
        for old in ('print("results dataset:"', "RESULTS_DATASET", "attach PlantVillage (with segmented), PlantDoc and phase-4b-results"):
            self.assertNotIn(old, text)


if __name__ == "__main__":
    unittest.main()
