"""Tests for the final Phase 5 documents: findings, report numbers, provenance, figure and demo-log helpers. No PlantDoc, no shifted import."""
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src import demo_test_log, findings, provenance, readme_results, report_numbers
from src.facts import frozen_plan
from tests.phase5_fixture import Tmp
from tests.phase5_results_fixture import make_fake_results, write_frozen


class FindingsTests(unittest.TestCase):
    def test_missing_files_say_not_available_and_name_the_file(self):
        t = Tmp()
        res = make_fake_results(t.root)
        fz, hs = write_frozen(t.root)
        fp = frozen_plan(fz, hs)
        out = findings.findings(res, fp, None)
        self.assertEqual(len(out), 7)
        self.assertIn("not available", out[0])
        self.assertIn("results/field_report/field_metrics.csv", out[0])
        self.assertIn("not available", out[5])
        self.assertTrue(all(o.startswith(f"({k})") for o, k in zip(out, ("i", "ii", "iii", "iv", "v", "vi", "vii"))))

    def test_member_lower_than_ensemble_is_computed_from_the_files(self):
        import pandas as pd
        t = Tmp()
        res = make_fake_results(t.root)
        fz, hs = write_frozen(t.root)
        fp = frozen_plan(fz, hs)
        n, single = fp["final"]["name"], fp["alternatives"]["best_fp32_single"]["name"]
        rows = [dict(name=n, when="after_frozen_T", replicate=0, n=100, macro_f1=0.25, high_cost_recall=0.4, sel_coverage=0.9, sel_selective_accuracy=0.3, tau=0.15),
                dict(name=single, when="after_frozen_T", replicate=0, n=100, macro_f1=0.35, high_cost_recall=0.5, sel_coverage=0.5, sel_selective_accuracy=0.6, tau=0.3)]
        (res / "field_report").mkdir(exist_ok=True)
        pd.DataFrame(rows).to_csv(res / "field_report" / "field_metrics.csv", index=False)
        s = findings.f1_member_vs_ensemble(res, fp)
        self.assertIn("LOWER", s)
        self.assertIn("0.250 against 0.350", s)
        c = findings.coverage_finding(res, fp)
        self.assertIn("coverage 0.900", c)
        self.assertIn("accuracy on answered photos 0.300", c)


class ReportNumbersTests(unittest.TestCase):
    def test_builds_on_partial_results_and_lists_what_is_missing(self):
        t = Tmp()
        res = make_fake_results(t.root)
        fz, hs = write_frozen(t.root)
        text = report_numbers.build(res, frozen_plan(fz, hs), None)
        for h in ("## 1. Data and splits", "## 4. INT8", "## 12. Shifted-set", "## 15. Findings the report must state", "## 16. Items marked not available"):
            self.assertIn(h, text)
        self.assertIn("not available", text)
        self.assertNotIn("Traceback", text)
        self.assertIn("results/field_report/field_metrics.csv", text)

    def test_every_table_names_its_source(self):
        t = Tmp()
        res = make_fake_results(t.root)
        fz, hs = write_frozen(t.root)
        text = report_numbers.build(res, frozen_plan(fz, hs), None)
        self.assertGreaterEqual(text.count("Source: `"), 8)


class ProvenanceTests(unittest.TestCase):
    def test_reads_git_and_the_access_log(self):
        t = Tmp()
        res = make_fake_results(t.root)
        text = provenance.build(res)
        self.assertIn("## 1. Commits per config", text)
        self.assertIn("configs/frozen_final.yaml", text)
        self.assertIn("scoring rows", text)

    def test_missing_log_is_stated(self):
        t = Tmp()
        self.assertIn("not available", provenance.build(t.root / "nothing"))


class DemoLogHelpers(unittest.TestCase):
    def test_degradations_change_the_picture_and_keep_it_valid(self):
        img = Image.fromarray((np.random.RandomState(0).rand(200, 200, 3) * 255).astype("uint8"))
        for kind in ("heavy blur", "very dark", "glare (mild)", "glare (strong)", "colour cast", "tiny (48 px)"):
            out = demo_test_log.degrade(img, kind)
            self.assertEqual(out.mode, "RGB")
            self.assertFalse(np.array_equal(np.asarray(out.resize(img.size)), np.asarray(img)), kind)
        self.assertEqual(demo_test_log.degrade(img, "tiny (48 px)").size, (48, 48))
        for kind in ("plain wall", "drawing", "random noise"):
            self.assertEqual(demo_test_log.non_leaf(kind).size, (256, 256))


class ReadmeTests(unittest.TestCase):
    def test_only_the_block_between_the_markers_changes(self):
        t = Tmp()
        res = make_fake_results(t.root)
        f = t.root / "README.md"
        f.write_text("before\n" + readme_results.BEGIN + "\nold\n" + readme_results.END + "\nafter\n")
        readme_results.fill(f, res)
        text = f.read_text()
        self.assertTrue(text.startswith("before\n") and text.endswith("\nafter\n"))
        self.assertNotIn("old", text)
        self.assertIn("**Round by round**", text)
        with self.assertRaises(SystemExit):
            f.write_text("no markers here")
            readme_results.fill(f, res)


class IsolationTests(unittest.TestCase):
    def test_new_modules_never_import_shifted(self):
        mods = ("findings", "report_numbers", "provenance", "demo_test_log", "readme_results")
        code = "import sys, " + ", ".join(f"src.{m}" for m in mods) + "\nassert 'src.shifted' not in sys.modules\n"
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        import re
        for m in mods:
            self.assertIsNone(re.search(r"(import|from)\s+(\.|src\.)?shifted", Path(f"src/{m}.py").read_text()), m)


if __name__ == "__main__":
    unittest.main()
