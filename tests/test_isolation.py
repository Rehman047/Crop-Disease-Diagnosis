"""PlantDoc isolation: training code must not be able to load the shifted-set code.

Run from the repo root:  python -m unittest discover -s tests -v
Each check runs in a FRESH Python process, so modules imported by other tests cannot hide a leak.
"""
import ast
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRAINING_SIDE = ["src/train.py", "src/model.py", "src/text.py", "src/metrics.py", "src/plots.py",
                 "src/run_ablation.py", "src/data.py", "src/plan.py", "src/utils.py", "src/distill.py", "src/restore.py",
                 "src/quantize.py", "src/benchmark.py", "src/pareto.py",
                 "src/operating_point.py", "src/text_sweep.py", "src/corruptions.py", "src/augment.py",
                 "src/quantize_diagnose.py"]


PHASE4B = ["calibrate", "selective", "hc_adjust", "ensemble", "ood", "stress", "explain", "shortcut", "failures", "freeze",
           "logits_inventory"]
PHASE4C = ["field_split", "field_data", "field_train", "field_select", "freeze_field"]
FIELD_REPORT_FORBIDDEN = {"train", "run_ablation", "distill", "quantize", "quantize_diagnose", "benchmark", "model", "data", "shifted",
                          "augment", "corruptions"}


def _fresh_python(code: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=600)


class TestIsolation(unittest.TestCase):
    def test_training_entry_points_do_not_load_shifted_module(self):
        r = _fresh_python("import sys, src.train, src.run_ablation, src.model, src.text, src.metrics, src.plan, src.distill, src.restore, src.quantize, src.benchmark, src.pareto, src.operating_point, src.text_sweep\n"
                          "print('LOADED' if 'src.shifted' in sys.modules else 'CLEAN')")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("CLEAN", r.stdout, "src.shifted was imported by a training-side module")

    def test_evaluate_module_does_not_load_shifted_module_at_import(self):
        # evaluate.py may load PlantDoc code only inside the --shifted command, never at import time.
        r = _fresh_python("import sys, src.evaluate\nprint('LOADED' if 'src.shifted' in sys.modules else 'CLEAN')")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("CLEAN", r.stdout)

    def test_no_training_side_file_imports_shifted_statically(self):
        for rel in TRAINING_SIDE:
            tree = ast.parse((ROOT / rel).read_text())
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.ImportFrom):
                    names = [node.module or ""] + [a.name for a in node.names]
                elif isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                for n in names:
                    self.assertFalse(n and n.split(".")[-1] == "shifted",
                                     f"{rel} imports the shifted module: {ast.dump(node)[:80]}")


    def _imports(self, rel):
        out = []
        for node in ast.walk(ast.parse((ROOT / rel).read_text())):
            if isinstance(node, ast.ImportFrom):
                out += [(node.module or "").split(".")[-1]] + [a.name.split(".")[-1] for a in node.names]
            elif isinstance(node, ast.Import):
                out += [a.name.split(".")[-1] for a in node.names]
        return set(out)

    def test_phase4b_modules_never_import_shifted_or_read_plantdoc(self):
        for m in PHASE4B:
            rel = f"src/{m}.py"
            self.assertNotIn("shifted", self._imports(rel), f"{rel} imports the shifted module")
            text = (ROOT / rel).read_text().lower()
            self.assertNotIn("plantdoc_root", text, f"{rel} refers to the PlantDoc root path")
            self.assertNotIn("logits_shifted", text, f"{rel} refers to shifted logits files")

    def test_phase4b_modules_load_without_shifted(self):
        mods = ", ".join(f"src.{m}" for m in PHASE4B)
        r = _fresh_python(f"import sys, {mods}\nprint('LOADED' if 'src.shifted' in sys.modules else 'CLEAN')")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("CLEAN", r.stdout, "a Phase 4B module pulled in src.shifted")

    def test_field_report_reads_saved_files_only(self):
        bad = self._imports("src/field_report.py") & FIELD_REPORT_FORBIDDEN
        self.assertFalse(bad, f"field_report imports training / data-loading modules: {bad}")
        r = _fresh_python("import sys, src.field_report\nprint('LOADED' if 'src.shifted' in sys.modules else 'CLEAN')")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("CLEAN", r.stdout)


    def test_phase4c_training_selection_and_calibration_modules_never_import_shifted(self):
        for m in PHASE4C:
            self.assertNotIn("shifted", self._imports(f"src/{m}.py"), f"src/{m}.py imports the shifted module")
        mods = ", ".join(f"src.{m}" for m in PHASE4C)
        r = _fresh_python(f"import sys, {mods}\nprint('LOADED' if 'src.shifted' in sys.modules else 'CLEAN')")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("CLEAN", r.stdout, "a Phase 4C training/selection module pulled in src.shifted")

    def test_only_shifted_asks_for_the_field_test_slice(self):
        for f in sorted((ROOT / "src").glob("*.py")):
            if f.name == "shifted.py":
                continue
            for node in ast.walk(ast.parse(f.read_text())):
                if isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", "")) == "load_slice":
                    arg = node.args[0] if node.args else None
                    self.assertFalse(isinstance(arg, ast.Constant) and arg.value == "test", f"{f.name} asks load_slice for the test slice")
                    self.assertTrue(isinstance(arg, ast.Constant) or f.name == "field_data.py", f"{f.name}: load_slice slice name must be a literal")


if __name__ == "__main__":
    unittest.main()
