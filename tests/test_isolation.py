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


if __name__ == "__main__":
    unittest.main()
