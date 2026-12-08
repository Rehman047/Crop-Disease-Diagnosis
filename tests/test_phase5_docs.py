import re
import subprocess
import sys
import unittest
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image
import matplotlib.pyplot as plt

from src import model_card, report_figures, traceability
from src.facts import NOT_YET, frozen_plan
from tests.phase5_fixture import Tmp
from tests.phase5_results_fixture import make_fake_results, write_frozen

NUM = re.compile(r"(?<![\w.])-?\d+\.\d+(?![\w.])")


def source_numbers(res: Path, plan_file: str) -> set:
    """Every number that appears in a result file, the frozen plan or the targets config (floats and their rounded forms are matched later)."""
    nums = set()

    def walk(o):
        if isinstance(o, dict):
            [walk(x) for x in o.values()]
        elif isinstance(o, list):
            [walk(x) for x in o]
        elif isinstance(o, (int, float)) and not isinstance(o, bool):
            nums.add(float(o))
    import json
    for f in Path(res).rglob("*"):
        if f.suffix == ".csv":
            d = pd.read_csv(f)
            nums.update(float(x) for x in d.select_dtypes("number").to_numpy().ravel() if x == x)
        elif f.suffix == ".json":
            walk(json.loads(f.read_text()))
    walk(yaml.safe_load(open(plan_file)))
    walk(yaml.safe_load(open("configs/baseline.yaml"))["eval"]["targets"])
    return nums


def unexplained(text: str, nums: set) -> list:
    bad = []
    for tok in NUM.findall(text):
        d = len(tok.split(".")[1])
        x = float(tok)
        if not any(abs(round(n, d) - x) < 1e-9 or abs(n - x) < 1e-9 for n in nums):
            bad.append(tok)
    return bad


class CardAndTraceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = Tmp()
        cls.res = make_fake_results(cls.t.root)
        cls.fz, cls.hs = write_frozen(cls.t.root)
        cls.fp = frozen_plan(cls.fz, cls.hs)
        cls.card = model_card.build(cls.res, cls.fp, None)
        cls.trace = traceability.build(cls.res, cls.fp, None, card_path=str(cls.t.root / "MODEL_CARD.md"))

    def test_every_number_in_the_card_is_in_a_source_file(self):
        self.assertEqual(unexplained(self.card, source_numbers(self.res, self.fz)), [])

    def test_every_number_in_the_traceability_table_is_in_a_source_file(self):
        self.assertEqual(unexplained(self.trace, source_numbers(self.res, self.fz)), [])

    def test_field_results_say_not_yet_scored_when_the_report_is_missing(self):
        self.assertIn(NOT_YET, self.card)
        row = [l for l in self.trace.splitlines() if l.startswith("| Shifted macro F1") and "(lab-only)" in l][0]
        self.assertIn("NOT YET SCORED", row)
        self.assertNotRegex(row, r"\d\.\d{3}")

    def test_round_one_field_number_comes_from_metrics_json_when_no_field_report_exists(self):
        row = [l for l in model_card.rounds_section(self.res, self.fp, None).splitlines() if "a0_image_only" in l][0]
        self.assertIn("0.123 +/- 0.000 (n=1) (before T, metrics.json)", row)
        self.assertNotIn(NOT_YET, row)

    def test_group_labels_and_extension_sentence(self):
        self.assertIn("lab-only", self.card)
        self.assertIn("EXTENSION that goes beyond the brief's rule", self.card)
        self.assertIn("field-adapted", self.trace)

    def test_status_logic(self):
        self.assertEqual(traceability.judge(0.8, 0.9, True), "NOT MET")
        self.assertEqual(traceability.judge(0.95, 0.9, True), "MET")
        self.assertEqual(traceability.judge(0.2, 0.1, False), "NOT MET")
        self.assertEqual(traceability.judge(None, 0.1, False), "NOT YET SCORED")

    def test_shifted_once_row_counts_the_log(self):
        self.assertIn("2 scorings, 0 repeated", self.trace)
        t = Tmp()
        res = make_fake_results(t.root, log_repeats=1)
        tr = traceability.build(res, self.fp, None, card_path="x")
        self.assertIn("1 repeated", tr)
        self.assertIn("NOT MET", [l for l in tr.splitlines() if "used once" in l][0])

    def test_field_rows_fill_in_when_the_report_exists(self):
        t = Tmp()
        res = make_fake_results(t.root, with_field=True)
        fp = self.fp
        ffp = dict(final_design=dict(name="ens3"), recipe="R1")
        tr = traceability.build(res, fp, ffp, card_path="x")
        self.assertIn("0.765", tr)
        self.assertIn("0.4321"[:5], tr)
        card = model_card.build(res, fp, ffp)
        self.assertIn("0.765", card)
        self.assertEqual(unexplained(card, source_numbers(res, self.fz)), [])

    def test_failure_cases_are_labelled_hypotheses(self):
        self.assertIn("hypothesis", self.card.lower())
        self.assertGreaterEqual(self.card.count("the background drives the mistake"), 5)

    def test_card_has_all_sections(self):
        for s in ("Model details", "Intended use", "Data", "Training", "Metrics", "Field results", "What changed", "Stakeholders", "Limitations", "Ethical", "report problems"):
            self.assertIn(s, self.card)


class FigureTests(unittest.TestCase):
    def test_figures_tables_and_index(self):
        t = Tmp()
        res = make_fake_results(t.root)
        fz, hs = write_frozen(t.root)
        out = t.root / "assets"
        out.mkdir()
        ix = report_figures.Index(out)
        report_figures.pareto(res, out, ix)
        report_figures.reliability(res, out, ix, ["d_fused"])
        report_figures.stress(res, out, ix), report_figures.risk_coverage(res, out, ix), report_figures.shortcut(res, out, ix), report_figures.gradcam(res, out, ix)
        report_figures.tables(res, out, ix), report_figures.field_figures(res, out, ix)
        for f in ("pareto_distorted_val_f1_vs_latency.png", "pareto_clean_id_f1_vs_latency.png", "reliability_before_after.png", "stress_curves_seen_vs_heldout.png",
                  "risk_coverage.png", "shortcut_checks.png", "gradcam_grid.png"):
            self.assertTrue((out / f).exists(), f)
        dpi = Image.open(out / "shortcut_checks.png").info.get("dpi")
        self.assertAlmostEqual(dpi[0], 300, delta=1)
        for f in ("ood_auroc.tex", "ablation_A1.md", "ablation_A5a.tex", "rounds_summary.md"):
            self.assertTrue((out / f).exists(), f)
        for f in ("pareto_distorted_val_f1_vs_latency", "reliability_before_after", "stress_curves_seen_vs_heldout", "risk_coverage", "shortcut_checks", "ood_auroc", "ablation_A1"):
            self.assertTrue((out / f"{f}.csv").exists(), f"source table beside {f}")
        self.assertGreaterEqual(min(plt.rcParams[k] for k in ("font.size", "axes.labelsize", "legend.fontsize", "xtick.labelsize", "ytick.labelsize")), 8)
        self.assertTrue(any("SKIPPED" in r[2] and "field" in r[0] for r in ix.rows))        # no field report: skipped with a message
        self.assertFalse((out / "field_results.png").exists())

    def test_field_figure_only_with_the_field_report(self):
        t = Tmp()
        res = make_fake_results(t.root, with_field=True)
        out = t.root / "a"
        out.mkdir()
        report_figures.field_figures(res, out, report_figures.Index(out))
        self.assertTrue((out / "field_results.png").exists())


class IsolationTests(unittest.TestCase):
    def test_nothing_new_imports_shifted(self):
        code = ("import sys, app.engine, src.export_demo, src.model_card, src.traceability, src.report_figures, src.facts\n"
                "assert 'src.shifted' not in sys.modules, 'shifted was imported'\n")
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        for f in list(Path("app").glob("*.py")) + [Path(f"src/{m}.py") for m in ("export_demo", "model_card", "traceability", "report_figures", "facts")]:
            self.assertNotRegex(f.read_text(), r"(import|from)\s+(\.|src\.)?shifted", str(f))


if __name__ == "__main__":
    unittest.main()
