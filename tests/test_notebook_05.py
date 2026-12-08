"""Structure checks for notebooks/05_scoring.ipynb: the scoring flags are off, every real scoring is behind its flag, the guards and expected counts are there."""
import ast
import json
import re
import unittest
from pathlib import Path

NB = Path(__file__).resolve().parents[1] / "notebooks" / "05_scoring.ipynb"


def code_cells():
    nb = json.loads(NB.read_text())
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


class Notebook05Tests(unittest.TestCase):
    def test_every_code_cell_parses(self):
        for s in code_cells():
            ast.parse("\n".join((l[: len(l) - len(l.lstrip())] + "pass") if l.lstrip().startswith(("!", "%")) else l for l in s.splitlines()))

    def test_flags_default_to_false_and_are_never_set_true(self):
        text = "\n".join(code_cells())
        for flag in ("RUN_LAB_SCORING", "RUN_FIELD_SCORING"):
            self.assertEqual(re.findall(rf"^{flag}\s*=\s*(\w+)", text, re.M), ["False"])
            self.assertNotRegex(text, rf"{flag}\s*=\s*True")

    def test_real_scoring_only_inside_its_flag(self):
        for s in code_cells():
            if "--yes-score-once" in s:
                flag = "RUN_LAB_SCORING" if "--score-new-designs" in s else "RUN_FIELD_SCORING"
                self.assertIn(f"if {flag}:", s)
                body = s.split(f"if {flag}:")[1].split("else:")[0]
                self.assertIn("--yes-score-once", body)
                self.assertNotIn("--yes-score-once", s.split(f"if {flag}:")[0])

    def test_log_counts_are_asserted_before_and_after(self):
        text = "\n".join(code_cells())
        for n in ("== 31", "== 52", "== 55"):
            self.assertIn(n, text)
        self.assertIn("Expected log lines after scoring: 52", text)

    def test_31_line_assert_comes_before_any_src_module_is_run(self):
        cells = code_cells()
        first_assert = next(i for i, s in enumerate(cells) if "n == 31" in s)
        first_run = next(i for i, s in enumerate(cells) if re.search(r'run\("src\.', s))
        self.assertLess(first_assert, first_run)

    def test_branch_hashes_and_reports(self):
        text = "\n".join(code_cells())
        self.assertIn('BRANCH = "phase4c-field-adaptation"', text)
        self.assertIn('REPO_URL = "PASTE_URL_HERE"', text)
        for must in ("frozen_final.sha1", "frozen_field.sha1", "field_split.sha1", 'run("src.field_report"', '"--extension"', "scoring_outputs.zip"):
            self.assertIn(must, text)

    def test_dry_runs_have_no_scoring_flag(self):
        for s in code_cells():
            if 'run("src.shifted", "--score-new-designs")' in s or 'run("src.shifted", "--score-field-adapted")' in s:
                self.assertNotIn("--yes-score-once", s)

    def test_merge_never_overwrites(self):
        text = "\n".join(code_cells())
        self.assertIn("if t.exists():", text)
        self.assertNotIn("copytree", text)


if __name__ == "__main__":
    unittest.main()
