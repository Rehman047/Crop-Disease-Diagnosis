import os
import unittest

from streamlit.testing.v1 import AppTest

from pathlib import Path

from tests.phase5_fixture import Tmp, make_bundle

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def run_app(bundle, example=1, model=None, explain=False, compare=False, note=""):
    os.environ["DEMO_BUNDLE"] = str(bundle)
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    if model:
        at.radio[0].set_value(model)
    at.checkbox[0].set_value(explain)
    at.checkbox[1].set_value(compare)
    if example:
        at.selectbox[0].select_index(example)                    # the upload step is replaced by the bundled example picker
    if note:
        at.text_area[0].set_value(note)
    return at.run()


class AppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t1, cls.t2 = Tmp(), Tmp()
        cls.b1 = make_bundle(cls.t1.root)[2]
        cls.b2 = make_bundle(cls.t2.root, with_field=True)[2]

    def text(self, at):
        return " ".join([m.value for m in at.subheader] + [m.value for m in at.markdown] + [m.value for m in at.success] + [m.value for m in at.warning] + [m.value for m in at.error] + [m.value for m in at.info] + [m.value for m in at.caption])

    def test_starts_without_a_photo(self):
        at = run_app(self.b1, example=0)
        self.assertFalse(at.exception)
        self.assertIn("Upload a photo", self.text(at))
        self.assertIn("Limits", self.text(at))

    def test_renders_a_result_for_an_example(self):
        at = run_app(self.b1, example=1, explain=True, note="tomato dark spots")
        self.assertFalse(at.exception)
        t = self.text(at)
        self.assertTrue("ANSWER" in t or "NOT SURE" in t)
        self.assertIn("not a substitute for an agronomist", t)
        self.assertIn("synthetic", t)

    def test_compare_toggle_shows_two_results(self):
        at = run_app(self.b1, example=2, compare=True, note="potato brown patches")
        self.assertFalse(at.exception)
        self.assertIn("Image only", self.text(at))

    def test_no_field_option_without_a_field_bundle(self):
        at = run_app(self.b1, example=0)
        self.assertFalse(any("Field-adapted" in o for o in at.radio[0].options))

    def test_field_option_is_labelled_extension(self):
        at = run_app(self.b2, example=1, model="field_adapted")
        self.assertFalse(at.exception)
        self.assertTrue(any("Field-adapted" in o for o in at.radio[0].options))
        self.assertIn("goes beyond the brief", self.text(at))

    def test_missing_bundle_shows_a_clear_error(self):
        os.environ["DEMO_BUNDLE"] = "/nonexistent_bundle"
        at = AppTest.from_file(str(APP), default_timeout=60).run()
        self.assertTrue(any("Build the bundle first" in e.value for e in at.error))


if __name__ == "__main__":
    unittest.main()
