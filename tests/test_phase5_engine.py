import json
import shutil
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter

from app.engine import (Engine, check_quality, combine_members, decide, fit_quality_thresholds, member_probs, open_image, quality_metrics)
from tests.phase5_fixture import Tmp, make_bundle, make_results, fake_plan
from src.export_demo import build_bundle


class DecisionTests(unittest.TestCase):
    plan = dict(tau=dict(max_softmax=0.6, member_disagreement=-0.1), energy_threshold=None)

    def test_answer(self):
        self.assertEqual(decide(0.9, -0.01, self.plan), ("ANSWER", []))

    def test_low_confidence(self):
        self.assertEqual(decide(0.3, -0.01, self.plan), ("NOT SURE", ["low confidence"]))

    def test_members_disagree(self):
        self.assertEqual(decide(0.9, -0.5, self.plan), ("NOT SURE", ["members disagree"]))

    def test_single_model_has_no_disagreement_reason(self):
        self.assertEqual(decide(0.9, None, self.plan)[0], "ANSWER")

    def test_energy_only_when_the_plan_has_a_threshold(self):
        self.assertEqual(decide(0.9, None, self.plan, energy=-50.0)[0], "ANSWER")            # no threshold in the plan: no OOD flag
        p = dict(self.plan, energy_threshold=2.0)
        self.assertEqual(decide(0.9, None, p, energy=1.0), ("NOT SURE", ["energy score says out-of-distribution"]))

    def test_bad_photo_is_a_reason_only_when_already_not_sure(self):
        self.assertEqual(decide(0.3, None, self.plan, quality_ok=False)[1], ["photo quality too low", "low confidence"])
        self.assertEqual(decide(0.9, None, self.plan, quality_ok=False), ("ANSWER", []))     # the prediction is not silently changed

    def test_combine_applies_temperature_then_bias(self):
        p = member_probs([np.array([2.0, 1.0, 0.0])], T=2.0)
        self.assertAlmostEqual(p.sum(), 1.0)
        self.assertEqual(int(p.argmax()), 0)
        mix = combine_members([np.array([0.5, 0.4, 0.1]), np.array([0.5, 0.4, 0.1])], bias_b=0.0, hc_idx=[1])
        np.testing.assert_allclose(mix, [0.5, 0.4, 0.1])
        biased = combine_members([np.array([0.5, 0.4, 0.1])], bias_b=1.0, hc_idx=[1])
        self.assertGreater(biased[1], biased[0])                                              # b = 1 favours the high-cost class


class QualityTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(1)
        # "sharp" textured images with a mid brightness
        self.sharp = [Image.fromarray((rng.rand(256, 256, 3) * 160 + 40).astype("uint8")) for _ in range(30)]
        self.th = fit_quality_thresholds([quality_metrics(i) for i in self.sharp])

    def test_normal_passes(self):
        self.assertTrue(check_quality(quality_metrics(self.sharp[0]), self.th)["ok"])

    def test_blurred_fails_blur_only(self):
        q = check_quality(quality_metrics(self.sharp[0].filter(ImageFilter.GaussianBlur(6))), self.th)
        self.assertFalse(q["checks"]["blur"]["ok"])
        self.assertIn("Retake", q["suggestion"])

    def test_dark_fails_darkness(self):
        dark = Image.fromarray((np.asarray(self.sharp[0]) * 0.1).astype("uint8"))
        self.assertFalse(check_quality(quality_metrics(dark), self.th)["checks"]["darkness"]["ok"])

    def test_glare_and_tiny(self):
        white = Image.fromarray(np.full((256, 256, 3), 255, "uint8"))
        self.assertFalse(check_quality(quality_metrics(white), self.th)["checks"]["glare"]["ok"])
        self.assertFalse(check_quality(quality_metrics(self.sharp[0].resize((40, 40))), self.th)["checks"]["size"]["ok"])

    def test_thresholds_come_from_the_given_images(self):
        m = [quality_metrics(i)["blur"] for i in self.sharp]
        self.assertAlmostEqual(self.th["blur_min"], float(np.percentile(m, 5)))


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = Tmp()
        cls.res, cls.pv, cls.out, cls.bundle = make_bundle(cls.t.root)
        cls.eng = Engine(cls.out)
        cls.img = Image.open(cls.pv / "tomato_late_blight/0.jpg")

    def test_parity_with_saved_logits_for_20_images_through_the_app_path(self):
        from src.text import TextSource
        import pandas as pd
        mapping = pd.read_csv(self.res / "class_mapping.csv")
        test = pd.read_csv(self.res / "splits" / "test.csv")
        for k, m in enumerate(self.eng.models()["lab_final"]["members"]):
            z = np.load(self.res / "runs" / m["design"] / "seed_42" / "logits_id_test.npz", allow_pickle=True)
            src = TextSource(dict(m["cfg"]["text"], bank_path="configs/symptom_bank.yaml"), mapping, train=False)
            n = min(20, len(test))
            for i in range(n):
                r = test.iloc[i]
                ids, mask, _ = src(r.crop, r.condition, r.path)
                lg = self.eng.member_logits("lab_final", k, Image.open(self.pv / r.path), ids, mask)[0]
                self.assertLess(np.abs(lg - z["logits"][i]).max(), 1e-4)
        self.assertTrue(all(r["ok"] for r in self.bundle["parity"]))

    def test_partial_dataset_copy_needs_only_present_and_the_check_still_runs(self):
        t = Tmp()
        res, pv = make_results(t.root)
        for f in sorted(pv.glob("tomato_late_blight/*.jpg"))[:6]:        # a partial copy: some images are missing
            f.unlink()
        with self.assertRaises(Exception):                                 # without the option a missing image is an error
            build_bundle(res, t.root / "b1", fake_plan(), None, pv)
        b = build_bundle(res, t.root / "b2", fake_plan(), None, pv, only_present=True)
        self.assertEqual(b["images_subset"], "only images present in a partial local copy of the dataset")
        self.assertTrue(all(r["ok"] and (r["n"] or 0) > 0 for r in b["parity"] if r["note"] == ""))
        # the check still catches a wrong logit on a partial copy
        f = res / "runs" / "d_fused" / "seed_42" / "logits_id_test.npz"
        z = dict(np.load(f, allow_pickle=True)); z["logits"] = z["logits"] + 0.01; np.savez_compressed(f, **z)
        with self.assertRaises(SystemExit):
            build_bundle(res, t.root / "b3", fake_plan(), None, pv, only_present=True)

    def test_open_image_gives_a_plain_message_for_bad_files(self):
        import io
        with self.assertRaises(ValueError) as c:
            open_image(io.BytesIO(b"this is a text file, not a picture"))
        self.assertIn("could not be read as a picture", str(c.exception))
        buf = io.BytesIO()
        self.img.save(buf, "JPEG")
        with self.assertRaises(ValueError):                                    # an upload that was cut short
            open_image(io.BytesIO(buf.getvalue()[: len(buf.getvalue()) // 2]))
        ok = open_image(io.BytesIO(buf.getvalue()))
        self.assertEqual(ok.size, self.img.size)

    def test_odd_picture_modes_and_sizes_do_not_crash(self):
        for im in (self.img.convert("RGBA"), self.img.convert("L"), self.img.convert("P"), self.img.convert("CMYK"), Image.new("RGB", (1, 1), (10, 200, 30))):
            r = self.eng.predict(im, "", "lab_final")
            self.assertIn(r["status"], ("ANSWER", "NOT SURE"))
        tiny = self.eng.predict(Image.new("RGB", (1, 1)), "", "lab_final")
        self.assertIn("size", tiny["quality"]["failed"])

    def test_exporter_refuses_when_logits_do_not_match(self):
        t = Tmp()
        res, pv = make_results(t.root)
        f = res / "runs" / "d_fused" / "seed_42" / "logits_id_test.npz"
        z = dict(np.load(f, allow_pickle=True))
        z["logits"] = z["logits"] + 0.01
        np.savez_compressed(f, **z)
        with self.assertRaises(SystemExit):
            build_bundle(res, t.root / "b", fake_plan(), None, pv)
        self.assertFalse((t.root / "b" / "bundle.json").exists())              # an unfinished bundle is not usable

    def test_predict_returns_everything_the_app_shows(self):
        r = self.eng.predict(self.img, "tomato leaves with dark spots", "lab_final", explain=True)
        self.assertIn(r["status"], ("ANSWER", "NOT SURE"))
        self.assertEqual(len(r["top3"]), 3)
        self.assertAlmostEqual(r["confidence"], r["top3"][0]["prob"])
        self.assertTrue(all(k in r["timing_ms"] for k in ("quality", "model", "explain", "total")))
        self.assertEqual(r["cam"]["cam"].shape, (64, 64))
        self.assertTrue(np.isfinite(r["cam"]["cam"]).all())
        self.assertEqual(r["group"], "lab-only")

    def test_high_cost_flag_matches_the_class_list(self):
        r = self.eng.predict(self.img, "", "lab_final")
        self.assertEqual(r["high_cost"], self.eng.classes[r["pred_id"]]["high_cost"])

    def test_odd_notes_do_not_crash(self):
        for note in ("", " ", "x" * 5000, "pomme de terre: taches brunes sur les feuilles", "ñandú 葉の斑点 😀", "\n\t"):
            r = self.eng.predict(self.img, note, "lab_final")
            self.assertTrue(np.isfinite(r["confidence"]))

    def test_empty_note_works_with_a_fused_model(self):
        a = self.eng.predict(self.img, "tomato dark spots", "lab_single")
        b = self.eng.predict(self.img, "", "lab_single")                      # lab_single = d_fused (uses the note)
        self.assertEqual(len(a["top3"]), len(b["top3"]))

    def test_corrupt_weights_are_refused(self):
        t = Tmp()
        res, pv, out, _ = make_bundle(t.root)
        f = next((out / "models").glob("*.pt"))
        f.write_bytes(f.read_bytes() + b"x")
        with self.assertRaises(RuntimeError):
            Engine(out).predict(Image.open(pv / "tomato_late_blight/0.jpg"), "", "lab_final")

    def test_flip_tta_only_when_plan_says_so(self):
        entry = self.eng.models()["lab_final"]
        self.assertFalse(entry["tta_flip"])

    def test_missing_bundle_is_a_clear_error(self):
        with self.assertRaises(FileNotFoundError):
            Engine(self.t.root / "nope")


class FieldBundleTests(unittest.TestCase):
    def test_field_model_is_labelled_as_an_extension(self):
        t = Tmp()
        res, pv, out, b = make_bundle(t.root, with_field=True)
        e = b["models"]["field_adapted"]
        self.assertTrue(e["extension"])
        self.assertEqual(e["group"], "field-adapted")
        self.assertIn("extension", e["label"].lower())
        r = Engine(out).predict(Image.open(pv / "corn_rust/0.jpg"), "", "field_adapted")
        self.assertEqual(r["group"], "field-adapted")
        self.assertTrue(any("not compared" in p["note"] for p in b["parity"]))


if __name__ == "__main__":
    unittest.main()
