"""INT8 conversion: the saved artifact reloads in a FRESH process and reproduces its logits; calibration uses only
train images; unsupported designs are rejected loudly; the report says what was and was not quantised.

Tiny random-weight models at 64 px, so this runs on a CPU in seconds. Run: python -m unittest discover -s tests -v
"""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.model import build_model
from src.plan import BASE_PATH, experiment_config, load_plan
from src.quantize import (Int8Model, calibration_batches, comparison_table, load_int8, q_name, quantize_model,
                          quantized_config, load_efficiency)

ROOT = Path(__file__).resolve().parent.parent
PLAN = load_plan(str(ROOT / "configs" / "ablations.yaml"))
BASE = str(ROOT / BASE_PATH)


def tiny_model(exp: str, size=64):
    cfg = experiment_config(BASE, PLAN, exp, pretrained=False)
    cfg["data"]["image_size"] = size
    torch.manual_seed(0)
    return build_model(cfg, 6).eval(), cfg


def inputs(cfg, n=4, size=64):
    T, G, B = cfg["text"]["max_tokens"], cfg["text"]["max_ngrams"], cfg["text"]["buckets"]
    torch.manual_seed(1)
    ids, mask = torch.randint(1, B, (n, T, G)), torch.ones(n, T)
    ids[0, 10:], mask[0, 10:] = 0, 0                      # one shorter note, so packed-sequence handling is exercised
    return torch.randn(n, 3, size, size), ids, mask


class TestInt8(unittest.TestCase):
    def test_artifact_reloads_in_a_fresh_process_and_reproduces_logits(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            for exp in ("a4_mobilenet_v3_small", "a4_resnet18"):
                model, cfg = tiny_model(exp)
                x, ids, mask = inputs(cfg)
                calib = [torch.randn(8, 3, 64, 64) for _ in range(2)]
                scripted, report = quantize_model(model, calib, calib[0][:1])
                path = tmp / f"{exp}.pt"
                scripted.save(str(path))
                ref = Int8Model(scripted).eval()(x, ids, mask)[0].detach()
                torch.save(dict(x=x, ids=ids, mask=mask, ref=ref), tmp / f"{exp}_io.pt")
                # a NEW python process that imports only torch: no src, no training data, no calibration
                code = (f"import torch, sys\n"
                        f"io = torch.load(r'{tmp / (exp + '_io.pt')}')\n"
                        f"m = torch.jit.load(r'{path}').eval()\n"
                        f"out = m(io['x'], io['ids'], io['mask'])\n"
                        f"assert 'src' not in sys.modules\n"
                        f"print('MAXDIFF', float((out - io['ref']).abs().max()))")
                r = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertLess(float(r.stdout.split("MAXDIFF")[1]), 1e-5, exp)
                self.assertEqual(tuple(ref.shape), (4, 6))
        finally:
            shutil.rmtree(tmp)

    def test_int8_stays_close_to_fp32_on_the_same_inputs(self):
        model, cfg = tiny_model("a4_resnet18")
        x, ids, mask = inputs(cfg)
        calib = [x.repeat(2, 1, 1, 1)]
        scripted, _ = quantize_model(model, calib, calib[0][:1])
        with torch.no_grad():
            fp, q = model(x, ids, mask)[0], Int8Model(scripted)(x, ids, mask)[0]
        # loose bound: random weights and 8-bit rounding; the point is "same function, not garbage"
        self.assertLess(float((fp - q).abs().max()), 0.5 * float(fp.abs().max()) + 0.1)

    def test_report_says_what_was_and_was_not_quantised(self):
        model, cfg = tiny_model("a1_image_text_full")           # EfficientNet: SiLU/Sigmoid have no INT8 kernel
        calib = [torch.randn(8, 3, 64, 64)]
        _, rep = quantize_model(model, calib, calib[0][:1])
        self.assertTrue(rep["parts"]["image_trunk"]["int8"])
        self.assertFalse(rep["parts"]["text_embedding"]["int8"])        # stays FP32, and it says so
        self.assertTrue(rep["parts"]["text_gru"]["int8"] and rep["parts"]["fusion_head"]["int8"])
        self.assertGreater(rep["trunk"]["float_islands"], 0)           # the fallback is counted, not hidden
        self.assertAlmostEqual(sum(p["share_of_params"] for p in rep["parts"].values()), 1.0)
        json.dumps(rep)                                                 # must be serialisable into quantization.json

    def test_unsupported_designs_are_rejected_loudly(self):
        for exp in ("a0_image_only", "a2_late", "a2_cross_attention"):
            model, _ = tiny_model(exp)
            with self.assertRaises(NotImplementedError, msg=exp):
                quantize_model(model, [torch.randn(2, 3, 64, 64)], torch.randn(1, 3, 64, 64))

    def test_load_int8_helper_matches_in_process_model(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            model, cfg = tiny_model("a4_mobilenet_v3_small")
            x, ids, mask = inputs(cfg)
            scripted, _ = quantize_model(model, [torch.randn(8, 3, 64, 64)], torch.randn(1, 3, 64, 64))
            scripted.save(str(tmp / "m.pt"))
            a = Int8Model(scripted)(x, ids, mask)[0]
            b = load_int8(tmp / "m.pt")(x, ids, mask)[0]
            self.assertTrue(torch.equal(a, b))
        finally:
            shutil.rmtree(tmp)


class TestCalibration(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        rows = []
        for split, n in (("train", 20), ("val", 5), ("test", 5)):
            for i in range(n):
                p = f"{split}_{i}.png"
                Image.fromarray(np.random.RandomState(i).randint(0, 255, (40, 40, 3), dtype=np.uint8)).save(self.tmp / p)
                rows.append(dict(split=split, path=p, label=0, crop="c", condition="d"))
        df = pd.DataFrame(rows)
        self.bundle = SimpleNamespace(pv_root=self.tmp, splits={s: df[df.split == s].reset_index(drop=True)
                                                                for s in ("train", "val", "test")})

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_calibration_uses_train_images_only_and_is_deterministic(self):
        b1, h1 = calibration_batches(self.bundle, 32, n=8, seed=0, batch_size=4)
        b2, h2 = calibration_batches(self.bundle, 32, n=8, seed=0, batch_size=4)
        self.assertEqual(h1, h2)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(b1, b2)))
        self.assertEqual(sum(len(b) for b in b1), 8)
        _, h3 = calibration_batches(self.bundle, 32, n=8, seed=1, batch_size=4)
        self.assertNotEqual(h1, h3)
        # nothing outside the train split can be chosen: even asking for more than exists returns train images only
        b, _ = calibration_batches(self.bundle, 32, n=500, seed=0)
        self.assertEqual(sum(len(x) for x in b), 20)


class TestNamingAndComparison(unittest.TestCase):
    def test_int8_config_gets_its_own_name_and_hash(self):
        from src.utils import config_hash
        eff = load_efficiency(str(ROOT / "configs" / "efficiency.yaml"))
        src = experiment_config(BASE, PLAN, "a4_mobilenet_v3_small", pretrained=False)
        q = quantized_config(src, "a4_mobilenet_v3_small", eff)
        self.assertEqual(q["experiment_name"], q_name("a4_mobilenet_v3_small"))
        self.assertNotEqual(config_hash(q), config_hash(src))
        self.assertEqual(eff["quantize"]["calib_images"], 512)
        self.assertEqual(len(eff["quantize"]["sources"]), 4)

    def test_comparison_table_reads_saved_metrics_and_reports_mean_std(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            for s, d in ((1, -0.001), (2, -0.003)):
                r = tmp / "runs" / q_name("src") / f"seed_{s}"
                r.mkdir(parents=True)
                (r / "metrics.json").write_text(json.dumps(dict(vs_fp32=dict(
                    delta_macro_f1=d, delta_high_cost_macro_recall=0.0, delta_ece=0.001, size_ratio=0.3,
                    latency_ratio=0.5))))
            cfg = dict(paths=dict(results_dir=str(tmp), previous_results=None), experiment_name="x")
            tbl = comparison_table(cfg, ["src"], [1, 2]).set_index("seed")
            self.assertAlmostEqual(tbl.loc["mean", "delta_macro_f1"], -0.002)
            self.assertAlmostEqual(tbl.loc["std", "delta_macro_f1"], np.std([-0.001, -0.003], ddof=1))
        finally:
            shutil.rmtree(tmp)


if __name__ == "__main__":
    unittest.main()
