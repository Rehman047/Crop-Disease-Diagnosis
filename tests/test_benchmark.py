"""Benchmark: timing never mutates a model, the thread setting is restored, and the design list matches the
pre-registered operating-point list. Run: python -m unittest discover -s tests -v
"""
import copy
import unittest
from pathlib import Path

import torch
import yaml

from src.benchmark import cpu_latency, design_list, environment
from src.model import build_model
from src.plan import BASE_PATH, experiment_config, load_plan
from src.quantize import load_efficiency

ROOT = Path(__file__).resolve().parent.parent
PLAN = load_plan(str(ROOT / "configs" / "ablations.yaml"))


class TestBenchmark(unittest.TestCase):
    def test_timing_does_not_change_the_model_or_the_thread_setting(self):
        cfg = experiment_config(str(ROOT / BASE_PATH), PLAN, "a4_mobilenet_v3_small", pretrained=False)
        model = build_model(cfg, 6).eval()
        before = copy.deepcopy(model.state_dict())
        threads = torch.get_num_threads()
        r = cpu_latency(model, 64, cfg["text"], threads=1, repeats=2, warmup=1, runs=2)
        self.assertGreater(r["mean"], 0)
        self.assertFalse(model.training)                                   # still in eval mode
        self.assertEqual(torch.get_num_threads(), threads)                 # thread count restored
        self.assertTrue(all(torch.equal(before[k], v) for k, v in model.state_dict().items()))
        model.train()                                                      # a model left in train mode stays so
        cpu_latency(model, 64, cfg["text"], threads=1, repeats=1, warmup=1, runs=1)
        self.assertTrue(model.training)

    def test_design_list_matches_the_pre_registered_operating_point_designs(self):
        eff = load_efficiency(str(ROOT / "configs" / "efficiency.yaml"))
        names = [d["name"] for d in design_list(PLAN, eff)]
        v1 = yaml.safe_load(open(ROOT / "configs" / "operating_point.yaml"))["operating_point"]["designs"]
        v2 = yaml.safe_load(open(ROOT / "configs" / "operating_point_v2.yaml"))["operating_point_v2"]["designs"]
        self.assertEqual(len(v1), 15)
        self.assertEqual([n for n in names if n in v1], v1)                # v1: the Phase 3 designs, same order, unchanged
        self.assertEqual(names, v2)                                        # v2: every design, in its pre-registered order
        self.assertEqual(len(names), 21)

    def test_environment_block_has_the_required_fields(self):
        env = environment()
        for k in ("cpu_model", "logical_cores", "torch_version", "quant_backend", "gpu", "date", "session_id"):
            self.assertIn(k, env)


if __name__ == "__main__":
    unittest.main()
