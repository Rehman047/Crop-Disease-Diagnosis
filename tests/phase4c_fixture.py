"""Shared fixture for the Phase 4C tests: fake data, a built field split (hash files in a temp folder) and fake init checkpoints."""
import tempfile
from pathlib import Path
from unittest import mock

import torch
import yaml

import src.field_data as field_data
import src.field_split as FS
from src.data import prepare_data
from src.model import build_model
from src.plan import PLAN_PATH, experiment_config, load_plan
from src.utils import load_config, results_dir, run_dir
from tests.make_fake_data import make


class Env:
    def __init__(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        pv, pdr = make(root / "fake", n_pv=24, n_pd=12)
        self.base = str(root / "base.yaml")
        Path(self.base).write_text(yaml.safe_dump({
            "extends": str(Path("configs/ablation_base.yaml").resolve()),
            "paths": {"plantvillage_root": str(pv), "plantdoc_root": str(pdr), "results_dir": str(root / "results")}}))
        self.plan = load_plan(PLAN_PATH)
        cfg = experiment_config(self.base, self.plan, "r1b_bgmix_image", True, None, pretrained=False)
        self.res = results_dir(cfg)
        self.bundle = prepare_data(cfg, verbose=False)
        self.sha, self.small = str(root / "field_split.sha1"), str(root / "small.txt")
        self.report = FS.build(self.base, self.res, True, self.sha, self.small)
        self.patch = mock.patch.object(field_data, "SHA_PATH", self.sha)
        self.patch.start()
        for src in ("r1b_bgmix_image", "r2_bgmix_fused"):                      # fake Phase 4A checkpoints (random weights)
            c = experiment_config(self.base, self.plan, src, True, None, pretrained=False)
            for seed in (42, 123, 456):
                torch.manual_seed(seed)
                m = build_model(c, self.bundle.num_classes)
                torch.save({"model_state": m.state_dict(), "class_names": self.bundle.class_names, "selected_on": "id_val_macro_f1"},
                           run_dir(c, seed) / "best.pt")

    def close(self):
        self.patch.stop()
        self.tmp.cleanup()
