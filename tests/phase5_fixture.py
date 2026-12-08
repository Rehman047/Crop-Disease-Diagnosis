"""A tiny fake results folder, fake frozen plans and a real (random-weight) demo bundle, for the Phase 5 tests. Not real results."""
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image

from app.engine import Engine
from src.data import build_transforms
from src.export_demo import build_bundle
from src.model import MultimodalClassifier
from src.text import TextSource, load_symptom_bank

CLASSES = [("tomato", "late blight"), ("potato", "early blight"), ("corn", "rust"), ("apple", "rust")]
HC = ["tomato___late blight", "potato___early blight", "corn___rust", "apple___rust"]
SIZE = 64
BASE = yaml.safe_load(open("configs/ablation_base.yaml"))


def run_cfg(modality: str) -> dict:
    return dict(model=dict(name="mobilenet_v3_small", pretrained=False, dropout=0.3, modality=modality, fusion="concat", fusion_hidden=32, attn_dim=32, attn_heads=2),
                text=dict(BASE["text"], bank_path="configs/symptom_bank.yaml", embed_dim=16, gru_hidden=8), data=dict(image_size=SIZE))


def make_results(root: Path, designs=("d_fused", "d_img"), seeds=(42,), extra_runs=()):
    """results/ with class_mapping, val/test splits (PlantVillage-style images), runs with random weights and saved ID-test logits made by the
    TRAINING-side path (LeafDataset-style transform + TextSource)."""
    res, pv = root / "results", root / "pv"
    rng = np.random.RandomState(0)
    rows = []
    for k, (crop, cond) in enumerate(CLASSES):
        for i in range(8):
            rel = f"{crop}_{cond.replace(' ', '_')}/{i}.jpg"
            (pv / Path(rel).parent).mkdir(parents=True, exist_ok=True)
            Image.fromarray((rng.rand(80, 80, 3) * 255).astype("uint8")).save(pv / rel)
            rows.append(dict(path=rel, label=k, class_name=f"{crop}___{cond}", crop=crop, condition=cond, split="val" if i < 4 else "test"))
    df = pd.DataFrame(rows)
    (res / "splits").mkdir(parents=True)
    df[df["split"] == "val"].to_csv(res / "splits" / "val.csv", index=False)
    df[df["split"] == "test"].to_csv(res / "splits" / "test.csv", index=False)
    pd.DataFrame([dict(class_id=k, class_name=f"{c}___{d}", crop=c, condition=d) for k, (c, d) in enumerate(CLASSES)]).to_csv(res / "class_mapping.csv", index=False)
    mapping, test = pd.read_csv(res / "class_mapping.csv"), pd.read_csv(res / "splits" / "test.csv")
    names = mapping["class_name"].tolist()
    for d in list(designs) + list(extra_runs):
        for s in seeds:
            torch.manual_seed(s + len(d))
            cfg = run_cfg("both" if "fused" in d else "image")
            m = MultimodalClassifier(len(CLASSES), cfg).eval()
            run = res / "runs" / d / f"seed_{s}"
            run.mkdir(parents=True)
            torch.save({"model_state": m.state_dict(), "class_names": names}, run / "best.pt")
            (run / "config_used.json").write_text(json.dumps(cfg))
            src, tf, L = TextSource(cfg["text"], mapping, train=False), build_transforms(SIZE, False), []
            for r in test.itertuples():
                ids, mask, _ = src(r.crop, r.condition, r.path)
                with torch.no_grad():
                    L.append(m(tf(Image.open(pv / r.path).convert("RGB"))[None], ids[None], mask[None])[0][0].numpy())
            np.savez_compressed(run / "logits_id_test.npz", logits=np.stack(L).astype(np.float32), labels=test["label"].to_numpy(), paths=np.asarray(test["path"].tolist()))
    return res, pv


def fake_plan() -> dict:
    members = ["d_fused", "d_img"]
    t = {f"{m}@42": 1.1 for m in members}
    fin = dict(name="ENS_T", base="ENS_T", kind="ensemble", int8=False, tta_flip=False, members=members, params_m=1.0, latency_ms=10.0, check_f1=0.9)
    single = dict(name="d_fused", base="d_fused", kind="single", int8=False, tta_flip=False, members=["d_fused"], params_m=0.5, latency_ms=5.0, check_f1=0.9)
    taus = {f"{n}#0#max_softmax": dict(tau=0.5, rule="accuracy_target") for n in ("ENS_T", "d_fused")}
    taus["ENS_T#0#member_disagreement"] = dict(tau=-0.2, rule="accuracy_target")
    return dict(frozen_plan=dict(version="test", final=fin, alternatives=dict(best_fp32_single=single, best_int8=None, best_fp32=fin),
                                 ensemble_definitions=dict(ENS_T=dict(for_seeds=[42], members=["d_fused@s", "d_img@s"])),
                                 temperatures=t, high_cost_bias_b={"ENS_T#0": 1.0, "d_fused#0": 0.5}, thresholds_tau=taus,
                                 hashes=dict(final_design_json="x", calibration_split="x")))


def fake_field_plan() -> dict:
    return dict(frozen_field_plan=dict(version="test", final_design=dict(name="ens3", kind="ens3", tta_flip=False, members=[dict(experiment="fa_x", seed=42)]),
                                       temperatures={"fa_x@42": 1.2}, operating_point=[dict(replicate=0, b=0.5, taus=dict(max_softmax=dict(tau=0.4, rule="r")))]))


def make_bundle(root: Path, with_field: bool = False):
    res, pv = make_results(root, extra_runs=("fa_x",) if with_field else ())
    for e in ("fa_x",) if with_field else ():
        (res / "runs" / e / "seed_42" / "logits_id_test.npz").unlink()          # field runs have no saved ID-test logits
    out = root / "bundle"
    import os
    cwd = os.getcwd()
    bundle = build_bundle(res, out, fake_plan(), fake_field_plan() if with_field else None, pv)
    return res, pv, out, bundle


class Tmp:
    def __init__(self):
        self.t = tempfile.TemporaryDirectory()
        self.root = Path(self.t.name)
