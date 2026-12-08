"""A tiny fake results/ folder with the REAL file schemas (one seed), for the model-card, traceability and figure tests. Values are made up."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

from src.freeze import hash_text
from tests.phase5_fixture import fake_plan

FINAL, MEMBERS, REFS = "ENS_T", ["d_fused", "d_img"], ["a0_image_only", "a1_image_text_full", "r2_bgmix_fused"]
ALL = MEMBERS + REFS
rng = np.random.RandomState(5)


def v(lo=0.6, hi=0.99):
    return round(float(rng.uniform(lo, hi)), 5)


def w(res, rel, df):
    p = Path(res) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)


def wj(res, rel, obj):
    p = Path(res) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj))


def make_fake_results(root: Path, with_field: bool = False, log_repeats: int = 0) -> Path:
    res = root / "results"
    wj(res, "splits/meta.json", dict(split_seed=42, ratios=dict(train=0.7, val=0.15, test=0.15), n_images=1234, classes=["a", "b"]))
    for s, n in (("train", 70), ("val", 15), ("test", 17)):
        w(res, f"splits/{s}.csv", pd.DataFrame(dict(path=[f"x{i}" for i in range(n)])))
    wj(res, "duplicate_report.json", dict(n_images=1234, n_groups=321, n_images_in_duplicate_groups=987, largest_group=7, phash_max_distance=4))
    w(res, "class_dropped.csv", pd.DataFrame(dict(side=["plantvillage_only"] * 3, folder=list("abc"))))
    w(res, "class_mapping.csv", pd.DataFrame(dict(class_id=range(28), class_name=[f"c{i}" for i in range(28)])))
    for d in ALL:
        wj(res, f"runs/{d}/seed_42/metrics.json", dict(id_test=dict(macro_f1=v(), high_cost_macro_recall=v(), ece=v(0.01, 0.2)), val_distorted=dict(macro_f1=v(0.3, 0.9)), shifted_test=dict(macro_f1=0.1234)))
        c = pd.DataFrame(dict(design=d, seed=42, set=["id_test", "val_distorted", "val_hard"] * 2, half=["all", "check", "check"] * 2, when=["before"] * 3 + ["after"] * 3,
                              ece=[v(0.05, 0.3)] * 3 + [v(0.0, 0.04)] * 3, T=[1.0] * 3 + [v(1, 2)] * 3))
        w(res, f"calibration/_{d}.csv", c)
    cal = pd.concat([pd.read_csv(f) for f in sorted((res / "calibration").glob("_*.csv"))])
    for f in (res / "calibration").glob("_*.csv"):
        f.unlink()
    cal.to_csv(res / "calibration" / "calibration_metrics.csv", index=False)
    wj(res, "calibration/temperatures.json", {f"{d}@42": v(0.8, 1.6) for d in ALL})
    hc = pd.DataFrame([dict(candidate=FINAL, replicate=0, set=s, adjust=f"b={b}", b=b, n=10, high_cost_recall=v(), macro_f1=v(), false_alarm_rate=v(0, 0.1)) for s in ("id_test", "val_distorted", "val_hard") for b in (0.0, 1.0)])
    w(res, "hc_adjust/hc_adjust_report.csv", hc)
    wj(res, "hc_adjust/b.json", {f"{FINAL}#0": 1.0})
    w(res, "selective/selective_metrics.csv", pd.DataFrame([dict(candidate=FINAL, replicate=0, score="max_softmax", set=s, n=10, coverage=v(0.6, 0.99), selective_accuracy=v(), strict_macro_recall=v(),
                                                               strict_high_cost_recall=v(), silent_miss_rate_high_cost=v(0, 0.1), tau=v(0.1, 0.9), ece_all=v(0.005, 0.2)) for s in ("id_test", "val_distorted", "val_hard")]))
    w(res, "selective/risk_coverage.csv", pd.DataFrame(dict(candidate=FINAL, replicate=0, set="id_test", coverage=np.linspace(0.1, 1, 8), risk=np.linspace(0.0, 0.1, 8))))
    st = pd.DataFrame([dict(family=f, severity=s, design=d, seed=42, status=stt, macro_f1_after=v(0.2, 0.99)) for f in ("blur", "noise") for s in (1, 3, 5) for d in ALL[:2] for stt in ("seen", "held-out")])
    w(res, "stress/image_stress.csv", st)
    w(res, "stress/image_stress_seen_vs_heldout.csv", pd.DataFrame([dict(design=d, status=stt, severity=s, macro_f1_after=v(0.2, 0.99)) for d in ALL[:2] for stt in ("seen", "held-out") for s in (1, 5)]))
    w(res, "stress/text_stress.csv", pd.DataFrame(dict(condition=["empty"], severity=1, design="d_fused", seed=42, accuracy_after=[0.9])))
    w(res, "stress/clean_subsample.csv", pd.DataFrame(dict(design=["d_fused"], seed=42, accuracy_after=[0.905])))
    w(res, "shortcut/shortcut.csv", pd.DataFrame([dict(condition=c, design=d, seed=42, macro_f1_after=v()) for c in ("clean", "grayscale", "background_removed") for d in ALL[:2]]))
    w(res, "ood/ood_metrics.csv", pd.DataFrame([dict(design=d, seed=42, set=s, score=sc, auroc=v(0.4, 0.99)) for d in ALL[:2] for s in ("near_ood", "far_ood") for sc in ("max_softmax", "energy")]))
    w(res, "efficiency/benchmark.csv", pd.DataFrame([dict(design=d, size_mb=v(5, 20), params_m=v(1, 5), cpu_ms_t1_mean=v(10, 60)) for d in MEMBERS]))
    wj(res, "efficiency/benchmark_env.json", dict(environment=dict(cpu_model="Test CPU", torch_version="2.15.0+cpu")))
    w(res, "efficiency/pareto_table.csv", pd.DataFrame(dict(design=ALL, f1_mean=[v() for _ in ALL], cpu_ms=[v(10, 80) for _ in ALL], is_on_front=[True, False, True, False, False], distorted_val_f1_mean=[v() for _ in ALL])))
    wj(res, "failures/failure_cases.json", [dict(case=i, source_set="id_test", true=f"t{i}", predicted=f"p{i}", confidence=v(0.7, 0.99), hypothesis="the background drives the mistake", hypothesis_supported=i % 2 == 0, proposed_fix="x") for i in range(6)])
    for g in ("A1", "A2", "A3", "A4", "A5a"):
        w(res, f"ablation_{g}.csv", pd.DataFrame([dict(variant=f"{g}_v", n_seeds=1, id_macro_f1_mean=v(), id_macro_f1_std=0.0, id_high_cost_recall_mean=v(), id_high_cost_recall_std=0.0, id_ece_mean=v(0, 0.1), id_ece_std=0.0)]))
    pairs = [("a0_image_only", "42"), ("a1_image_text_full", "42")] + [("a0_image_only", "42")] * log_repeats
    w(res, "shifted_access_log.csv", pd.DataFrame(dict(timestamp="t", checkpoint="c", seed=[p[1] for p in pairs], experiment=[p[0] for p in pairs], config_hash="h", n_images=5, git_commit="g", reason="r")))
    for d in ("d_fused",):
        z = np.random.RandomState(1)
        run = res / "runs" / d / "seed_42"
        np.savez_compressed(run / "logits_val_distorted.npz", logits=z.randn(40, 4).astype("float32"), labels=z.randint(0, 4, 40), paths=np.asarray([str(i) for i in range(40)]))
    (res / "explain").mkdir(exist_ok=True)
    Image.new("RGB", (200, 100), "white").save(res / "explain" / "gradcam_grid_x.png")
    if with_field:
        w(res, "field_report/targets.csv", pd.DataFrame([dict(name=FINAL, n_replicates=1, shifted_macro_f1=0.4321, high_cost_recall=0.5432, ece=0.2345)]))
        w(res, "field_report/targets_extension.csv", pd.DataFrame([dict(group="field-adapted", name="field-adapted: ens3", n_replicates=1, macro_f1=0.7654, high_cost_recall=0.9123, ece=0.0456)]))
    return res


def write_frozen(root: Path) -> tuple:
    f, h = root / "frozen.yaml", root / "frozen.sha1"
    text = yaml.safe_dump(dict(frozen_plan=fake_plan()["frozen_plan"]), sort_keys=True)
    f.write_text(text)
    h.write_text(hash_text(text) + "\n")
    return str(f), str(h)
