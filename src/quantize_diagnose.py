"""INT8 diagnosis and repair (Phase 4A). Training side: never imports shifted.py.

Everything follows the PRE-REGISTERED protocol in configs/quantize_fix.yaml. Rules that are enforced here:
  * every decision (which ladder level, which K) uses ID-VALIDATION data of seed 42 only. The ID-test and PlantDoc
    splits are never touched by a decision (the decision code builds a validation loader and nothing else);
  * the chosen setting is then applied UNCHANGED to seeds 123 and 456;
  * each ladder level is tried once, the ladder stops at the first level that meets the criteria, and the criteria are
    never loosened. If no level meets them the report says FAILED, with the diagnosis as the finding.

L0 diagnosis (seed 42, validation subsets only), written to results/efficiency/quantization_diagnosis.csv/.png:
  (a) text encoder + head INT8, trunk FP32      -> is the text/head path to blame?
  (b) trunk INT8, text + head FP32              -> is the trunk to blame?
  (c) cumulative output error after each trunk block (relative L2 and SNR in dB) on 256 validation images
  (d) keep ONE trunk block FP32 at a time       -> validation macro F1 on a fixed 1,000-image subset; the blocks whose
                                                    FP32 copy recovers the most F1 are the sensitive ones.
Ladder:  L1 = explicit histogram observers + per-channel weights + 2,048 calibration images (NB: PyTorch's fbgemm default
         already uses histogram observers and per-channel weights, so L1 differs from the Phase 3 recipe mainly by the
         calibration size);  L2 = L1 + the K most sensitive blocks kept in FP32 (smallest K that works);
         L3 = quantisation-aware fine-tuning, at most 2 epochs from the FP32 best.pt, MobileNetV3-small only.

Usage:  python -m src.quantize_diagnose [--sources ...] [--smoke] [--base cfg.yaml] [--previous-results DIR] [--diagnose-only]
Output: results/efficiency/quantization_diagnosis.csv/.png, quantize_fix_report.json, runs/q2_int8_<source>/seed_<n>/
"""
import argparse
import copy
import tempfile
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.ao.quantization import get_default_qat_qconfig_mapping
from torch.ao.quantization.quantize_fx import convert_fx, prepare_qat_fx

from .benchmark import cpu_latency
from .corruptions import load_corruption_config
from .data import LeafDataset, _loader, build_transforms, make_loaders, prepare_data
from .evaluate import load_checkpoint, predict
from .metrics import macro_f1
from .model import count_parameters
from .plan import BASE_PATH, PLAN_PATH, experiment_config, load_plan
from .quantize import (ARTIFACT, EFFICIENCY_PATH, Int8Model, QuantSpec, calibration_batches, finalize_run,
                       fp32_state_dict_bytes, load_efficiency, load_int8, make_int8, q_name, quantize_model,
                       quantize_trunk, set_backend)
from .text import TextSource
from .train import build_loss, train_one_epoch
from .utils import get_device, load_json, results_dir, runs_root, save_json, set_seed

FIX_PATH = "configs/quantize_fix.yaml"


def load_fix_config(path: str = FIX_PATH) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)["quantize_fix"]


# ----------------------------------------------------------------------------------------------
# Validation data for the decisions (ID VALIDATION only)
# ----------------------------------------------------------------------------------------------
def val_loader(bundle, cfg, seed: int = 0, subset: int = None, subset_seed: int = 0):
    """Loader over the ID-VALIDATION split (optionally a fixed random subset). The only data loader decisions may use."""
    df = bundle.splits["val"]
    if subset and subset < len(df):
        df = df.iloc[np.sort(np.random.RandomState(subset_seed).choice(len(df), subset, replace=False))]
    ds = LeafDataset(df, bundle.pv_root, build_transforms(cfg["data"]["image_size"], train=False),
                     TextSource(cfg["text"], bundle.mapping, train=False))
    return _loader(ds, cfg, shuffle=False, seed=seed)


def collect(loader):
    """All batches of a small loader as tensors (images, text ids, mask, labels), so many models reuse one decode."""
    b = [x for x in loader]
    return (torch.cat([x["image"] for x in b]), torch.cat([x["text_ids"] for x in b]),
            torch.cat([x["text_mask"] for x in b]), torch.cat([x["label"] for x in b]).numpy())


@torch.no_grad()
def logits_of(model, data, batch: int = 100):
    """Logits of any model object (FP32 MultimodalClassifier, Int8Net, scripted) on collected tensors."""
    model.eval()
    img, ids, mask, _ = data
    out = []
    for s in range(0, len(img), batch):
        o = model(img[s:s + batch], ids[s:s + batch], mask[s:s + batch])
        out.append((o[0] if isinstance(o, tuple) else o).float())
    return torch.cat(out)


def f1_of(model, data) -> float:
    return macro_f1(data[3], logits_of(model, data).argmax(1).numpy())


# ----------------------------------------------------------------------------------------------
# L0 diagnosis
# ----------------------------------------------------------------------------------------------
def trunk_blocks(trunk: nn.Module) -> list:
    """Top-level blocks of the trunk (children of its Sequential): MobileNet/EfficientNet stages, ResNet stem + layers."""
    return list(trunk.children())


def prefix_trunk(trunk: nn.Module, n_blocks: int) -> nn.Module:
    return nn.Sequential(*trunk_blocks(trunk)[:n_blocks])


@torch.no_grad()
def cumulative_block_error(fp32, calib, data256, backend: str) -> list:
    """(c) Quantise the trunk prefix ending at each block; error of its output vs the FP32 prefix on 256 val images."""
    img = data256[0]
    rows = []
    for i in range(1, len(trunk_blocks(fp32.features)) + 1):
        pre = prefix_trunk(fp32.features, i).eval()
        q, info = quantize_trunk(pre, calib, calib[0][:1], backend, QuantSpec("L0", "histogram", True, 512, ()))
        a = torch.cat([pre(img[s:s + 64]) for s in range(0, len(img), 64)])
        b = torch.cat([q(img[s:s + 64]) for s in range(0, len(img), 64)])
        err = (a - b).flatten(1).norm(dim=1) / a.flatten(1).norm(dim=1).clamp(min=1e-12)
        rel = float(err.mean())
        rows.append(dict(block=i - 1, block_type=type(trunk_blocks(fp32.features)[i - 1]).__name__, rel_l2=rel,
                         snr_db=float(-20 * np.log10(max(rel, 1e-12))), static_ptq=info["static_ptq"]))
    return rows


def diagnose(source: str, src_cfg, bundle, fix: dict, eff: dict, seed: int = 42, verbose=True) -> dict:
    """Run L0 for one source on seed `seed`. Returns {rows, ranking (most sensitive block first), fp32_subset_f1, ...}."""
    set_seed(seed)
    set_backend(fix["backend"])
    cpu = torch.device("cpu")
    d = fix["diagnosis"]
    fp32, ckpt = load_checkpoint(src_cfg, runs_root(src_cfg) / f"seed_{seed}" / "best.pt", bundle.num_classes, cpu)
    size = src_cfg["data"]["image_size"]
    calib, _ = calibration_batches(bundle, size, eff["quantize"]["calib_images"], fix["calib_seed"])
    data_sub = collect(val_loader(bundle, src_cfg, subset=d["block_sensitivity_images"], subset_seed=d["subset_seed"]))
    data256 = collect(val_loader(bundle, src_cfg, subset=d["layer_snr_images"], subset_seed=d["subset_seed"]))
    rows, base = [], dict(source=source, seed=seed)
    f1_fp32 = f1_of(fp32, data_sub)
    rows.append(dict(**base, test="reference", item="fp32", metric="val_macro_f1_subset", value=f1_fp32,
                     note=f"{len(data_sub[3])} validation images"))
    if d["text_head_only"]:                                                  # (a)
        m, _ = quantize_model(fp32, calib, calib[0][:1], fix["backend"], which=("text_head",), script=False)
        rows.append(dict(**base, test="a_text_head_only", item="text+head INT8, trunk FP32", metric="val_macro_f1_subset",
                         value=f1_of(m, data_sub), note="expect about FP32"))
    ref_spec = QuantSpec("L0", "histogram", True, eff["quantize"]["calib_images"], ())
    if d["trunk_only"]:                                                      # (b)
        m, _ = quantize_model(fp32, calib, calib[0][:1], fix["backend"], ref_spec, which=("trunk",), script=False)
        f1_trunk = f1_of(m, data_sub)
        rows.append(dict(**base, test="b_trunk_only", item="trunk INT8, text+head FP32", metric="val_macro_f1_subset",
                         value=f1_trunk, note=""))
    else:
        f1_trunk = float("nan")
    for r in cumulative_block_error(fp32, calib, data256, fix["backend"]):  # (c)
        rows.append(dict(**base, test="c_cumulative_error", item=f"block {r['block']} ({r['block_type']})",
                         metric="snr_db", value=r["snr_db"], note=f"rel_l2={r['rel_l2']:.4f}"))
    sens = []
    for b in range(len(trunk_blocks(fp32.features))):                        # (d)
        spec = QuantSpec("L0", "histogram", True, eff["quantize"]["calib_images"], (b,))
        m, _ = quantize_model(fp32, calib, calib[0][:1], fix["backend"], spec, which=("trunk",), script=False)
        f1 = f1_of(m, data_sub)
        sens.append((b, f1 - f1_trunk))
        rows.append(dict(**base, test="d_block_sensitivity", item=f"block {b} FP32 "
                         f"({type(trunk_blocks(fp32.features)[b]).__name__})", metric="val_macro_f1_subset", value=f1,
                         note=f"recovery vs all-INT8 trunk: {f1 - f1_trunk:+.4f}"))
    ranking = [b for b, _ in sorted(sens, key=lambda t: (-t[1], t[0]))]       # ties -> lower block index first
    if verbose:
        print(f"\n[diagnosis {source} seed {seed}] FP32 {f1_fp32:.4f} | trunk-only INT8 {f1_trunk:.4f}")
        print("blocks ranked by sensitivity (most F1 recovered when kept FP32):", ranking)
    return dict(rows=rows, ranking=ranking, fp32_subset_f1=f1_fp32, trunk_only_f1=f1_trunk)


def write_diagnosis(rows: list, out: Path):
    """CSV (replacing earlier rows of the same sources) and a two-panel plot."""
    df = pd.DataFrame(rows)
    f = out / "quantization_diagnosis.csv"
    if f.exists():
        old = pd.read_csv(f)
        df = pd.concat([old[~old["source"].isin(df["source"].unique())], df], ignore_index=True)
    df.to_csv(f, index=False)
    srcs = list(df["source"].unique())
    fig, ax = plt.subplots(len(srcs), 2, figsize=(13, 3.6 * len(srcs)), squeeze=False)
    for r, src in enumerate(srcs):
        d = df[df["source"] == src]
        c, s = d[d["test"] == "c_cumulative_error"], d[d["test"] == "d_block_sensitivity"]
        ax[r, 0].plot(range(len(c)), c["value"], "-o", color="#257de0")
        ax[r, 0].set_title(f"{src}: SNR of the trunk output after each block (dB, higher = better)", fontsize=9)
        ax[r, 0].set_xlabel("block")
        ref = d[d["test"] == "b_trunk_only"]["value"]
        ax[r, 1].bar(range(len(s)), s["value"], color="#f47230")
        if len(ref):
            ax[r, 1].axhline(float(ref.iloc[0]), color="#555", ls="--", lw=1, label="all blocks INT8 (trunk only)")
        ax[r, 1].axhline(float(d[d["test"] == "reference"]["value"].iloc[0]), color="#00b894", ls="--", lw=1,
                         label="FP32")
        ax[r, 1].set_title(f"{src}: val macro F1 when ONE block stays FP32", fontsize=9)
        ax[r, 1].set_xlabel("block kept FP32")
        ax[r, 1].legend(fontsize=7, frameon=False)
        for a in ax[r]:
            for side in ("top", "right"):
                a.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "quantization_diagnosis.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------
# Candidate evaluation (ID VALIDATION only) and the criteria
# ----------------------------------------------------------------------------------------------
def meets(res: dict, crit: dict) -> bool:
    """The seed-42 CHOICE criteria of the config: val F1 gap, smaller artifact, lower 1-thread latency."""
    return bool(res["val_gap"] <= crit["val_macro_f1_gap_max"]
                and (res["size_int8"] < res["size_fp32"] or not crit["smaller_size"])
                and (res["lat_int8"] < res["lat_fp32"] or not crit["lower_latency"]))


def evaluate_candidate(scripted, report, fp32, bundle, src_cfg, eff, fp32_val_f1: float, fp32_lat: float) -> dict:
    """Save to a temp file, reload, and measure val F1 (full validation set), size, and 1-thread latency vs the FP32 source."""
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / ARTIFACT
        scripted.save(str(path))
        int8 = load_int8(path)
        pred = predict(int8, val_loader(bundle, src_cfg), torch.device("cpu"))
        f1 = macro_f1(pred["labels"], pred["preds"])
        b = eff["benchmark"]
        lat = cpu_latency(int8, src_cfg["data"]["image_size"], src_cfg["text"], 1, b["repeats"], b["warmup"], b["runs"])["mean"]
        return dict(val_f1=f1, fp32_val_f1=fp32_val_f1, val_gap=fp32_val_f1 - f1, size_int8=path.stat().st_size,
                    size_fp32=fp32_state_dict_bytes(fp32), lat_int8=lat, lat_fp32=fp32_lat,
                    float_islands=report["trunk"].get("float_islands"))


# ----------------------------------------------------------------------------------------------
# L3: quantisation-aware fine-tuning (MobileNetV3-small only)
# ----------------------------------------------------------------------------------------------
def qat_int8(src_cfg, fp32, ckpt, bundle, seed: int, fix: dict, eff: dict):
    """Fine-tune the FP32 model with fake quantisation for <= `epochs_max` epochs on ID-TRAIN; keep the epoch with the
    best ID-VALIDATION macro F1 (of the converted INT8 model). Returns (scripted INT8, report)."""
    l3 = fix["ladder"]["L3"]
    set_seed(seed)
    set_backend(fix["backend"])
    device = get_device()
    model = copy.deepcopy(fp32).train()
    example = torch.randn(1, 3, src_cfg["data"]["image_size"], src_cfg["data"]["image_size"])
    model.features = prepare_qat_fx(model.features.cpu().train(), get_default_qat_qconfig_mapping(fix["backend"]),
                                    example_inputs=(example,))
    model = model.to(device)
    loaders = make_loaders(bundle, src_cfg, seed)
    criterion = build_loss(src_cfg, bundle.train_class_counts(), device)
    opt = torch.optim.AdamW(model.parameters(), lr=l3["lr"], weight_decay=src_cfg["train"]["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    calib, calib_hash = calibration_batches(bundle, src_cfg["data"]["image_size"], 8, fix["calib_seed"])   # only to size the example
    best, best_state, curve = -1.0, None, []
    for epoch in range(1, l3["epochs_max"] + 1):
        t0 = time.time()
        loss = train_one_epoch(model, loaders["train"], criterion, opt, scaler, device, use_amp=False)
        int8_eager = _convert_qat(model, src_cfg["data"]["image_size"])
        pred = predict(Int8Model(int8_eager), val_loader(bundle, src_cfg), torch.device("cpu"))
        f1 = macro_f1(pred["labels"], pred["preds"])                         # checkpoint choice: ID-val macro F1 only
        curve.append(dict(epoch=epoch, train_loss=loss, val_macro_f1=f1, seconds=time.time() - t0))
        print(f"  [QAT] epoch {epoch} train_loss {loss:.4f} INT8 val_macro_F1 {f1:.4f} ({time.time() - t0:.0f}s)")
        if f1 > best:
            best, best_state = f1, copy.deepcopy(int8_eager)
    scripted = torch.jit.script(best_state)
    report = dict(backend=fix["backend"], torch_version=torch.__version__, qat_curve=curve, qat_best_val_macro_f1=best,
                  trunk=dict(static_ptq=True, qat=True), parts={}, share_of_params_int8=None)
    return scripted, report


def _convert_qat(model, image_size: int):
    """Convert a QAT-prepared model (on any device) into an eager INT8 Int8Net on the CPU."""
    from torch.ao.quantization import quantize_dynamic
    from .quantize import Int8Net
    cpu_model = copy.deepcopy(model).cpu().eval()
    trunk_q = convert_fx(cpu_model.features)
    text_q = quantize_dynamic(cpu_model.text, {nn.Linear, nn.GRU}, dtype=torch.qint8)
    head_q = quantize_dynamic(cpu_model.classifier, {nn.Linear}, dtype=torch.qint8)
    return Int8Net(trunk_q, text_q, head_q).eval()


# ----------------------------------------------------------------------------------------------
# The ladder
# ----------------------------------------------------------------------------------------------
def run_ladder(source, src_cfg, bundle, fix, eff, ranking: list, seed: int = 42) -> dict:
    """Try L1, then L2 (K ascending), then L3 (if allowed). Stop at the first level meeting the choice criteria.
    Uses ID-VALIDATION data of `seed` only. Returns the decision log."""
    set_seed(seed)
    cpu = torch.device("cpu")
    fp32, ckpt = load_checkpoint(src_cfg, runs_root(src_cfg) / f"seed_{seed}" / "best.pt", bundle.num_classes, cpu)
    size = src_cfg["data"]["image_size"]
    b = eff["benchmark"]
    fp32_pred = predict(fp32, val_loader(bundle, src_cfg), cpu)                 # FP32 source on CPU, ID-VALIDATION
    fp32_val = macro_f1(fp32_pred["labels"], fp32_pred["preds"])
    fp32_lat = cpu_latency(fp32, size, src_cfg["text"], 1, b["repeats"], b["warmup"], b["runs"])["mean"]
    crit, lad = fix["choose_on_seed_42"], fix["ladder"]
    tried, chosen = [], None

    def calib_for(spec):
        c, _ = calibration_batches(bundle, size, spec["calib_images"], fix["calib_seed"])
        return c

    l1 = QuantSpec("L1", lad["L1"]["observer"], lad["L1"]["weights"] == "per_channel", lad["L1"]["calib_images"], ())
    specs = [("L1", l1)]
    for K in lad["L2"]["k_candidates"]:
        specs.append((f"L2(K={K})", QuantSpec("L2", l1["observer"], l1["per_channel"], l1["calib_images"], ranking[:K])))
    for name, spec in specs:
        if name.startswith("L2") and not ranking:
            break
        t0 = time.time()
        c = calib_for(spec)
        scripted, report = quantize_model(fp32, c, c[0][:1], fix["backend"], spec)
        res = evaluate_candidate(scripted, report, fp32, bundle, src_cfg, eff, fp32_val, fp32_lat)
        ok = meets(res, crit)
        tried.append(dict(level=name, spec=dict(spec), ok=ok, seconds=time.time() - t0, **res))
        print(f"  [{source}] {name}: val F1 {res['val_f1']:.4f} (FP32 {fp32_val:.4f}, gap {res['val_gap']:+.4f}) | "
              f"size x{res['size_int8'] / res['size_fp32']:.2f} | latency {res['lat_int8']:.1f} vs {res['lat_fp32']:.1f} ms -> "
              f"{'MEETS' if ok else 'does not meet'}")
        if ok:
            chosen = dict(level=spec["level"], spec=dict(spec), name=name)
            break
    if chosen is None and source in lad["L3"]["sources"]:
        t0 = time.time()
        scripted, report = qat_int8(src_cfg, fp32, ckpt, bundle, seed, fix, eff)
        res = evaluate_candidate(scripted, report, fp32, bundle, src_cfg, eff, fp32_val, fp32_lat)
        ok = meets(res, crit)
        tried.append(dict(level="L3", spec=dict(level="L3", qat_epochs_max=lad["L3"]["epochs_max"]), ok=ok,
                          seconds=time.time() - t0, **res))
        print(f"  [{source}] L3 (QAT): val F1 {res['val_f1']:.4f} gap {res['val_gap']:+.4f} -> {'MEETS' if ok else 'does not meet'}")
        if ok:
            chosen = dict(level="L3", spec=dict(level="L3"), name="L3")
    return dict(source=source, decision_seed=seed, tried=tried, chosen=chosen, fp32_val_f1=fp32_val, fp32_latency_ms=fp32_lat)


# ----------------------------------------------------------------------------------------------
# Apply to all seeds and judge with the full criteria
# ----------------------------------------------------------------------------------------------
def apply_and_judge(source, src_cfg, bundle, fix, eff, chosen: dict, corr_cfg: dict) -> dict:
    """Run the chosen setting UNCHANGED on every seed (q2_int8_<source>), then check the three-seed criteria."""
    seeds = [fix["decision_seed"]] + fix["apply_seeds"]
    spec = None if chosen["level"] == "L3" else QuantSpec(**chosen["spec"])
    for sd in seeds:
        set_seed(sd)
        if chosen["level"] == "L3":
            fp32, ckpt = load_checkpoint(src_cfg, runs_root(src_cfg) / f"seed_{sd}" / "best.pt", bundle.num_classes,
                                         torch.device("cpu"))
            scripted, report = qat_int8(src_cfg, fp32, ckpt, bundle, sd, fix, eff)
            report.update(source=source, source_config_hash=ckpt["config_hash"], level="L3", calib_images=0,
                          params_total_source=count_parameters(fp32)["total"], spec=chosen["spec"])
            spec = dict(level="L3", qat_epochs_max=fix["ladder"]["L3"]["epochs_max"])      # recorded in the INT8 config
        else:
            scripted, report, fp32, ckpt = make_int8(src_cfg, source, sd, bundle, eff, spec)
            report["level"] = chosen["level"]
        finalize_run(src_cfg, source, sd, bundle, eff, scripted, report, fp32, ckpt, "q2", spec, corr_cfg)
    return judge(src_cfg, source, seeds, fix)


def judge(cfg, source, seeds, fix) -> dict:
    """The FULL pre-registered success criteria over all seeds, from the saved metrics.json files."""
    s = fix["success"]
    rows = []
    for sd in seeds:
        m = load_json(runs_root(cfg, q_name(source, "q2")) / f"seed_{sd}" / "metrics.json")
        v = m["vs_fp32"]
        rows.append(dict(seed=sd, val_gap=v["fp32_cpu_id_val"]["macro_f1"] - m["id_val"]["macro_f1"],
                         size_ratio=v["size_ratio"], latency_ratio=v["latency_ratio"]))
    gaps = [r["val_gap"] for r in rows]
    checks = dict(mean_gap_ok=float(np.mean(gaps)) <= s["mean_val_macro_f1_gap_max"],
                  per_seed_gap_ok=max(gaps) <= s["per_seed_val_macro_f1_gap_max"],
                  smaller_ok=all(r["size_ratio"] < 1 for r in rows) or not s["smaller_size_than_fp32"],
                  faster_ok=float(np.mean([r["latency_ratio"] for r in rows])) < 1 or not s["lower_cpu_latency_than_fp32"])
    return dict(per_seed=rows, mean_gap=float(np.mean(gaps)), checks=checks, success=all(checks.values()))


def main():
    ap = argparse.ArgumentParser(description="Diagnose and repair the INT8 collapse (pre-registered protocol).")
    ap.add_argument("--fix", default=FIX_PATH)
    ap.add_argument("--efficiency", default=EFFICIENCY_PATH)
    ap.add_argument("--plan", default=PLAN_PATH)
    ap.add_argument("--base", default=BASE_PATH)
    ap.add_argument("--sources", nargs="*", help="override the source list (drop a1_image_text_full first if short of time)")
    ap.add_argument("--diagnose-only", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--previous-results", default=None)
    a = ap.parse_args()
    fix, eff, plan = load_fix_config(a.fix), load_efficiency(a.efficiency), load_plan(a.plan)
    corr = load_corruption_config()
    sources = a.sources or fix["sources"]
    cfg0 = experiment_config(a.base, plan, sources[0], a.smoke, a.previous_results, pretrained=False)
    out = results_dir(cfg0) / "efficiency"
    out.mkdir(exist_ok=True)
    bundle = prepare_data(cfg0, verbose=False)
    report_path = out / "quantize_fix_report.json"
    report = load_json(report_path) if report_path.exists() else {}
    t_start, all_rows = time.time(), []
    for i, source in enumerate(sources, 1):
        cfg = experiment_config(a.base, plan, source, a.smoke, a.previous_results, pretrained=False)
        gate = fix["conditional_sources"].get(source)
        if gate:                                                    # e.g. e1 only if the MobileNet repair worked
            g = report.get(gate, {})
            if not (g.get("chosen") and g.get("judgement", {}).get("success")):
                print(f"[skip] {source}: conditional on a successful {gate} repair (not available)")
                report[source] = dict(skipped=f"conditional on a successful {gate} repair")
                continue
            chosen = g["chosen"]
            print(f"[{source}] applying the {gate} recipe ({chosen['level']}) unchanged")
            judgement = apply_and_judge(source, cfg, bundle, fix, eff, chosen, corr)
            report[source] = dict(chosen=chosen, inherited_from=gate, judgement=judgement)
            continue
        t0 = time.time()
        diag = diagnose(source, cfg, bundle, fix, eff, fix["decision_seed"])
        all_rows += diag["rows"]
        write_diagnosis(diag["rows"], out)
        if a.diagnose_only:
            continue
        ladder = run_ladder(source, cfg, bundle, fix, eff, diag["ranking"], fix["decision_seed"])
        entry = dict(diagnosis_ranking=diag["ranking"], ladder=ladder, chosen=ladder["chosen"])
        if ladder["chosen"]:
            entry["judgement"] = apply_and_judge(source, cfg, bundle, fix, eff, ladder["chosen"], corr)
        else:
            entry["judgement"] = dict(success=False, note="no ladder level met the criteria: reported as FAILED")
        report[source] = entry
        save_json(report, report_path)
        print(f"[{i}/{len(sources)}] {source}: {'SUCCESS' if entry['judgement'].get('success') else 'FAILED'} "
              f"({(time.time() - t0) / 60:.1f} min, {(time.time() - t_start) / 60:.1f} min total)")
    save_json(report, report_path)
    print("\n=== INT8 repair summary ===")
    for s, e in report.items():
        j = e.get("judgement", {})
        print(f"{s}: " + (e.get("skipped") or f"level {e['chosen']['level'] if e.get('chosen') else 'none'}, "
                          f"success={j.get('success')}, mean val gap {j.get('mean_gap', float('nan')):+.4f}"))


if __name__ == "__main__":
    main()
