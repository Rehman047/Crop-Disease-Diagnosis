"""INT8 post-training quantisation (Phase 3). Training side: never imports shifted.py.

Recipe (PyTorch `torch.ao.quantization`, no new dependency):
  image trunk      static PTQ through FX graph mode. Activation ranges come from CALIBRATION images: `calib_images`
                   ID-TRAIN images (eval transforms, fixed seed). Never val, test or PlantDoc.
  text GRU, fusion dynamic INT8 for nn.Linear and nn.GRU (weights int8, activations quantised on the fly), so these
  head              parts need no calibration data.
  text embedding   stays FP32. It is a table lookup (no multiply-accumulate to speed up) and keeping it exact means the
                   hashed n-gram vectors are not perturbed. It is the part of the model this recipe does NOT quantise.

Unsupported parts fall back as narrowly as possible and are written to quantization.json, never hidden:
  * an operator without an INT8 kernel (EfficientNet's SiLU and Sigmoid) stays FP32 inside a "float island": the tensor is
    dequantised before it and quantised again after it. Each island costs time, so the number of islands is recorded.
  * if the whole trunk cannot be converted, the trunk stays FP32 and the error text is recorded.

The result is saved as TorchScript, so it loads in a fresh process WITHOUT the model code, retraining or
re-calibration (tests/test_quantize.py loads it in a separate process and compares logits).

Usage:  python -m src.quantize [--sources ...] [--seeds ...] [--smoke] [--base cfg.yaml] [--previous-results DIR]
Each output run lives in results/runs/q1_int8_<source>/seed_<n>/ (metrics.json with val_macro_f1, per-class CSVs ...).
"""
import argparse
import copy
import hashlib
import io
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.ao.quantization import (HistogramObserver, MinMaxObserver, QConfig, default_per_channel_weight_observer,
                                   default_weight_observer, get_default_qconfig_mapping, quantize_dynamic)
from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx
from torch.utils.data import DataLoader

from .data import LeafDataset, build_transforms, prepare_data, make_loaders
from .evaluate import _ms, full_metrics, load_checkpoint, predict
from .metrics import resolve_high_cost
from .model import count_parameters, measure_latency
from .plan import BASE_PATH, PLAN_PATH, experiment_config, load_plan
from .utils import config_hash, load_json, merge_into_json, results_dir, run_dir, runs_root, save_json, set_seed

EFFICIENCY_PATH = "configs/efficiency.yaml"
ARTIFACT = "int8_model.pt"


def load_efficiency(path: str = EFFICIENCY_PATH) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def q_name(source: str, prefix: str = "q1") -> str:
    """q1_int8_<source> = Phase 3 recipe (kept as the documented failure); q2_int8_<source> = Phase 4A repair."""
    return f"{prefix}_int8_{source}"


class QuantSpec(dict):
    """How the image trunk is quantised (Phase 4A repair ladder). A plain dict, so it is saved as-is in the config.

    observer     "histogram" | "minmax"  how activation ranges are found from the calibration images
    per_channel  True = one weight scale per output channel (more accurate for depthwise convolutions)
    calib_images number of ID-train images used for calibration
    fp32_blocks  trunk blocks (indices of the trunk Sequential) that stay FP32 (L2)
    level        name of the ladder level, written to quantization.json
    """

    def __init__(self, level="L0", observer="histogram", per_channel=True, calib_images=512, fp32_blocks=()):
        super().__init__(level=level, observer=observer, per_channel=per_channel, calib_images=calib_images,
                         fp32_blocks=list(fp32_blocks))


def make_qconfig_mapping(backend: str, spec: QuantSpec = None):
    """QConfigMapping for the trunk. None = the Phase 3 default. With a spec: explicit observers and FP32 blocks.

    Start from the backend default (it carries special rules, for example fixed ranges for sigmoid-like operators) and
    only replace the global activation/weight observers. NOTE: the fbgemm default already uses a histogram observer and
    per-channel weights, so L1 differs from the Phase 3 recipe mainly by the calibration size.
    """
    qm = get_default_qconfig_mapping(backend)
    if spec is None:
        return qm
    act = (HistogramObserver.with_args(reduce_range=True) if spec["observer"] == "histogram"
           else MinMaxObserver.with_args(dtype=torch.quint8, reduce_range=True))
    wt = default_per_channel_weight_observer if spec["per_channel"] else default_weight_observer
    qm.set_global(QConfig(activation=act, weight=wt))
    for b in spec["fp32_blocks"]:                    # qconfig None = leave this block (and its children) in FP32
        qm.set_module_name(str(b), None)
    return qm


# ----------------------------------------------------------------------------------------------
# The INT8 model
# ----------------------------------------------------------------------------------------------
class Int8Net(nn.Module):
    """Image + text, concat fusion, built from already-quantised parts. This is the module that gets scripted.

    Only the concat design is supported, because all four INT8 sources (a1_image_text_full, a4_*, e1_*) are
    image + text with concat fusion. Late/cross-attention are rejected loudly rather than quantised wrongly.
    """

    def __init__(self, features, text, classifier):
        super().__init__()
        self.features, self.text, self.classifier = features, text, classifier
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, images, text_ids, text_mask):
        img = torch.flatten(self.pool(self.features(images)), 1)     # trunk output is already de-quantised to float
        txt = self.text(text_ids, text_mask)
        return self.classifier(torch.cat([img, txt], 1))             # dropout is a no-op in eval, so it is omitted


class Int8Model(nn.Module):
    """Thin Python shell around the scripted network, so it can be used wherever an FP32 model is used.

    It has the same call signature as MultimodalClassifier (`model(images, ids, mask, return_extras=False)` returning
    (logits, features)), the `has_text` flag measure_latency reads, and it deep-copies like a normal module.
    """

    def __init__(self, scripted):
        super().__init__()
        self.net = scripted
        self.has_image = self.has_text = True
        self.modality, self.fusion = "both", "concat"

    def forward(self, images, text_ids=None, text_mask=None, return_extras=False):
        logits = self.net(images, text_ids, text_mask)
        return (logits, None, {}) if return_extras else (logits, None)


def load_int8(path) -> Int8Model:
    """Load a saved INT8 artifact. Needs nothing but torch: no retraining, no calibration data, no model code."""
    return Int8Model(torch.jit.load(str(path), map_location="cpu")).eval()


# ----------------------------------------------------------------------------------------------
# Calibration data
# ----------------------------------------------------------------------------------------------
def calibration_batches(bundle, image_size: int, n: int, seed: int, batch_size: int = 32):
    """(list of image batches, sha1 of the chosen file list). ID TRAIN split only, eval transforms, fixed seed.

    WHY train: the calibration images decide the INT8 activation ranges, which is a fitted quantity. Fitting on val
    or test would leak them into the numbers we report; PlantDoc must never be touched. Eval transforms (not the
    random augmentation) so the ranges match what the model sees at test time.
    """
    train = bundle.splits["train"]
    idx = np.sort(np.random.RandomState(seed).choice(len(train), size=min(n, len(train)), replace=False))
    sub = train.iloc[idx]
    ds = LeafDataset(sub, bundle.pv_root, build_transforms(image_size, train=False), text=None)
    batches = [b["image"] for b in DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)]
    return batches, hashlib.sha1("|".join(sub["path"]).encode()).hexdigest()[:10]


# ----------------------------------------------------------------------------------------------
# Quantisation of the parts
# ----------------------------------------------------------------------------------------------
def set_backend(name: str) -> None:
    if name not in torch.backends.quantized.supported_engines:
        raise RuntimeError(f"Quantisation backend {name!r} is not available here "
                           f"(available: {torch.backends.quantized.supported_engines}).")
    torch.backends.quantized.engine = name


def trunk_report(q_trunk: nn.Module) -> dict:
    """What actually became INT8 inside the converted trunk, read from its graph (not assumed)."""
    n_quant_modules, n_dequant, n_quantize, floats = 0, 0, 0, Counter()
    for n in q_trunk.graph.nodes:
        if n.op == "call_module":
            mod = q_trunk.get_submodule(n.target)
            if "quantized" in type(mod).__module__:
                n_quant_modules += 1
            else:
                floats[type(mod).__name__] += 1
        elif n.op == "call_function" and getattr(n.target, "__name__", "") == "quantize_per_tensor":
            n_quantize += 1
        elif n.op == "call_method" and n.target == "dequantize":
            n_dequant += 1
    return dict(static_ptq=True, quantized_modules=n_quant_modules, quantize_ops=n_quantize,
                dequantize_ops=n_dequant,
                # one dequantize is the normal output; each extra one ends a float island
                float_islands=max(n_dequant - 1, 0),
                # modules still typed as FP32 classes. Pooling / hard-sigmoid can still act on INT8 tensors; the
                # float_islands count above is the reliable number of real FP32 detours.
                float_typed_modules=dict(floats))


def quantize_trunk(trunk: nn.Module, calib: list, example: torch.Tensor, backend: str, spec: QuantSpec = None):
    """Static PTQ of the image trunk. Returns (module, report). On failure the trunk stays FP32 (reported)."""
    try:
        float_trunk = copy.deepcopy(trunk).cpu().eval()
        prepared = prepare_fx(float_trunk, make_qconfig_mapping(backend, spec), example_inputs=(example,))
        with torch.no_grad():
            for batch in calib:                       # observers record activation ranges; no weights change
                prepared(batch)
        q = convert_fx(prepared)
        return q, trunk_report(q)
    except Exception as e:                            # narrowest fallback: keep this one part FP32, say so loudly
        print(f"[WARNING] static INT8 conversion of the image trunk FAILED ({type(e).__name__}: {e}). "
              "The trunk stays FP32 and this is recorded in quantization.json.")
        return copy.deepcopy(trunk).cpu().eval(), dict(static_ptq=False, error=f"{type(e).__name__}: {e}"[:500])


def quantize_model(fp32: nn.Module, calib: list, example: torch.Tensor, backend: str = "fbgemm",
                   spec: QuantSpec = None, which: tuple = ("trunk", "text_head"), script: bool = True):
    """FP32 MultimodalClassifier -> (INT8 module, report dict). Scripted (saveable) unless script=False.

    `which` chooses what becomes INT8 (the diagnosis quantises the trunk alone, or the text encoder + head alone)."""
    if not (getattr(fp32, "has_image", False) and getattr(fp32, "has_text", False) and fp32.fusion == "concat"):
        raise NotImplementedError("INT8 conversion is implemented for image + text models with concat fusion only "
                                  "(every planned INT8 source is one).")
    set_backend(backend)
    fp32 = copy.deepcopy(fp32).cpu().eval()
    if "trunk" in which:
        trunk_q, trunk_info = quantize_trunk(fp32.features, calib, example, backend, spec)
    else:
        trunk_q, trunk_info = copy.deepcopy(fp32.features), dict(static_ptq=False, note="trunk not requested")
    if "text_head" in which:
        # Dynamic INT8 for Linear and GRU. The embedding is left out of the spec on purpose (see module docstring).
        text_q = quantize_dynamic(copy.deepcopy(fp32.text), {nn.Linear, nn.GRU}, dtype=torch.qint8)
        head_q = quantize_dynamic(copy.deepcopy(fp32.classifier), {nn.Linear}, dtype=torch.qint8)
    else:
        text_q, head_q = copy.deepcopy(fp32.text), copy.deepcopy(fp32.classifier)
    scripted = Int8Net(trunk_q, text_q, head_q).eval()
    if script:
        scripted = torch.jit.script(scripted)

    # Share of parameters and FP32 bytes in each part, and whether that part is INT8 in the artifact.
    counts = count_parameters(fp32)["breakdown"]
    embed = sum(p.numel() for p in fp32.text.embed.parameters())
    parts = {"image_trunk": dict(params=counts.get("features", 0), int8=trunk_info["static_ptq"], how="static PTQ (FX)"),
             "text_embedding": dict(params=embed, int8=False, how="kept FP32"),
             "text_gru": dict(params=counts.get("text", 0) - embed, int8="text_head" in which, how="dynamic INT8"),
             "fusion_head": dict(params=counts.get("classifier", 0), int8="text_head" in which, how="dynamic INT8")}
    total = sum(p["params"] for p in parts.values())
    for p in parts.values():
        p["fp32_bytes"], p["share_of_params"] = 4 * p["params"], p["params"] / total
    report = dict(backend=backend, torch_version=torch.__version__, parts=parts, trunk=trunk_info,
                  share_of_params_int8=sum(p["params"] for p in parts.values() if p["int8"]) / total,
                  share_of_fp32_bytes_int8=sum(p["fp32_bytes"] for p in parts.values() if p["int8"]) / (4 * total),
                  params_total_source=total)
    return scripted, report


def fp32_state_dict_bytes(model: nn.Module) -> int:
    """On-disk size of the FP32 weights alone (state dict, no optimiser or metadata)."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes


# ----------------------------------------------------------------------------------------------
# One run (source experiment, seed)
# ----------------------------------------------------------------------------------------------
def quantized_config(src_cfg: dict, source: str, eff: dict, prefix: str = "q1", spec: dict = None) -> dict:
    """Config of the INT8 design: the source config, a new name, and the settings that define the conversion.
    The new block changes the hash, so an INT8 model can never be mistaken for its FP32 source or for another recipe."""
    cfg = copy.deepcopy(src_cfg)
    cfg["experiment_name"] = q_name(source, prefix)
    q = eff["quantize"]
    cfg["quantize"] = dict(source=source, backend=q["backend"], calib_images=q["calib_images"],
                           calib_seed=q["calib_seed"], scheme="static PTQ trunk + dynamic INT8 Linear/GRU")
    if spec is not None:                              # Phase 4A repair: the ladder level and its exact settings
        cfg["quantize"].update(spec=dict(spec))
        if "calib_images" in spec:
            cfg["quantize"]["calib_images"] = spec["calib_images"]
    return cfg


def _is_done(cfg, seed) -> bool:
    f = run_dir(cfg, seed) / "metrics.json"
    return f.exists() and "id_test" in load_json(f)


def save_logits(pred: dict, paths, out_dir, tag: str) -> None:
    """Raw logits + labels + file paths of one evaluation, for later calibration / rejection work that must not re-score data."""
    np.savez_compressed(Path(out_dir) / f"logits_{tag}.npz", logits=pred["logits"], labels=pred["labels"],
                        paths=np.asarray(list(paths)))


def make_int8(src_cfg: dict, source: str, seed: int, bundle, eff: dict, spec: QuantSpec = None, fp32=None, ckpt=None):
    """FP32 source checkpoint -> (scripted INT8 module, report, fp32 model, checkpoint). Calibration: ID-train only."""
    cpu = torch.device("cpu")
    ckpt_path = runs_root(src_cfg) / f"seed_{seed}" / "best.pt"
    if fp32 is None:
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Source checkpoint missing: {ckpt_path}. Restore the checkpoints first.")
        fp32, ckpt = load_checkpoint(src_cfg, ckpt_path, bundle.num_classes, cpu)
    q = eff["quantize"]
    n_calib = spec["calib_images"] if spec else q["calib_images"]
    calib, calib_hash = calibration_batches(bundle, src_cfg["data"]["image_size"], n_calib, q["calib_seed"])
    t0 = time.time()
    scripted, report = quantize_model(fp32, calib, calib[0][:1], q["backend"], spec)
    report.update(source=source, source_config_hash=ckpt["config_hash"], source_checkpoint=str(ckpt_path),
                  calib_images=sum(len(b) for b in calib), calib_seed=q["calib_seed"], calib_paths_sha1=calib_hash,
                  calib_split="train", conversion_seconds=time.time() - t0, spec=dict(spec) if spec else None)
    return scripted, report, fp32, ckpt


def finalize_run(src_cfg: dict, source: str, seed: int, bundle, eff: dict, scripted, report: dict, fp32, ckpt,
                 prefix: str = "q1", spec: QuantSpec = None, corr_cfg: dict = None) -> dict:
    """Save the INT8 artifact, evaluate it on ID val and test (+ distorted val), compare with the FP32 source on CPU.

    Writes the standard run layout under results/runs/<prefix>_int8_<source>/seed_<n>/. Logits of every evaluation are saved."""
    cpu = torch.device("cpu")
    cfg = quantized_config(src_cfg, source, eff, prefix, spec)
    out = run_dir(cfg, seed)
    size = src_cfg["data"]["image_size"]
    q = eff["quantize"]
    scripted.save(str(out / ARTIFACT))
    int8 = load_int8(out / ARTIFACT)                 # evaluate the SAVED artifact, not the in-memory object
    save_json({**cfg, "_seed": seed, "_config_hash": config_hash(cfg), "_source": source,
               "_source_config_hash": ckpt["config_hash"],
               "_selected_on": "inherited from the source checkpoint (id_val_macro_f1); no selection among INT8 models"},
              out / "config_used.json")
    save_json(report, out / "quantization.json")

    hc = resolve_high_cost(cfg, bundle.class_names)
    loaders = make_loaders(bundle, src_cfg, seed)
    n_bins = cfg["eval"]["ece_bins"]
    preds = {t: predict(int8, loaders[t], cpu) for t in ("val", "test")}
    id_val = full_metrics(preds["val"], bundle.class_names, hc, n_bins, out, "id_val")
    id_test = full_metrics(preds["test"], bundle.class_names, hc, n_bins, out, "id_test")
    for t in ("val", "test"):
        save_logits(preds[t], bundle.splits[t]["path"], out, f"id_{t}")

    e = cfg["eval"]
    lat8 = measure_latency(int8, "cpu", size, e["latency_warmup"], e["latency_runs"], cfg["text"])
    lat32 = measure_latency(fp32, "cpu", size, e["latency_warmup"], e["latency_runs"], cfg["text"])   # same session
    size32, size8 = fp32_state_dict_bytes(fp32), (out / ARTIFACT).stat().st_size
    vs = dict(size_bytes_fp32=size32, size_bytes_int8=size8, size_ratio=size8 / size32,
              latency_ms_fp32_same_session=lat32["mean_ms"], latency_ms_int8=lat8["mean_ms"],
              latency_ratio=lat8["mean_ms"] / lat32["mean_ms"])
    vs_val = full_metrics(predict(fp32, loaders["val"], cpu), bundle.class_names, hc, n_bins, out, "fp32_cpu_id_val")
    vs.update(fp32_cpu_id_val=vs_val, delta_val_macro_f1=id_val["macro_f1"] - vs_val["macro_f1"])
    if q["fp32_cpu_reference"]:                      # FP32 scored on CPU here, so delta = quantisation effect only
        ref = full_metrics(predict(fp32, loaders["test"], cpu), bundle.class_names, hc, n_bins, out, "fp32_cpu_id_test")
        vs.update(fp32_cpu_id_test=ref, **{f"delta_{k}": id_test[k] - ref[k]
                                           for k in ("macro_f1", "high_cost_macro_recall", "ece")})
    updates = {
        "experiment": cfg["experiment_name"], "seed": seed, "config_hash": config_hash(cfg), "source": source,
        "smoke": cfg["smoke"]["enabled"], "modality": "both", "fusion": "concat", "backbone": src_cfg["model"]["name"],
        "text_mode": cfg["text"]["mode"], "precision": "int8", "val_macro_f1": id_val["macro_f1"],
        # parameter COUNT of the model the INT8 copy was made from (INT8 stores the same weights in 8 bits)
        "params": {"total": report["params_total_source"]}, "latency_ms": {"cpu": lat8},
        "size_bytes": size8, "id_val": id_val, "id_test": id_test, "vs_fp32": vs}
    if corr_cfg is not None:                         # distorted validation (evaluation only), same set as for FP32 designs
        from .corruptions import evaluate_distorted_val
        updates["val_distorted"] = evaluate_distorted_val(int8, bundle, src_cfg, corr_cfg, cpu, out)
    merged = merge_into_json(out / "metrics.json", updates)
    print(f"[seed {seed}] {cfg['experiment_name']}: ID val macro F1 {id_val['macro_f1']:.4f} "
          f"(FP32 {vs_val['macro_f1']:.4f}) | ID test {id_test['macro_f1']:.4f}"
          + f" | size x{vs['size_ratio']:.2f} | latency x{vs['latency_ratio']:.2f} | "
            f"float islands {report['trunk'].get('float_islands', 'n/a')}")
    return merged


def quantize_run(src_cfg: dict, source: str, seed: int, bundle, eff: dict, spec: QuantSpec = None,
                 prefix: str = "q1", corr_cfg: dict = None) -> dict:
    """Convert one trained model to INT8, evaluate it on ID val and test (CPU), compare with its FP32 source."""
    set_seed(seed)
    scripted, report, fp32, ckpt = make_int8(src_cfg, source, seed, bundle, eff, spec)
    return finalize_run(src_cfg, source, seed, bundle, eff, scripted, report, fp32, ckpt, prefix, spec, corr_cfg)


def comparison_table(cfg, sources: list, seeds: list, prefix: str = "q1") -> pd.DataFrame:
    """INT8 vs FP32 per seed, plus mean +/- std over seeds. Numbers come only from the saved metrics.json files."""
    rows = []
    for src in sources:
        per = []
        for s in seeds:
            f = runs_root(cfg, q_name(src, prefix)) / f"seed_{s}" / "metrics.json"
            if not f.exists():
                continue
            v = load_json(f)["vs_fp32"]
            row = dict(source=src, seed=s, **{k: v[k] for k in v if k.startswith("delta_")},
                       size_ratio=v["size_ratio"], latency_ratio=v["latency_ratio"])
            per.append(row)
            rows.append(row)
        if per:
            mean = dict(source=src, seed="mean")
            std = dict(source=src, seed="std")
            for k in per[0]:
                if k not in ("source", "seed"):
                    mean[k], std[k] = _ms([r[k] for r in per])
            rows += [mean, std]
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description="INT8-quantise trained models and evaluate them on ID val/test (CPU).")
    ap.add_argument("--efficiency", default=EFFICIENCY_PATH)
    ap.add_argument("--plan", default=PLAN_PATH)
    ap.add_argument("--base", default=BASE_PATH)
    ap.add_argument("--sources", nargs="*", help="override quantize.sources (drop a4_resnet18 first if short of time)")
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--previous-results", default=None)
    a = ap.parse_args()
    eff, plan = load_efficiency(a.efficiency), load_plan(a.plan)
    sources = a.sources or eff["quantize"]["sources"]
    cfgs = {s: experiment_config(a.base, plan, s, a.smoke, a.previous_results, pretrained=False) for s in sources}
    seeds = a.seeds or next(iter(cfgs.values()))["seeds"]
    todo = [(s, sd) for s in sources for sd in seeds if not _is_done(quantized_config(cfgs[s], s, eff), sd)]
    print(f"{len(todo)} INT8 run(s) pending of {len(sources) * len(seeds)}")
    durations = []
    bundle = prepare_data(next(iter(cfgs.values())), verbose=False)
    for i, (s, sd) in enumerate(todo, 1):
        t0 = time.time()
        quantize_run(cfgs[s], s, sd, bundle, eff)
        durations.append(time.time() - t0)
        eta = sum(durations) / len(durations) * (len(todo) - i)
        print(f"[{i}/{len(todo)}] {q_name(s)} seed {sd}: {durations[-1] / 60:.1f} min | ETA {eta / 60:.0f} min\n")
    first = next(iter(cfgs.values()))
    tbl = comparison_table(first, sources, seeds)
    if len(tbl):
        out = results_dir(first) / "efficiency"
        out.mkdir(parents=True, exist_ok=True)
        tbl.to_csv(out / "int8_vs_fp32.csv", index=False)
        print(tbl.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
