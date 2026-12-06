"""Same-session efficiency benchmark (Phase 3). Training side: never imports shifted.py.

ONE run of this script times EVERY design on the SAME machine in the SAME session and writes
results/efficiency/benchmark.csv. WHY: the latencies stored in the Phase 2 metrics.json files come from different
Kaggle sessions (different CPU models, different load), so they must not be compared with each other. Pareto and the
operating-point rule read latency and size ONLY from this file. Every row carries the same `session_id`, and the
environment (CPU model, cores, torch, backend, GPU, date) is printed and saved next to it.

Designs: the 10 FP32 designs, e1_distill_mobilenet, and the INT8 copies (first seed's checkpoint of each).
Per design:  params, on-disk size (FP32 state dict; INT8 artifact),
             CPU batch-1 latency at threads=1 and at all cores: `repeats` x (`warmup` untimed + `runs` timed calls),
             reported as mean +/- std over the repeats,
             GPU batch-1 latency and batch-`gpu_batch` throughput for FP32 models, when a GPU exists.
Timing goes through model.measure_latency, which times a deep copy, so the model being benchmarked is never mutated.

Usage:  python -m src.benchmark [--smoke] [--base cfg.yaml] [--previous-results DIR] [--skip-gpu]
"""
import argparse
import datetime as dt
import os
import platform
import time
import uuid

import numpy as np
import pandas as pd
import torch

from .evaluate import load_checkpoint
from .model import count_parameters, measure_latency
from .plan import BASE_PATH, PLAN_PATH, experiment_config, experiments_to_run, groups_to_run, load_plan
from .quantize import ARTIFACT, EFFICIENCY_PATH, fp32_state_dict_bytes, load_efficiency, load_int8, q_name, quantized_config
from .utils import results_dir, runs_root, save_json

E1 = "e1_distill_mobilenet"
ROBUST = ["r1a_photometric_image", "r1b_bgmix_image", "r2_bgmix_fused"]       # Phase 4A designs (group A5)
Q2_SOURCES = ["a4_mobilenet_v3_small", "a1_image_text_full", "e1_distill_mobilenet"]  # configs/quantize_fix.yaml sources


# ----------------------------------------------------------------------------------------------
# Which designs exist (shared with pareto.py and operating_point.py)
# ----------------------------------------------------------------------------------------------
def design_list(plan: dict, eff: dict, extra_q2: tuple = ()) -> list:
    """[{name, kind: 'fp32'|'int8', source, strategy}] in the listing order of configs/operating_point.yaml."""
    fp32 = experiments_to_run(plan, groups_to_run(plan, "all")) + [E1]
    fp32 += [e for e in ROBUST if e in plan["experiments"]]              # Phase 4A (group A5), absent from older plans
    strategy = {"a4_mobilenet_v3_small": "smaller backbone", "a4_resnet18": "smaller backbone", E1: "distillation",
                **{e: "robust training" for e in ROBUST}}
    out = [dict(name=e, kind="fp32", source=e, strategy=strategy.get(e, "baseline")) for e in fp32]
    out += [dict(name=q_name(s), kind="int8", source=s, strategy="INT8", prefix="q1") for s in eff["quantize"]["sources"]]
    # q2 = the Phase 4A repair. Designs whose files do not exist (failed or conditional repairs) are skipped by the
    # benchmark like any other missing design.
    out += [dict(name=q_name(s, "q2"), kind="int8", source=s, strategy="INT8", prefix="q2") for s in list(Q2_SOURCES) + [e for e in extra_q2 if e not in Q2_SOURCES]]
    return out


# ----------------------------------------------------------------------------------------------
# Environment
# ----------------------------------------------------------------------------------------------
def cpu_model_name() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def environment() -> dict:
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    # Cores this process may really use (respects container / affinity limits), not just what the machine has.
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    return dict(session_id=uuid.uuid4().hex[:8], date=dt.datetime.now().isoformat(timespec="seconds"),
                cpu_model=cpu_model_name(), logical_cores=cores, torch_default_threads=torch.get_num_threads(),
                torch_version=torch.__version__, quant_backend=torch.backends.quantized.engine, gpu=gpu,
                python=platform.python_version())


# ----------------------------------------------------------------------------------------------
# Timing helpers
# ----------------------------------------------------------------------------------------------
def cpu_latency(model, size, text_cfg, threads: int, repeats: int, warmup: int, runs: int) -> dict:
    """Mean +/- std (over repeats) of the per-call latency at a fixed thread count. Restores the thread setting."""
    old = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        means = [measure_latency(model, "cpu", size, warmup, runs, text_cfg)["mean_ms"] for _ in range(repeats)]
    finally:
        torch.set_num_threads(old)
    return dict(mean=float(np.mean(means)), std=float(np.std(means, ddof=1)) if repeats > 1 else float("nan"))


@torch.no_grad()
def gpu_throughput(model, size, text_cfg, batch: int, n_batches: int, warmup: int = 3) -> float:
    """Images per second at a fixed batch size on the GPU (deep copy, synchronised clock)."""
    import copy
    m = copy.deepcopy(model).to("cuda").eval()
    x = torch.randn(batch, 3, size, size, device="cuda")
    ids = mask = None
    if m.has_text:
        T, G, B = text_cfg["max_tokens"], text_cfg["max_ngrams"], text_cfg["buckets"]
        ids, mask = torch.randint(1, B, (batch, T, G), device="cuda"), torch.ones(batch, T, device="cuda")
    for _ in range(warmup):
        m(x, ids, mask)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_batches):
        m(x, ids, mask)
    torch.cuda.synchronize()
    return batch * n_batches / (time.perf_counter() - t0)


# ----------------------------------------------------------------------------------------------
# One design
# ----------------------------------------------------------------------------------------------
def load_design(design: dict, cfg: dict, eff: dict, seed: int):
    """(model on CPU, size_bytes, params, fp32_bytes, int8_bytes) for the design's first-seed checkpoint."""
    cpu = torch.device("cpu")
    src_cfg = cfg
    path = runs_root(src_cfg) / f"seed_{seed}" / "best.pt"
    if not path.exists():
        raise FileNotFoundError(path)
    n_classes = len(torch.load(path, map_location="cpu", weights_only=True)["class_names"])
    fp32, _ = load_checkpoint(src_cfg, path, n_classes, cpu)
    params, fp32_bytes = count_parameters(fp32)["total"], fp32_state_dict_bytes(fp32)
    if design["kind"] == "fp32":
        return fp32, fp32_bytes, params, fp32_bytes, None
    q_cfg = quantized_config(src_cfg, design["source"], eff, design.get("prefix", "q1"))
    art = runs_root(q_cfg) / f"seed_{seed}" / ARTIFACT
    if not art.exists():
        raise FileNotFoundError(art)
    return load_int8(art), art.stat().st_size, params, fp32_bytes, art.stat().st_size


def benchmark_design(design, cfg, eff, seed, env, bench, skip_gpu) -> dict:
    model, size_bytes, params, fp32_bytes, int8_bytes = load_design(design, cfg, eff, seed)
    size = cfg["data"]["image_size"]
    text_cfg = cfg["text"]
    all_cores = env["logical_cores"]
    row = dict(design=design["name"], kind=design["kind"], source=design["source"], strategy=design["strategy"],
               seed_used=seed, params=params, params_m=params / 1e6, size_mb=size_bytes / 1e6,
               fp32_state_dict_mb=fp32_bytes / 1e6, int8_artifact_mb=None if int8_bytes is None else int8_bytes / 1e6,
               image_size=size, session_id=env["session_id"], date=env["date"], cpu_model=env["cpu_model"],
               logical_cores=all_cores, torch_version=env["torch_version"], quant_backend=env["quant_backend"],
               gpu=env["gpu"])
    for label, n in (("t1", 1), ("tall", all_cores)):
        r = cpu_latency(model, size, text_cfg, n, bench["repeats"], bench["warmup"], bench["runs"])
        row[f"cpu_ms_{label}_mean"], row[f"cpu_ms_{label}_std"] = r["mean"], r["std"]
    row["gpu_ms_b1_mean"] = row["gpu_ms_b1_std"] = row["gpu_images_per_s_b32"] = np.nan
    if torch.cuda.is_available() and not skip_gpu and design["kind"] == "fp32":
        g = [measure_latency(model, "cuda", size, bench["warmup"], bench["runs"], text_cfg)["mean_ms"]
             for _ in range(bench["repeats"])]
        row["gpu_ms_b1_mean"], row["gpu_ms_b1_std"] = float(np.mean(g)), float(np.std(g, ddof=1))
        row["gpu_images_per_s_b32"] = gpu_throughput(model, size, text_cfg, bench["gpu_batch"],
                                                     bench["gpu_throughput_batches"])
    return row


def run_benchmark(plan, eff, base, smoke=False, previous_results=None, skip_gpu=False, only=None, seed=None, extra_q2=()) -> pd.DataFrame:
    """Time every available design in this one session and write benchmark.csv + benchmark_env.json."""
    env = environment()
    print("=== Benchmark environment (one session; all rows share this session_id) ===")
    for k, v in env.items():
        print(f"  {k}: {v}")
    bench = dict(eff["benchmark"])
    rows, skipped = [], []
    designs = [d for d in design_list(plan, eff, tuple(extra_q2)) if only is None or d["name"] in only]
    t_start = time.time()
    for i, d in enumerate(designs, 1):
        cfg = experiment_config(base, plan, d["source"], smoke, previous_results, pretrained=False)
        try:
            row = benchmark_design(d, cfg, eff, seed if seed is not None else cfg["seeds"][0], env, bench, skip_gpu)
        except FileNotFoundError as e:
            skipped.append((d["name"], str(e)))
            print(f"[{i}/{len(designs)}] SKIPPED {d['name']}: file not found ({e})")
            continue
        rows.append(row)
        eta = (time.time() - t_start) / i * (len(designs) - i)
        print(f"[{i}/{len(designs)}] {d['name']}: {row['params_m']:.2f}M params, {row['size_mb']:.1f} MB, "
              f"CPU 1 thread {row['cpu_ms_t1_mean']:.1f}+/-{row['cpu_ms_t1_std']:.1f} ms, "
              f"all cores {row['cpu_ms_tall_mean']:.1f} ms | ETA {eta / 60:.1f} min")
    out = results_dir(experiment_config(base, plan, designs[0]["source"], smoke, previous_results)) / "efficiency"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "benchmark.csv", index=False)
    save_json(dict(environment=env, skipped=skipped, benchmark_settings=bench), out / "benchmark_env.json")
    if skipped:
        print(f"\n[WARNING] {len(skipped)} design(s) were NOT benchmarked (missing files): {[s[0] for s in skipped]}")
    print(f"\nwrote {out / 'benchmark.csv'} ({len(df)} designs)")
    return df


def benchmark_ensembles(plan, eff, base, rules: dict, smoke=False, previous_results=None, seed_rep: int = 0) -> pd.DataFrame:
    """Time ensembles (members run one after the other) and flip-TTA (two passes) at 1 CPU thread, in THIS session.

    Writes benchmark_ensembles.csv with one row per candidate name (the first replicate of ENS_M is timed; all replicates have the
    same architecture). Call it in the same session as run_benchmark so that all latencies are comparable.
    """
    from .ensemble import SeqEnsemble, build_candidates
    from .logits_inventory import parse_design
    env = environment()
    bench = dict(eff["benchmark"])
    singles_seen = {(d, s) for d in rules["singles"] for s in (42, 123, 456)}
    ens_seen = {(m.split("@")[0], int(m.split("@")[1])) for e in rules["ensembles"].values() if "for_seeds" not in e for m in e["members"]}
    ens_seen |= {(m.split("@")[0], s) for e in rules["ensembles"].values() if "for_seeds" in e for m in e["members"] for s in e["for_seeds"]}
    cands, _ = build_candidates(rules, singles_seen | ens_seen)
    rows, cache = [], {}

    def member(design, seed):
        if (design, seed) not in cache:
            kind, prefix, src = parse_design(design)
            d = dict(name=design, kind=kind, source=src, strategy="", prefix=prefix or "q1")
            cfg = experiment_config(base, plan, src, smoke, previous_results, pretrained=False)
            cache[(design, seed)] = (load_design(d, cfg, eff, seed)[0], cfg)
        return cache[(design, seed)]
    for c in cands:
        if c.kind == "single" and not c.tta:
            continue                                            # singles without flip are already in benchmark.csv
        try:
            ms = [member(d, s) for d, s in c.replicates[seed_rep]]
        except FileNotFoundError as e:
            print(f"SKIPPED {c.name}: {e}")
            continue
        model, cfg = SeqEnsemble([m for m, _ in ms], flip=c.tta), ms[0][1]
        r = cpu_latency(model, cfg["data"]["image_size"], cfg["text"], 1, bench["repeats"], bench["warmup"], bench["runs"])
        rows.append(dict(name=c.name, kind=c.kind, tta=c.tta, n_members=len(ms), cpu_ms_t1_mean=r["mean"], cpu_ms_t1_std=r["std"],
                         session_id=env["session_id"], date=env["date"], cpu_model=env["cpu_model"]))
        print(f"[ensemble bench] {c.name}: {r['mean']:.1f} +/- {r['std']:.1f} ms at 1 thread ({len(ms)} members, flip={c.tta})", flush=True)
    out = results_dir(experiment_config(base, plan, "a0_image_only", smoke, previous_results)) / "efficiency"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "benchmark_ensembles.csv", index=False)
    print(f"wrote {out / 'benchmark_ensembles.csv'} ({len(df)} rows)")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Benchmark every design in one session.")
    ap.add_argument("--efficiency", default=EFFICIENCY_PATH)
    ap.add_argument("--plan", default=PLAN_PATH)
    ap.add_argument("--base", default=BASE_PATH)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--previous-results", default=None)
    ap.add_argument("--skip-gpu", action="store_true", help="skip the GPU part (dropped first if short of time)")
    ap.add_argument("--designs", nargs="*", help="benchmark only these designs (for a quick check)")
    ap.add_argument("--extra-int8", nargs="*", default=[], help="extra q2 INT8 sources to time, e.g. r2_bgmix_fused (Phase 4B)")
    ap.add_argument("--ensembles", action="store_true", help="also time ensembles and flip-TTA in this session (Phase 4B)")
    a = ap.parse_args()
    df = run_benchmark(load_plan(a.plan), load_efficiency(a.efficiency), a.base, a.smoke, a.previous_results,
                       a.skip_gpu, a.designs, extra_q2=tuple(a.extra_int8))
    if a.ensembles:
        import yaml
        benchmark_ensembles(load_plan(a.plan), load_efficiency(a.efficiency), a.base,
                            yaml.safe_load(open("configs/final_plan_rules.yaml"))["final_plan_rules"], a.smoke, a.previous_results)
    show = ["design", "params_m", "size_mb", "cpu_ms_t1_mean", "cpu_ms_t1_std", "cpu_ms_tall_mean"]
    print(df[show].to_string(index=False, float_format=lambda x: f"{x:.2f}"))
