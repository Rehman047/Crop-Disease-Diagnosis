"""Run the ablations: train + ID-test evaluation for every (experiment, seed). Never touches PlantDoc.

Usage:
  python -m src.run_ablation --ablation A1            # one group, resumable
  python -m src.run_ablation --ablation E1            # Phase 3 distillation (needs A1-A4 results first)
  python -m src.run_ablation --ablation all --smoke   # CPU pipeline check, writes results/smoke only
  python -m src.run_ablation --ablation A1 --profile   # also time data loading vs compute (50 batches)

Shifted (PlantDoc) scoring is NOT done here. It is a separate, explicit, once-per-run command:
  python -m src.evaluate --ablation all --shifted
Keeping it separate means nobody sees PlantDoc numbers while deciding which experiment to run next.

Resumable: a (experiment, seed) whose metrics.json already has id_test is skipped. A run that was trained but not
evaluated (Kaggle session died) is evaluated without retraining.
"""
import argparse
import json
import time

import torch

from .data import make_loaders, prepare_data
from .evaluate import evaluate_id_run
from .model import build_model, forward_batch
from .plan import BASE_PATH, PLAN_PATH, experiment_config, experiments_to_run, groups_to_run, load_plan
from .text import write_audit_csv
from .train import build_loss, train_one_seed
from .utils import get_device, load_json, results_dir, run_dir, set_seed


def _is_done(cfg, seed) -> bool:
    f = run_dir(cfg, seed) / "metrics.json"
    return f.exists() and "id_test" in load_json(f)


def _write_text_audit(cfg, bundle) -> None:
    """Save the deterministic val/test notes for this text mode, so the team can read what the model saw."""
    if cfg["model"].get("modality", "image") not in ("text", "both"):
        return
    tdir = results_dir(cfg) / "text"
    tdir.mkdir(exist_ok=True)
    for split in ("val", "test"):
        path = tdir / f"notes_{split}_{cfg['text']['mode']}.csv"
        if not path.exists():
            write_audit_csv(bundle.splits[split], cfg["text"], bundle.mapping, path, limit=500)


def profile_pipeline(cfg, bundle, n_batches: int = 50) -> dict:
    """Time data loading and model compute separately over n_batches training batches.

    WHY: on free Kaggle GPUs the bottleneck is often the CPU (JPEG decoding, augmentation), not the GPU. If data
    loading dominates, more GPU is useless and num_workers / image size is the lever. The answer is measured, not
    guessed.
    """
    set_seed(cfg["seeds"][0])
    device = get_device()
    loader = make_loaders(bundle, cfg, cfg["seeds"][0])["train"]
    model = build_model(cfg, bundle.num_classes).to(device)
    criterion = build_loss(cfg, bundle.train_class_counts(), device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"])
    it = iter(loader)
    data_s, compute_s, done = 0.0, 0.0, 0
    while done < n_batches:
        t0 = time.perf_counter()
        try:
            batch = next(it)
        except StopIteration:                     # tiny datasets: start the loader again
            it = iter(loader)
            batch = next(it)
        data_s += time.perf_counter() - t0
        t1 = time.perf_counter()
        logits, _ = forward_batch(model, batch, device)
        loss = criterion(logits.float(), batch["label"].to(device))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        compute_s += time.perf_counter() - t1
        done += 1
    result = dict(experiment=cfg["experiment_name"], device=str(device), batches=done,
                  data_ms_per_batch=1000 * data_s / done, compute_ms_per_batch=1000 * compute_s / done,
                  num_workers=cfg["data"]["num_workers"], image_size=cfg["data"]["image_size"],
                  bottleneck="data loading" if data_s > compute_s else "model compute")
    (results_dir(cfg) / "profile").mkdir(exist_ok=True)
    with open(results_dir(cfg) / "profile" / f"{cfg['experiment_name']}.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"[profile] {result['experiment']}: data {result['data_ms_per_batch']:.1f} ms/batch, "
          f"compute {result['compute_ms_per_batch']:.1f} ms/batch -> bottleneck: {result['bottleneck']}")
    return result


def run_experiments(plan: dict, experiments: list, seeds=None, smoke=False, pretrained=True,
                    previous_results=None, base_path=BASE_PATH, profile=False) -> list:
    """Train and ID-evaluate every pending (experiment, seed). Returns the list of finished (exp, seed, seconds)."""
    pending = []
    for exp in experiments:
        cfg = experiment_config(base_path, plan, exp, smoke, previous_results, pretrained)
        for sd in seeds or cfg["seeds"]:
            if not _is_done(cfg, sd):
                pending.append((exp, sd))
    print(f"{len(pending)} pending run(s) of {len(experiments)} experiment(s) "
          f"({'smoke' if smoke else 'full'} protocol)")

    finished, durations, decisions = [], [], {}
    for i, (exp, sd) in enumerate(pending, 1):
        cfg = experiment_config(base_path, plan, exp, smoke, previous_results, pretrained)
        t0 = time.time()
        bundle = prepare_data(cfg, verbose=(i == 1))
        _write_text_audit(cfg, bundle)
        if profile and i == 1:
            profile_pipeline(cfg, bundle)
        out = run_dir(cfg, sd)
        if not ((out / "train_summary.json").exists() and (out / "best.pt").exists()):
            if "distill" in cfg:                  # Phase 3: same loop, different loss (src/distill.py)
                from .distill import choose_teacher, distill_one_seed     # lazy: A1-A4 never load distill code
                if exp not in decisions:          # choose the teacher ONCE per experiment, print the rule's table
                    decisions[exp] = choose_teacher(cfg, plan, base_path, smoke, previous_results)
                distill_one_seed(cfg, sd, bundle, decisions[exp])
            else:
                train_one_seed(cfg, sd, bundle)
        evaluate_id_run(cfg, sd, bundle)
        if "augment" in cfg:                  # Phase 4A: distorted-validation score of every new run (evaluation only)
            from .corruptions import evaluate_distorted_run       # lazy: A1-A4 never load this
            evaluate_distorted_run(cfg, sd, bundle, cfg["augment"]["settings"])
        secs = time.time() - t0
        durations.append(secs)
        finished.append((exp, sd, secs))
        remaining = len(pending) - i
        eta = (sum(durations) / len(durations)) * remaining
        print(f"[{i}/{len(pending)}] {exp} seed {sd}: {secs / 60:.1f} min | ETA for the rest: {eta / 60:.0f} min\n")
    if not pending:
        print("Nothing to do: every requested run already has ID metrics.")
    return finished


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run ablation groups (ID evaluation only).")
    ap.add_argument("--ablation", required=True, help="A1 | A2 | A3 | A4 | A5 | E1 | all   (all = A1-A4)")
    ap.add_argument("--plan", default=PLAN_PATH)
    ap.add_argument("--base", default=BASE_PATH)
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--smoke", action="store_true", help="CPU pipeline check; writes results/smoke only")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--previous-results", default=None, help="folder with the uploaded Phase 1 results")
    ap.add_argument("--profile", action="store_true")
    a = ap.parse_args()
    plan = load_plan(a.plan)
    groups = groups_to_run(plan, a.ablation)
    exps = experiments_to_run(plan, groups)
    print(f"groups {groups}: experiments {exps}")
    run_experiments(plan, exps, a.seeds, a.smoke, not a.no_pretrained, a.previous_results, a.base, a.profile)
