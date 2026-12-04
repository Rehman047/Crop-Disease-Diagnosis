"""Knowledge distillation (Phase 3, experiment e1_distill_mobilenet). Training side: never imports shifted.py.

The student is exactly the a4_mobilenet_v3_small config (image + text, concat, full notes). The ONLY change is the loss:

    loss = alpha * CE_weighted(student, y)  +  (1 - alpha) * T^2 * KL( softmax(teacher/T) || softmax(student/T) )

* CE_weighted is the same inverse-frequency-weighted cross-entropy the control uses.
* The T^2 factor keeps the size of the soft-target gradient comparable when T changes (Hinton et al. 2015).
* T = 4 and alpha = 0.5 are fixed in the config. They are NOT swept: tuning them on anything would need a
  validation protocol of its own, and the project question is "does the standard recipe help", not "what is the best T".
* The teacher is frozen (eval mode, no_grad, requires_grad False) and sees exactly the same augmented batch.
* Teacher choice is a RULE, not a hand pick: the existing select_best (ID-validation macro F1 within the params and
  latency budgets) over the fused experiments. Shifted metrics are never read.
* Checkpoint selection is ID-validation macro F1 only, as for every other run.
"""
import copy
import time

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import make_loaders
from .evaluate import _ms, load_checkpoint, load_runs, select_best
from .model import build_model, count_parameters, forward_batch
from .plan import experiment_config
from .train import build_scheduler, inverse_frequency_weights, validate
from .utils import config_hash, get_device, run_dir, runs_root, save_json, set_seed


# ----------------------------------------------------------------------------------------------
# The loss (pure function: easy to unit-test)
# ----------------------------------------------------------------------------------------------
def distillation_loss(student_logits, teacher_logits, target, ce: nn.Module, temperature: float, alpha: float):
    """alpha * weighted CE + (1 - alpha) * T^2 * KL(teacher || student).

    F.kl_div(input=log q, target=p) computes sum p * (log p - log q) = KL(p || q), so the teacher is `target`.
    `batchmean` divides by the batch size, which is the mathematical KL average (the default 'mean' would also divide
    by the number of classes and shrink the soft term by 28x).
    Gradients: the teacher logits are detached here as a second safety net; the training loop also runs the teacher
    under no_grad.
    """
    hard = ce(student_logits, target)
    log_q = F.log_softmax(student_logits / temperature, dim=1)
    p = F.softmax(teacher_logits.detach() / temperature, dim=1)
    soft = F.kl_div(log_q, p, reduction="batchmean") * temperature ** 2
    return alpha * hard + (1 - alpha) * soft


# ----------------------------------------------------------------------------------------------
# Teacher choice
# ----------------------------------------------------------------------------------------------
def choose_teacher(cfg, plan, base_path, smoke=False, previous_results=None) -> dict:
    """Apply the select_best rule to the teacher pool and return the decision (printed and stored in config_used).

    Pool = plan["teacher_candidates"] minus the student's own experiment. Inputs per candidate (means over seeds):
    ID-validation macro F1, parameter count, CPU latency from each run's metrics.json. Shifted metrics are not read:
    this function only touches the keys val_macro_f1, params and latency_ms. If the config names a teacher
    explicitly, that name is used and the rule is only printed for reference.
    """
    student = cfg["experiment_name"]
    pool = [e for e in plan["teacher_candidates"] if e != student]
    rows = []
    for exp in pool:
        runs = load_runs(cfg, exp)
        if not runs:
            raise FileNotFoundError(f"Teacher candidate {exp} has no runs in {runs_root(cfg, exp)}. Train A1-A4 "
                                    "(or restore them) first: the rule needs every candidate's validation score.")
        rows.append(dict(variant=exp, n_seeds=len(runs), val_macro_f1=_ms([r["val_macro_f1"] for r in runs])[0],
                         params=_ms([r["params"]["total"] for r in runs])[0],
                         cpu_latency_ms=_ms([r["latency_ms"]["cpu"]["mean_ms"] for r in runs])[0]))
    budgets = plan["budgets"]
    winner, ok = select_best(rows, budgets["params_m"] * 1e6, budgets["cpu_latency_ms"])
    print("\nTeacher rule: highest mean ID-validation macro F1 within the params and CPU-latency budgets "
          "(first listed wins ties)")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    explicit = cfg["distill"].get("teacher_experiment")
    teacher = explicit or winner
    if teacher is None:
        raise RuntimeError("No teacher candidate fits the budgets; relax nothing silently: look at the table above.")
    print(f"rule winner: {winner} | teacher used: {teacher}{' (explicit override in config)' if explicit else ''}")
    assert teacher != student, "teacher and student must be different experiments"
    teacher_cfg = experiment_config(base_path, plan, teacher, smoke, previous_results, pretrained=False)
    return dict(experiment=teacher, rule_winner=winner, overridden=bool(explicit), table=rows, cfg=teacher_cfg)


def load_teacher(teacher_cfg, seed: int, bundle, device):
    """Frozen teacher of the SAME seed. Returns (model, checkpoint dict)."""
    path = runs_root(teacher_cfg) / f"seed_{seed}" / "best.pt"
    if not path.exists():
        raise FileNotFoundError(f"Teacher checkpoint missing: {path}. Restore the checkpoints first.")
    model, ckpt = load_checkpoint(teacher_cfg, path, bundle.num_classes, device)
    # Same class ORDER is essential: the KL term compares logit k of the teacher with logit k of the student.
    assert ckpt["class_names"] == bundle.class_names, "teacher and student class_names differ"
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, ckpt


# ----------------------------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------------------------
def train_one_epoch_distill(student, teacher, loader, ce, optimizer, scaler, device, use_amp, T, alpha) -> float:
    student.train()
    teacher.eval()                                   # keep it in eval mode even though student.train() was called
    total, n = 0.0, 0
    for batch in loader:
        y = batch["label"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            with torch.no_grad():                    # the teacher sees the SAME batch (same augmentation, same note)
                t_logits, _ = forward_batch(teacher, batch, device)
            s_logits, _ = forward_batch(student, batch, device)
            loss = distillation_loss(s_logits.float(), t_logits.float(), y, ce, T, alpha)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += loss.item() * len(y)
        n += len(y)
    return total / max(n, 1)


def distill_one_seed(cfg: dict, seed: int, bundle, decision: dict) -> dict:
    """Train the student for one seed with the distillation loss. Same outputs and layout as train_one_seed."""
    d = cfg["distill"]
    T, alpha = float(d["temperature"]), float(d["alpha"])
    assert cfg["loss"]["name"] == "ce_weighted", "the hard-label term must be the control's weighted cross-entropy"
    set_seed(seed)
    device = get_device()
    use_amp = cfg["train"]["amp"] and device.type == "cuda"
    out = run_dir(cfg, seed)

    teacher, tckpt = load_teacher(decision["cfg"], seed, bundle, device)
    teacher_hash = tckpt["config_hash"]              # the hash the teacher was really trained with
    teacher_info = dict(experiment=decision["experiment"], config_hash=teacher_hash, rule_winner=decision["rule_winner"],
                        overridden=decision["overridden"], candidate_table=decision["table"])
    save_json({**cfg, "_seed": seed, "_config_hash": config_hash(cfg), "_teacher": teacher_info},
              out / "config_used.json")

    loaders = make_loaders(bundle, cfg, seed)
    student = build_model(cfg, bundle.num_classes).to(device)
    assert student is not teacher
    t = cfg["train"]
    ce = nn.CrossEntropyLoss(weight=inverse_frequency_weights(bundle.train_class_counts()).to(device))
    optimizer = torch.optim.AdamW(student.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    scheduler = build_scheduler(optimizer, cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    print(f"[seed {seed}] {cfg['experiment_name']} student params={count_parameters(student)['total'] / 1e6:.2f}M "
          f"teacher={decision['experiment']} ({count_parameters(teacher)['total'] / 1e6:.2f}M) T={T} alpha={alpha}")

    best_f1, best_epoch, bad, curve = -1.0, -1, 0, []
    for epoch in range(1, t["epochs"] + 1):
        t0 = time.time()
        tr = train_one_epoch_distill(student, teacher, loaders["train"], ce, optimizer, scaler, device, use_amp, T, alpha)
        val_loss, val_f1 = validate(student, loaders["val"], ce, device)   # val loss = plain weighted CE, comparable to the control
        scheduler.step()
        curve.append(dict(epoch=epoch, train_loss=tr, val_loss=val_loss, val_macro_f1=val_f1,
                          lr=optimizer.param_groups[0]["lr"], seconds=time.time() - t0))
        print(f"  epoch {epoch:02d} train_loss {tr:.4f} val_loss {val_loss:.4f} val_macro_F1 {val_f1:.4f} "
              f"({curve[-1]['seconds']:.0f}s)")
        if val_f1 > best_f1:                          # checkpoint selection on ID-val macro F1 ONLY
            best_f1, best_epoch, bad = val_f1, epoch, 0
            torch.save({"model_state": copy.deepcopy(student.state_dict()), "class_names": bundle.class_names,
                        "epoch": epoch, "val_macro_f1": val_f1, "seed": seed, "config_hash": config_hash(cfg),
                        "selected_on": "id_val_macro_f1", "teacher_experiment": decision["experiment"],
                        "teacher_config_hash": teacher_hash}, out / "best.pt")
        else:
            bad += 1
            if bad >= t["early_stop_patience"]:
                print(f"  early stopping at epoch {epoch} (best epoch {best_epoch})")
                break
        pd.DataFrame(curve).to_csv(out / "training_curve.csv", index=False)
    pd.DataFrame(curve).to_csv(out / "training_curve.csv", index=False)

    summary = {"seed": seed, "experiment": cfg["experiment_name"], "config_hash": config_hash(cfg),
               "modality": cfg["model"]["modality"], "fusion": cfg["model"]["fusion"], "best_epoch": best_epoch,
               "best_val_macro_f1": best_f1, "epochs_run": len(curve),
               "train_seconds": float(sum(c["seconds"] for c in curve)), "smoke": cfg["smoke"]["enabled"],
               "selected_on": "id_val_macro_f1", "teacher_experiment": decision["experiment"],
               "teacher_config_hash": teacher_hash, "temperature": T, "alpha": alpha}
    save_json(summary, out / "train_summary.json")
    return summary
