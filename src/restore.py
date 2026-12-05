"""Rebuild a working `results/` folder from the Kaggle datasets that hold the Phase 1-2 outputs, and VERIFY it.

Usage:
  python -m src.restore --reports <dir> --checkpoints <dir> [<dir> ...] --out results

Why this exists: the reports (metrics, logs, split) and the checkpoints (.pt files) were saved as separate Kaggle
datasets because the checkpoints are large. A new session needs them side by side in `results/runs/<exp>/seed_<n>/`.
Copying files is easy; the risk is copying a checkpoint that does NOT belong to the metrics next to it (a re-trained
run, a mixed-up seed). So for every run we check two fingerprints before copying the checkpoint:
  1. checkpoint["config_hash"]  == config_used.json["_config_hash"]     (same experiment settings)
  2. checkpoint["val_macro_f1"] == train_summary.json["best_val_macro_f1"]  (same selected epoch), tolerance 1e-9
A run that fails is reported in a table and its checkpoint is NOT copied. The access log is copied byte for byte and
never edited: it is the record of which PlantDoc scorings already happened.

This module reads only ID-side files; it never imports shifted.py.
"""
import argparse
import re
import shutil
from pathlib import Path

import pandas as pd
import torch

from .utils import load_json

SEED_DIR = re.compile(r"^seed_(\d+)$")
TOL = 1e-9
ACCESS_LOG = "shifted_access_log.csv"


def _is_smoke(path: Path) -> bool:
    """Smoke results are synthetic pipeline checks. They must never be restored next to real results."""
    return "smoke" in path.parts


def find_runs(root: Path) -> dict:
    """{(experiment, seed): run folder} for every folder shaped runs/<experiment>/seed_<n>/ under root (recursive)."""
    found = {}
    for d in sorted(Path(root).rglob("seed_*")):
        m = SEED_DIR.match(d.name)
        if d.is_dir() and m and d.parent.parent.name == "runs" and not _is_smoke(d):
            key = (d.parent.name, int(m.group(1)))
            if key in found:
                raise RuntimeError(f"{key} appears twice under {root}: {found[key]} and {d}. Remove one copy.")
            found[key] = d
    return found


def find_checkpoints(dirs: list) -> dict:
    """{(experiment, seed): best.pt path} searched recursively in every checkpoint folder."""
    found = {}
    for root in dirs:
        for f in sorted(Path(root).rglob("best.pt")):
            seed_dir = f.parent
            if SEED_DIR.match(seed_dir.name) and seed_dir.parent.parent.name == "runs" and not _is_smoke(f):
                key = (seed_dir.parent.name, int(SEED_DIR.match(seed_dir.name).group(1)))
                if key in found:
                    raise RuntimeError(f"Two checkpoints for {key}: {found[key]} and {f}. Use one dataset per run.")
                found[key] = f
    return found


def reports_root(reports: Path) -> Path:
    """The folder that CONTAINS runs/ (the dataset may nest it, e.g. <dataset>/results/runs/...)."""
    runs = find_runs(reports)
    if not runs:
        raise FileNotFoundError(f"No runs/<experiment>/seed_<n>/ folders found under {reports}")
    some = next(iter(runs.values()))
    return some.parent.parent.parent                       # seed_n -> experiment -> runs -> root


def verify_run(run_dir: Path, ckpt_path: Path) -> tuple:
    """Compare a checkpoint with the run's saved config and summary. Returns (ok, detail)."""
    cfg_f, sum_f = run_dir / "config_used.json", run_dir / "train_summary.json"
    if not cfg_f.exists() or not sum_f.exists():
        return False, "config_used.json or train_summary.json missing in the reports"
    # weights_only=True: the file holds only tensors, numbers and strings, so no arbitrary code is ever unpickled.
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    want_hash = load_json(cfg_f).get("_config_hash")
    want_f1 = load_json(sum_f).get("best_val_macro_f1")
    if ckpt.get("config_hash") != want_hash:
        return False, f"config_hash {ckpt.get('config_hash')} != {want_hash}"
    if want_f1 is None or ckpt.get("val_macro_f1") is None or abs(ckpt["val_macro_f1"] - want_f1) > TOL:
        return False, f"val_macro_f1 {ckpt.get('val_macro_f1')} != {want_f1}"
    return True, f"hash {want_hash}, val_macro_f1 {want_f1:.6f}"


def copy_reports(src_root: Path, out: Path) -> tuple:
    """Copy the reports tree (no .pt, no smoke/). Never overwrite a DIFFERENT existing file. Returns (copied, conflicts)."""
    copied, conflicts = 0, []
    for f in sorted(src_root.rglob("*")):
        if not f.is_file() or f.suffix == ".pt" or _is_smoke(f.relative_to(src_root)):
            continue
        dest = out / f.relative_to(src_root)
        if dest.exists():
            if dest.read_bytes() != f.read_bytes():
                conflicts.append(str(dest))
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dest)
        copied += 1
    return copied, conflicts


def log_lines(out: Path) -> int:
    """Number of DATA lines (header excluded) in the access log, or 0 when there is none."""
    f = out / ACCESS_LOG
    return max(0, len(f.read_text().strip().splitlines()) - 1) if f.exists() else 0


def restore(reports: str, checkpoints: list, out: str) -> dict:
    """Copy reports, verify every run's checkpoint, copy the verified ones. Returns the summary dict."""
    reports, out = Path(reports), Path(out)
    root = reports_root(reports)
    runs = find_runs(root)
    ckpts = find_checkpoints([Path(c) for c in checkpoints])
    out.mkdir(parents=True, exist_ok=True)
    copied, conflicts = copy_reports(root, out)

    rows = []
    for key in sorted(set(runs) | set(ckpts)):
        exp, seed = key
        if key not in runs:
            rows.append(dict(experiment=exp, seed=seed, status="FAIL", detail="checkpoint has no matching report"))
        elif key not in ckpts:
            rows.append(dict(experiment=exp, seed=seed, status="FAIL", detail="no checkpoint found"))
        else:
            ok, detail = verify_run(runs[key], ckpts[key])
            if ok:                                           # copy ONLY after both fingerprints match
                shutil.copy2(ckpts[key], out / "runs" / exp / f"seed_{seed}" / "best.pt")
            rows.append(dict(experiment=exp, seed=seed, status="ok" if ok else "FAIL", detail=detail))
    table = pd.DataFrame(rows)
    matched = int((table["status"] == "ok").sum()) if len(table) else 0
    return dict(table=table, runs_found=len(runs), checkpoints_found=len(ckpts), matched=matched,
                files_copied=copied, conflicts=conflicts, log_lines=log_lines(out),
                ok=matched == len(table) == len(runs) and not conflicts)


def main():
    ap = argparse.ArgumentParser(description="Restore results/ from the reports and checkpoint datasets, with checks.")
    ap.add_argument("--reports", required=True, help="folder (dataset) with the reports tree")
    ap.add_argument("--checkpoints", required=True, nargs="+", help="one or more folders (datasets) with best.pt files")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    r = restore(a.reports, a.checkpoints, a.out)
    print(r["table"].to_string(index=False))
    print(f"\nruns found: {r['runs_found']} | checkpoints found: {r['checkpoints_found']} | "
          f"checkpoints matched and copied: {r['matched']} | report files copied: {r['files_copied']} | "
          f"access log data lines: {r['log_lines']}")
    if r["conflicts"]:
        print("CONFLICT: these files already exist with DIFFERENT content and were left untouched:")
        for c in r["conflicts"]:
            print("  ", c)
    if not r["ok"]:
        raise SystemExit("RESTORE FAILED: see the FAIL rows above. Mismatched checkpoints were not copied.")
    print("Restore OK: every run verified.")


if __name__ == "__main__":
    main()
