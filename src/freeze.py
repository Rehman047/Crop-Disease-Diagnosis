"""Freeze the final plan BEFORE any PlantDoc scoring (Phase 4B).

`python -m src.freeze` reads the finished lab-side results (final design, temperatures, bias b, thresholds tau, logits inventory,
calibration split, the pre-registered configs) and writes configs/frozen_final.yaml plus configs/frozen_final.sha1. Commit both
before scoring. `require_frozen()` is the guard used by `src.shifted --score-new-designs` and `src.field_report`: it stops when the
file is missing or its content hash differs from the stored one, so the plan cannot be edited after the field results are seen.

Training-side module: it never imports shifted.py.
"""
import hashlib
import json
import subprocess
from pathlib import Path

import yaml

FROZEN_PATH = "configs/frozen_final.yaml"
HASH_PATH = "configs/frozen_final.sha1"
TRACKED_CONFIGS = ["configs/final_plan_rules.yaml", "configs/calibration.yaml", "configs/stress.yaml", "configs/ood.yaml",
                   "configs/quantize_fix.yaml", "configs/augment_strong.yaml", "configs/operating_point.yaml",
                   "configs/operating_point_v2.yaml", "configs/scoring.yaml", "configs/stress_phrase_bank.yaml"]


def sha1_file(path) -> str:
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def hash_text(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()


def require_frozen(frozen_path: str = FROZEN_PATH, hash_path: str = HASH_PATH) -> dict:
    """Return the frozen plan, or stop with a clear message if it is missing or was edited after freezing."""
    f, h = Path(frozen_path), Path(hash_path)
    if not f.exists() or not h.exists():
        raise SystemExit(f"REFUSED: {frozen_path} (and {hash_path}) must exist and be committed before any PlantDoc scoring or "
                         "field report. Run `python -m src.freeze` after the lab-side steps.")
    if hash_text(f.read_text()) != h.read_text().strip():
        raise SystemExit(f"REFUSED: {frozen_path} does not match its stored hash ({hash_path}): the plan was edited after freezing. "
                         "Restore it from git, or freeze a new, clearly versioned plan before scoring.")
    return yaml.safe_load(f.read_text())


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def build_plan(results) -> dict:
    """Assemble the plan dict from saved lab-side outputs. Nothing here reads PlantDoc."""
    import pandas as pd

    from .logits_inventory import inventory, inventory_hash
    res = Path(results)
    fd = json.loads((res / "final_design.json").read_text())
    temps = json.loads((res / "calibration" / "temperatures.json").read_text())
    bs = json.loads((res / "hc_adjust" / "b.json").read_text()) if (res / "hc_adjust" / "b.json").exists() else {}
    taus = json.loads((res / "selective" / "taus.json").read_text()) if (res / "selective" / "taus.json").exists() else {}
    cands = pd.read_csv(res / "final_design" / "candidates.csv").set_index("name")
    rules = yaml.safe_load(open("configs/final_plan_rules.yaml"))["final_plan_rules"]

    def describe(name):
        if not name or name not in cands.index:
            return None
        r = cands.loc[name]
        base = name.replace("+flip", "")
        return dict(name=name, kind=str(r["kind"]), tta_flip=bool(r["tta"]), int8=bool(r["int8"]),
                    members=sorted(set(str(r["members"]).split(";"))), params_m=float(r["params_m"]), latency_ms=float(r["latency_ms"]),
                    check_f1=float(r["check_f1"]), base=base)
    designs = sorted({d for c in cands.index for d in str(cands.loc[c, "members"]).split(";")})
    inv = inventory(res, designs, [42, 123, 456])
    return dict(
        frozen_plan=dict(
            version="v3-final", git_commit=git_commit(),
            final=describe(fd["winner"]),
            alternatives={k: describe(v) for k, v in fd["named_alternatives"].items()},
            ensemble_definitions=rules["ensembles"],
            temperatures={k: round(float(v), 6) for k, v in temps.items()},            # one T per design@seed
            high_cost_bias_b={k: float(v) for k, v in bs.items()},                     # per candidate#replicate
            thresholds_tau={k: dict(tau=round(float(v["tau"]), 6), rule=v["rule"]) for k, v in taus.items()},
            hashes=dict(logits_inventory=inventory_hash(inv),
                        calibration_split=sha1_file(res / "splits" / "calibration_split.csv"),
                        final_design_json=sha1_file(res / "final_design.json"),
                        **{Path(c).name: sha1_file(c) for c in TRACKED_CONFIGS if Path(c).exists()}),
            statement="Written before any PlantDoc scoring. Nothing in this file used PlantDoc."))


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Freeze the final plan (write configs/frozen_final.yaml + .sha1).")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=FROZEN_PATH)
    ap.add_argument("--hash-out", default=HASH_PATH)
    ap.add_argument("--force", action="store_true", help="overwrite an existing frozen plan (it must then be re-committed)")
    a = ap.parse_args()
    if Path(a.out).exists() and not a.force:
        raise SystemExit(f"{a.out} already exists: a frozen plan is not overwritten silently (use --force and say why in the commit).")
    plan = build_plan(a.results)
    if plan["frozen_plan"]["final"] is None:
        raise SystemExit("no feasible final design in final_design.json: nothing to freeze (see candidates.csv for why each was infeasible).")
    text = yaml.safe_dump(plan, sort_keys=True, default_flow_style=False)
    Path(a.out).write_text(text)
    Path(a.hash_out).write_text(hash_text(text) + "\n")
    print(f"wrote {a.out} and {a.hash_out}; commit both BEFORE any PlantDoc scoring.\nfinal design: {plan['frozen_plan']['final']}")


if __name__ == "__main__":
    main()
