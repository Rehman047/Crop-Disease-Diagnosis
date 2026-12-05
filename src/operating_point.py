"""Apply the PRE-REGISTERED operating-point rule from configs/operating_point.yaml. Training side: no shifted.py.

The rule (committed before this code existed):
  feasible   = params <= params_m_max AND mean CPU latency (threads=1, benchmark.csv) <= cpu_latency_ms_max
  best       = highest mean ID-VALIDATION macro F1 among feasible
  candidates = feasible designs within `tol` of best
  winner     = lowest CPU latency among candidates; ties -> smaller size, then the design listed first in the config

The rule may read ONLY these four quantities per design: ID-validation macro F1, CPU latency, size, parameters.
That is enforced structurally: `gather_inputs` reads only those keys, and `select` receives only those keys, so ID-test
and PlantDoc numbers cannot influence the choice even by accident (tests/test_operating_point.py changes them and checks).
The sensitivity table at other tol values is descriptive and never changes the winner.

Output: results/operating_point.json (winner, rule, tol, full candidate table, date, git commit) and
        results/efficiency/operating_point_sensitivity.csv.
Usage:  python -m src.operating_point [--smoke] [--base cfg.yaml] [--previous-results DIR]
"""
import argparse
import datetime as dt

import pandas as pd
import yaml

from .benchmark import design_list
from .evaluate import _ms, load_runs
from .plan import BASE_PATH, PLAN_PATH, experiment_config, load_plan
from .quantize import EFFICIENCY_PATH, load_efficiency
from .utils import git_commit, results_dir, save_json

RULE_PATH = "configs/operating_point.yaml"
ALLOWED = ("design", "val_macro_f1", "params", "cpu_ms", "size_mb")      # the ONLY inputs the rule may see


def load_rule(path: str = RULE_PATH) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)["operating_point"]


def gather_inputs(cfg, designs: list, bench: pd.DataFrame, rule: dict) -> list:
    """One dict per available design with exactly the ALLOWED keys. Reads `val_macro_f1` from metrics.json and
    params / latency / size from benchmark.csv. Nothing else is read from either source."""
    col = f"cpu_ms_t{rule['latency_threads']}_mean" if rule["latency_threads"] == 1 else "cpu_ms_tall_mean"
    rows = []
    for name in designs:
        runs, b = load_runs(cfg, name), bench[bench["design"] == name]
        if not runs or b.empty:
            continue
        rows.append(dict(design=name, val_macro_f1=_ms([r["val_macro_f1"] for r in runs])[0],
                         params=float(b.iloc[0]["params"]), cpu_ms=float(b.iloc[0][col]),
                         size_mb=float(b.iloc[0]["size_mb"])))
    return rows


def select(rows: list, rule: dict, tol: float = None) -> dict:
    """Apply the rule. `rows` is a list of dicts; anything outside ALLOWED is dropped before it is used."""
    tol = rule["tol"] if tol is None else tol
    order = {name: i for i, name in enumerate(rule["designs"])}
    rows = [{k: r[k] for k in ALLOWED} for r in rows]                    # structural guarantee: only allowed inputs
    for r in rows:
        r["feasible"] = r["params"] <= rule["params_m_max"] * 1e6 and r["cpu_ms"] <= rule["cpu_latency_ms_max"]
    feasible = [r for r in rows if r["feasible"]]
    if not feasible:
        return dict(winner=None, best=None, candidates=[], table=rows, tol=tol)
    best = max(feasible, key=lambda r: (r["val_macro_f1"], -order.get(r["design"], 10 ** 6)))
    cands = [r for r in feasible if r["val_macro_f1"] >= best["val_macro_f1"] - tol]
    winner = min(cands, key=lambda r: (r["cpu_ms"], r["size_mb"], order.get(r["design"], 10 ** 6)))
    for r in rows:
        r["is_candidate"] = r in cands
    return dict(winner=winner["design"], best=best["design"], candidates=[c["design"] for c in cands],
                table=rows, tol=tol)


def run(cfg, plan, eff, rule: dict) -> dict:
    out = results_dir(cfg)
    bench_path = out / "efficiency" / "benchmark.csv"
    if not bench_path.exists():
        raise FileNotFoundError(f"{bench_path} missing: run src.benchmark first.")
    bench = pd.read_csv(bench_path)
    names = [d["name"] for d in design_list(plan, eff)]
    rows = gather_inputs(cfg, names, bench, rule)
    result = select(rows, rule)
    sens = []
    for t in rule["sensitivity_tols"]:                                    # descriptive only
        s = select(rows, rule, t)
        sens.append(dict(tol=t, winner=s["winner"], best=s["best"], n_candidates=len(s["candidates"]),
                         candidates=", ".join(s["candidates"])))
    sens_df = pd.DataFrame(sens)
    (out / "efficiency").mkdir(exist_ok=True)
    sens_df.to_csv(out / "efficiency" / "operating_point_sensitivity.csv", index=False)
    # The text sweep (Phase 3, step 8) needs the FP32 model the winner was made from.
    sources = {d["name"]: d["source"] for d in design_list(plan, eff)}
    payload = dict(winner=result["winner"], winner_fp32_source=sources.get(result["winner"]), best_val_design=result["best"], candidates=result["candidates"],
                   tol=result["tol"], rule=rule, candidate_table=result["table"], sensitivity=sens,
                   not_available=[n for n in names if n not in {r["design"] for r in rows}],
                   date=dt.datetime.now().isoformat(timespec="seconds"), git_commit=git_commit(),
                   inputs_read=["val_macro_f1 (metrics.json)", "params, cpu latency (threads=1), size (benchmark.csv)"])
    save_json(payload, out / "operating_point.json")
    print(pd.DataFrame(result["table"]).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nbest feasible on ID-val macro F1: {result['best']}")
    print(f"candidates within tol {result['tol']}: {result['candidates']}")
    print(f"OPERATING POINT (lowest CPU latency among candidates): {result['winner']}")
    print("\nSensitivity to tol (descriptive only, the winner above is the pre-registered one):")
    print(sens_df.to_string(index=False))
    return payload


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Apply the pre-registered operating-point rule.")
    ap.add_argument("--rule", default=RULE_PATH)
    ap.add_argument("--efficiency", default=EFFICIENCY_PATH)
    ap.add_argument("--plan", default=PLAN_PATH)
    ap.add_argument("--base", default=BASE_PATH)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--previous-results", default=None)
    a = ap.parse_args()
    plan = load_plan(a.plan)
    cfg = experiment_config(a.base, plan, "a0_image_only", a.smoke, a.previous_results, pretrained=False)
    run(cfg, plan, load_efficiency(a.efficiency), load_rule(a.rule))
