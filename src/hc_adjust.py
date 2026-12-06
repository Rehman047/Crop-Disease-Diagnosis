"""High-cost class adjustment (Phase 4B): add a bias b to the log-probability of every high-cost class, then renormalise.
For a single model after temperature this is exactly a logit bias; for an ensemble it is applied to the averaged probabilities.

Pre-registered grid b in {0, .25, .5, 1, 1.5, 2}; chosen on the pooled CALIBRATION halves as the b that maximises high-cost
recall subject to macro F1 dropping by at most 0.005 versus b = 0 (ties -> smaller b). Reported on the CHECK halves and clean
ID-test: high-cost recall, macro F1 and the false-alarm rate (non-high-cost images predicted as a high-cost class).
On lab data high-cost recall is already close to 1, so b is expected to be 0 or small; the tool exists so the field result can be
reported with and without it, with the choice fixed before any field look.
"""
import numpy as np


def apply_bias(probs: np.ndarray, hc_idx, b: float) -> np.ndarray:
    if b == 0 or not len(hc_idx):
        return probs
    w = np.ones(probs.shape[1])
    w[list(hc_idx)] = np.exp(b)
    q = probs * w
    return q / q.sum(axis=1, keepdims=True)


def hc_report(probs, labels, hc_idx) -> dict:
    from .metrics import macro_f1
    pred = probs.argmax(1)
    hc = [c for c in np.unique(labels) if c in set(hc_idx)]
    rec = float(np.mean([(pred[labels == c] == c).mean() for c in hc])) if hc else float("nan")
    non = ~np.isin(labels, list(hc_idx))
    false_alarm = float(np.isin(pred[non], list(hc_idx)).mean()) if non.any() else float("nan")
    return dict(high_cost_recall=rec, macro_f1=macro_f1(labels, pred), false_alarm_rate=false_alarm)


def choose_b(probs_cal, labels_cal, hc_idx, grid, max_f1_drop: float = 0.005) -> tuple:
    """(b, table). The table lists every grid value so the choice can be audited."""
    base = hc_report(probs_cal, labels_cal, hc_idx)
    rows = []
    for b in grid:
        r = hc_report(apply_bias(probs_cal, hc_idx, b), labels_cal, hc_idx)
        rows.append(dict(b=b, **r, allowed=bool(base["macro_f1"] - r["macro_f1"] <= max_f1_drop + 1e-12)))
    allowed = [r for r in rows if r["allowed"]]
    best = max(r["high_cost_recall"] for r in allowed)
    return float(min(r["b"] for r in allowed if r["high_cost_recall"] >= best - 1e-12)), rows


def main():
    """python -m src.hc_adjust: fit b per (candidate, replicate) on the pooled CALIBRATION halves; report on CHECK halves and ID-test."""
    import argparse
    import json
    from pathlib import Path

    import pandas as pd
    import yaml

    from .calibrate import load_config
    from .ensemble import build_candidates, available_designs, replicate_probs
    from .logits_inventory import hc_indices, load_temps, validation_split
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--candidates", nargs="*", help="default: the report set of results/final_design.json")
    a = ap.parse_args()
    res = Path(a.results)
    cfg, rules = load_config(), yaml.safe_load(open("configs/final_plan_rules.yaml"))["final_plan_rules"]
    is_cal, _ = validation_split(res, cfg)
    temps, hc = load_temps(res), hc_indices(res)
    names = a.candidates or report_set(res)
    designs = set(rules["singles"]) | {m.split("@")[0] for e in rules["ensembles"].values() for m in e["members"]}
    cands = {c.name: c for c in build_candidates(rules, available_designs(res, designs))[0]}
    grid, drop = cfg["high_cost_adjustment"]["grid_b"], 0.005
    rows, chosen = [], {}
    for n in names:
        for k, rep in enumerate(cands[n].replicates):
            P, Y = [], []
            for tag in ("val_distorted", "val_hard"):
                p, y, _ = replicate_probs(res, rep, tag, temps, cands[n].tta)
                P.append(p[is_cal]), Y.append(y[is_cal])
            b, table = choose_b(np.concatenate(P), np.concatenate(Y), hc, grid, drop)
            chosen[f"{n}#{k}"] = b
            for tag in ("val_distorted", "val_hard", "id_val", "id_test"):
                p, y, _ = replicate_probs(res, rep, tag, temps, cands[n].tta)
                m = ~is_cal if tag != "id_test" else np.ones(len(y), bool)
                for bb, name in ((0.0, "b=0"), (b, f"b={b}")):
                    rows.append(dict(candidate=n, replicate=k, set=tag, adjust=name, b=bb, n=int(m.sum()), **hc_report(apply_bias(p[m], hc, bb), y[m], hc)))
    out = res / "hc_adjust"
    out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "hc_adjust_report.csv", index=False)
    (out / "b.json").write_text(json.dumps(chosen, indent=1))
    print(json.dumps(chosen, indent=1))


def report_set(res) -> list:
    """Winner, named alternatives and the two reference designs, from results/final_design.json."""
    import json
    from pathlib import Path
    fd = json.loads((Path(res) / "final_design.json").read_text())
    names = [fd["winner"], fd["named_alternatives"].get("best_fp32_single"), fd["named_alternatives"].get("best_fp32"),
             fd["named_alternatives"].get("best_int8"), "a0_image_only", "a1_image_text_full"]
    return list(dict.fromkeys(n for n in names if n))


if __name__ == "__main__":
    main()
