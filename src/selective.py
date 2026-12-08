"""'Not sure': confidence scores, the pre-registered threshold rule and selective-prediction metrics (Phase 4B).
Works on probabilities from SAVED LOGITS. No model, no images, no PlantDoc.

Rule (configs/calibration.yaml): answer when score >= tau. tau = the LOWEST threshold on the pooled CALIBRATION halves at which
accuracy on answered samples is >= 0.98; if that is unreachable, the tau that gives coverage 0.80.

Reporting rules (so no number can look better than it is):
  * STRICT metrics are the headline: macro recall and high-cost recall where an ABSTENTION COUNTS AS A MISS;
  * every selective number (accuracy / F1 / ECE on answered samples) is printed WITH its coverage;
  * 'silent miss rate' = share of high-cost images that were answered AND wrong (what "not sure" is meant to cut).
"""
import numpy as np


def confidence_scores(probs: np.ndarray) -> dict:
    """Higher = more confident, for every score."""
    p = np.clip(probs, 1e-12, 1.0)
    top2 = np.sort(probs, axis=1)[:, -2:]
    return dict(max_softmax=probs.max(1), entropy=(p * np.log(p)).sum(1),          # -entropy
                margin=top2[:, 1] - top2[:, 0])


def disagreement_score(member_probs: list) -> np.ndarray:
    """-(mean KL(member || ensemble mean)): 0 when all members agree, more negative when they disagree."""
    mean = np.mean(member_probs, axis=0)
    kl = [(np.clip(m, 1e-12, 1) * (np.log(np.clip(m, 1e-12, 1)) - np.log(np.clip(mean, 1e-12, 1)))).sum(1) for m in member_probs]
    return -np.mean(kl, axis=0)


def choose_tau(score: np.ndarray, correct: np.ndarray, acc_target: float = 0.98, fallback_coverage: float = 0.80) -> tuple:
    """(tau, rule). Answer iff score >= tau. See the module docstring."""
    order = np.argsort(-score, kind="stable")
    s, c = score[order], correct[order].astype(float)
    cum_acc = np.cumsum(c) / np.arange(1, len(s) + 1)
    last = np.r_[s[1:] != s[:-1], True]                          # only cut between distinct score values
    ok = np.flatnonzero((cum_acc >= acc_target) & last)
    if len(ok):
        return float(s[ok[-1]]), "accuracy_target"
    k = int(np.ceil(fallback_coverage * len(s))) - 1
    return float(s[k]), "coverage_fallback"


def answered_mask(score: np.ndarray, tau: float) -> np.ndarray:
    return score >= tau


def selective_metrics(labels, preds, answered, hc_idx, n_classes=None) -> dict:
    """Strict (abstention = miss) and selective (answered only) numbers, always with coverage."""
    from .metrics import macro_f1
    labels, preds, answered = np.asarray(labels), np.asarray(preds), np.asarray(answered, bool)
    n = len(labels)
    hit = (preds == labels) & answered
    classes = np.unique(labels)
    strict_rec = np.mean([hit[labels == c].mean() for c in classes])
    hc = [c for c in classes if c in set(hc_idx)]
    strict_hc = float(np.mean([hit[labels == c].mean() for c in hc])) if hc else float("nan")
    out = dict(n=n, coverage=float(answered.mean()), strict_macro_recall=float(strict_rec), strict_high_cost_recall=strict_hc)
    if answered.any():
        out["selective_accuracy"] = float((preds[answered] == labels[answered]).mean())
        out["selective_macro_f1"] = macro_f1(labels[answered], preds[answered])
    else:
        out["selective_accuracy"] = out["selective_macro_f1"] = float("nan")
    hcm = np.isin(labels, hc)
    out["silent_miss_rate_high_cost"] = float(((preds != labels) & answered)[hcm].mean()) if hcm.any() else float("nan")
    out["abstain_rate_high_cost"] = float((~answered)[hcm].mean()) if hcm.any() else float("nan")
    return out


def risk_coverage(score, correct) -> tuple:
    """(coverage, risk) arrays: answer the k most confident samples, risk = error rate among them."""
    order = np.argsort(-np.asarray(score), kind="stable")
    c = np.asarray(correct, float)[order]
    k = np.arange(1, len(c) + 1)
    return k / len(c), 1.0 - np.cumsum(c) / k


def aurc(score, correct) -> float:
    cov, risk = risk_coverage(score, correct)
    return float(risk.mean())


def selective_ece(probs, labels, score, coverages=(1.0, 0.9, 0.8, 0.7), bins: int = 15) -> dict:
    """ECE of the answered subset when the top `coverage` share by score is answered. Label it SELECTIVE ECE wherever shown."""
    from .calibrate import ece
    order = np.argsort(-np.asarray(score), kind="stable")
    out = {}
    for cv in coverages:
        k = max(1, int(round(cv * len(order))))
        keep = order[:k]
        out[cv] = float(ece(probs[keep], np.asarray(labels)[keep], bins))
    return out


def main():
    """python -m src.selective: fit tau per (candidate, replicate) on the pooled CALIBRATION halves (after T and b), report everywhere."""
    import argparse
    import json
    from pathlib import Path

    import pandas as pd
    import yaml

    from .calibrate import ece, load_config
    from .ensemble import available_designs, build_candidates, replicate_probs
    from .hc_adjust import apply_bias, report_set
    from .logits_inventory import hc_indices, load_temps, validation_split
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--candidates", nargs="*")
    a = ap.parse_args()
    res = Path(a.results)
    cfg, rules = load_config(), yaml.safe_load(open("configs/final_plan_rules.yaml"))["final_plan_rules"]
    sel = cfg["selective"]
    is_cal, _ = validation_split(res, cfg)
    temps, hc = load_temps(res), hc_indices(res)
    bfile = res / "hc_adjust" / "b.json"
    bs = json.loads(bfile.read_text()) if bfile.exists() else {}
    designs = set(rules["singles"]) | {m.split("@")[0] for e in rules["ensembles"].values() for m in e["members"]}
    cands = {c.name: c for c in build_candidates(rules, available_designs(res, designs))[0]}
    rows, taus, rc = [], {}, []
    for n in a.candidates or report_set(res):
        c = cands[n]
        for k, rep in enumerate(c.replicates):
            b = bs.get(f"{n}#{k}", 0.0)
            data = {}
            for tag in ("val_distorted", "val_hard", "id_val", "id_test"):
                p, y, members = replicate_probs(res, rep, tag, temps, c.tta)
                data[tag] = (apply_bias(p, hc, b), y, members)
            for sname in [s for s in sel["scores"] if s != "member_disagreement" or len(rep) > 1]:
                def score_of(tag):
                    p, y, mem = data[tag]
                    return disagreement_score(mem) if sname == "member_disagreement" else confidence_scores(p)[sname]
                S = np.concatenate([score_of(t)[is_cal] for t in ("val_distorted", "val_hard")])
                Cc = np.concatenate([(data[t][0].argmax(1) == data[t][1])[is_cal] for t in ("val_distorted", "val_hard")])
                tau, rule = choose_tau(S, Cc, 0.98, 0.80)
                taus[f"{n}#{k}#{sname}"] = dict(tau=tau, rule=rule, b=b)
                for tag in data:
                    p, y, _ = data[tag]
                    m = ~is_cal if tag != "id_test" else np.ones(len(y), bool)
                    sc = score_of(tag)[m]
                    ans = answered_mask(sc, tau)
                    r = selective_metrics(y[m], p[m].argmax(1), ans, hc)
                    r.update(candidate=n, replicate=k, score=sname, set=tag, tau=tau, rule=rule, aurc=aurc(sc, p[m].argmax(1) == y[m]),
                             ece_all=ece(p[m], y[m]))
                    for cv, v in selective_ece(p[m], y[m], sc, sel["coverages_for_selective_ece"]).items():
                        r[f"selective_ece_cov{int(cv * 100)}"] = v
                    rows.append(r)
                    if sname == sel["headline_score"] and tag in ("val_distorted", "id_test"):
                        cov, risk = risk_coverage(sc, p[m].argmax(1) == y[m])
                        rc.append(pd.DataFrame(dict(candidate=n, replicate=k, set=tag, coverage=cov[::10], risk=risk[::10])))
    out = res / "selective"
    out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "selective_metrics.csv", index=False)
    (out / "taus.json").write_text(json.dumps(taus, indent=1))
    if rc:
        pd.concat(rc).to_csv(out / "risk_coverage.csv", index=False)
    show = pd.DataFrame(rows)
    print(show[(show["score"] == sel["headline_score"]) & show["set"].isin(["val_distorted", "id_test"])][
        ["candidate", "replicate", "set", "coverage", "selective_accuracy", "strict_macro_recall", "strict_high_cost_recall", "silent_miss_rate_high_cost", "tau", "rule"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
