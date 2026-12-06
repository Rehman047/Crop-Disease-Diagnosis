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
