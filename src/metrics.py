"""Pure metric functions: no dataset code, no PlantDoc. Safe for train.py to import.

Why this file exists: in Phase 1, train.py imported macro_f1 from evaluate.py, and evaluate.py also imported
the PlantDoc loader. So "training never sees PlantDoc" was true only by convention. Moving the metrics here
breaks that chain, and tests/test_isolation.py checks it stays broken.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support


def macro_f1(y_true, y_pred) -> float:
    """Macro F1 over classes that actually occur in y_true.

    WHY: with tiny classes a class can have zero test images; counting it would add a fake 0 and make the
    score depend on how the split happened to fall. The number of classes used is reported alongside.
    """
    present = np.unique(y_true)
    return float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0))


def resolve_high_cost(cfg, class_names) -> list:
    """Indices of the config's high-cost classes that exist in the class intersection (warn about the rest)."""
    wanted = cfg["eval"]["high_cost_classes"]
    idx = [class_names.index(n) for n in wanted if n in class_names]
    missing = [n for n in wanted if n not in class_names]
    if missing:
        print(f"[WARNING] high-cost classes not in the class intersection (ignored): {missing}")
    if not idx:
        raise ValueError("None of eval.high_cost_classes exists in the class intersection - fix the config.")
    return idx


def classification_metrics(y_true, y_pred, class_names, high_cost_idx) -> tuple:
    """Returns (summary dict, per-class DataFrame)."""
    C = len(class_names)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=range(C), zero_division=0)
    per_class = pd.DataFrame({"class_name": class_names, "precision": p, "recall": r, "f1": f, "support": s,
                              "high_cost": [i in high_cost_idx for i in range(C)]})
    present = per_class["support"] > 0
    hc = per_class[per_class["high_cost"] & present]
    summary = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": macro_f1(y_true, y_pred),
        "macro_recall": float(per_class.loc[present, "recall"].mean()),
        "macro_precision": float(per_class.loc[present, "precision"].mean()),
        # recall averaged over high-cost classes only (a missed fast-spreading disease is the costly error)
        "high_cost_macro_recall": float(hc["recall"].mean()) if len(hc) else float("nan"),
        "n_high_cost_with_support": int(len(hc)),
        "n_classes_with_support": int(present.sum()),
        "n_samples": int(len(y_true)),
    }
    return summary, per_class


def expected_calibration_error(probs, labels, n_bins: int = 15) -> tuple:
    """ECE = sum over confidence bins of (bin_size/N) * |accuracy_in_bin - mean_confidence_in_bin|.

    Returns (ece, bins DataFrame). The DataFrame also feeds the reliability diagram.
    """
    conf = probs.max(1)
    correct = (probs.argmax(1) == labels).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    rows, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() == 0:
            rows.append(dict(lo=lo, hi=hi, count=0, accuracy=np.nan, confidence=np.nan))
            continue
        acc, c = correct[m].mean(), conf[m].mean()
        ece += m.mean() * abs(acc - c)
        rows.append(dict(lo=lo, hi=hi, count=int(m.sum()), accuracy=acc, confidence=c))
    return float(ece), pd.DataFrame(rows)
