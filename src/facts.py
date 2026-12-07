"""Small readers shared by the demo exporter, the model card, the traceability table and the report figures (Phase 5).

Every number shown to a user is read from a result file by one of these functions. A missing file or row gives None, and `show()` prints
'not yet scored' (or 'not available') instead of a number. Nothing here computes a new result; it only averages rows that exist.
Never imports shifted.py.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

NOT_YET = "not yet scored"


def read_csv(results, rel):
    p = Path(results) / rel
    return pd.read_csv(p) if p.exists() else None


def read_json(results, rel):
    p = Path(results) / rel
    return json.loads(p.read_text()) if p.exists() else None


def show(x, pct: bool = False, nd: int = 3, missing: str = NOT_YET) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return missing
    return f"{100 * x:.1f}%" if pct else f"{x:.{nd}f}"


def mean_std(vals) -> tuple:
    v = np.asarray([x for x in vals if x is not None and not np.isnan(x)], dtype=float)
    return (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0, len(v)) if len(v) else (None, None, 0)


# ---------------------------------------------------------------------------------------------- facts for the limits panel
def stress_facts(results, design: str):
    """Macro F1 (after temperature) at severity 1 and 5 on seen and held-out corruption types, for one design. None if not found."""
    d = read_csv(results, "stress/image_stress_seen_vs_heldout.csv")
    if d is None or design not in set(d["design"]):
        return None
    d = d[d["design"] == design]
    out = {}
    for st in ("seen", "held-out"):
        for sev in (1, 5):
            v = d[(d["status"] == st) & (d["severity"] == sev)]["macro_f1_after"]
            out[f"{st}_sev{sev}"] = float(v.mean()) if len(v) else None
    return dict(design=design, source="results/stress/image_stress_seen_vs_heldout.csv", **out)


def shortcut_facts(results, design: str):
    d = read_csv(results, "shortcut/shortcut.csv")
    if d is None or design not in set(d["design"]):
        return None
    g = d[d["design"] == design].groupby("condition")["macro_f1_after"].mean()
    return dict(design=design, source="results/shortcut/shortcut.csv", **{k: float(v) for k, v in g.items()})


def note_facts(results, design: str):
    """Accuracy with the note emptied minus accuracy with the normal note (same subsample), in points. Needs both files."""
    t, c = read_csv(results, "stress/text_stress.csv"), read_csv(results, "stress/clean_subsample.csv")
    if t is None or c is None or design not in set(t["design"]) or design not in set(c["design"]):
        return None
    e = t[(t["design"] == design) & (t["condition"] == "empty")]["accuracy_after"]
    base = c[c["design"] == design]["accuracy_after"]
    if not len(e) or not len(base):
        return None
    return dict(design=design, change_points=float(100 * (e.mean() - base.mean())), source="results/stress/text_stress.csv + clean_subsample.csv")


def limits_facts(results, image_design: str, fused_design: str) -> dict:
    return dict(stress=stress_facts(results, image_design), shortcut=shortcut_facts(results, image_design), note=note_facts(results, fused_design))
