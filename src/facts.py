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


# ---------------------------------------------------------------------------------------------- tables and run metrics
def md_table(headers: list, rows: list) -> str:
    if not rows:
        return "_no rows_\n"
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def f3(x, nd: int = 3, missing: str = NOT_YET) -> str:
    return show(None if x is None else float(x), nd=nd, missing=missing)


def pm(vals, nd: int = 3, missing: str = NOT_YET) -> str:
    """'mean +/- std (n seeds)' of the values, or the missing text."""
    m, s, n = mean_std(vals)
    return missing if m is None else f"{m:.{nd}f} +/- {s:.{nd}f} (n={n})"


def run_values(results, design: str, split: str, key: str) -> list:
    """metrics.json value `split.key` of every seed of a design (empty list if the design was not run)."""
    out = []
    for f in sorted((Path(results) / "runs" / design).glob("seed_*/metrics.json")):
        v = json.loads(f.read_text()).get(split, {}).get(key)
        if v is not None:
            out.append(float(v))
    return out


def frozen_plan(frozen_path="configs/frozen_final.yaml", hash_path="configs/frozen_final.sha1"):
    """The frozen lab-only plan (hash checked), or None when it has not been frozen yet."""
    if not Path(frozen_path).exists():
        return None
    from .freeze import require_frozen
    return require_frozen(frozen_path, hash_path)["frozen_plan"]


def frozen_field_plan(frozen_path="configs/frozen_field.yaml", hash_path="configs/frozen_field.sha1"):
    if not Path(frozen_path).exists():
        return None
    from .freeze_field import require_frozen_field
    return require_frozen_field(frozen_path, hash_path)["frozen_field_plan"]


def candidate_rows(results, name: str, rel: str, **where):
    """Rows of a results CSV for one candidate (and optional equality filters), or None."""
    d = read_csv(results, rel)
    if d is None or "candidate" not in d:
        return None
    d = d[d["candidate"] == name]
    for k, v in where.items():
        d = d[d[k] == v]
    return d if len(d) else None


def chosen_b(results, name: str) -> float:
    b = read_json(results, "hc_adjust/b.json") or {}
    return float(np.mean([v for k, v in b.items() if k.startswith(name + "#")])) if any(k.startswith(name + "#") for k in b) else 0.0


def ensemble_metric(results, name: str, split: str, col: str):
    """macro_f1 / high_cost_recall of a candidate at its chosen b from hc_adjust_report.csv (mean over replicates), or None."""
    d = candidate_rows(results, name, "hc_adjust/hc_adjust_report.csv", set=split)
    if d is None:
        return None
    b = read_json(results, "hc_adjust/b.json") or {}
    vals = []
    for rep, g in d.groupby("replicate"):
        want = b.get(f"{name}#{rep}", 0.0)
        r = g[np.isclose(g["b"], want)]
        if len(r):
            vals.append(float(r[col].iloc[0]))
    return float(np.mean(vals)) if vals else None
