"""Freeze the field-adapted plan (Phase 4C, a DISCLOSED EXTENSION): configs/frozen_field.yaml + configs/frozen_field.sha1.

Written from the saved selection results (results/field/*.json, field_split.csv) BEFORE any scoring. `require_frozen_field()` is the guard
used by src.shifted --score-field-adapted and by src.field_report's extension tables. The Phase 4B plan (configs/frozen_final.yaml)
is not touched. Never imports src.shifted.
"""
import argparse
import json
from pathlib import Path

import yaml

from .freeze import git_commit, hash_text, sha1_file

FROZEN_PATH = "configs/frozen_field.yaml"
HASH_PATH = "configs/frozen_field.sha1"
TRACKED = ["configs/field_split.yaml", "configs/field_adapt.yaml", "configs/field_calibration.yaml", "configs/scoring_field.yaml",
           "configs/frozen_final.sha1", "configs/field_split.sha1", "configs/field_split_small_classes.txt"]


def require_frozen_field(frozen_path: str = FROZEN_PATH, hash_path: str = HASH_PATH) -> dict:
    f, h = Path(frozen_path), Path(hash_path)
    if not f.exists() or not h.exists():
        raise SystemExit(f"REFUSED: {frozen_path} (and {hash_path}) must exist and be committed before scoring the field-adapted models. "
                         "Run `python -m src.freeze_field` after the selection steps.")
    if hash_text(f.read_text()) != h.read_text().strip():
        raise SystemExit(f"REFUSED: {frozen_path} does not match its stored hash ({hash_path}): edited after freezing. Restore it from git.")
    return yaml.safe_load(f.read_text())


def build_plan(results) -> dict:
    res = Path(results)
    fd = json.loads((res / "field" / "final_field_design.json").read_text())
    if fd.get("final_design") is None:
        raise SystemExit("no feasible final field design: nothing to freeze.")
    name = fd["final_design"]
    kind, tta = ("single" if name.startswith("single") else "ens3"), name.endswith("+flip")
    seeds = [int(s) for s in fd["temperatures"]]
    op = fd["operating_point"]
    return dict(frozen_field_plan=dict(
        version="v4-field", git_commit=git_commit(),
        statement="Field-adapted EXTENSION, beyond the brief's rule. Written before any scoring of the field-adapted models. Nothing here used the field TEST slice.",
        recipe=fd["winner_recipe"], experiment=fd["experiment"],
        final_design=dict(name=name, kind=kind, tta_flip=tta, members=[dict(experiment=fd["experiment"], seed=s) for s in seeds],
                          members_scored_on_test=[dict(experiment=fd["experiment"], seed=s) for s in seeds]),
        temperatures={f"{fd['experiment']}@{s}": round(float(fd["temperatures"][str(s)]), 6) for s in seeds},
        operating_point=[dict(replicate=o["replicate"], b=o["b"], taus=o["taus"]) for o in op],
        validation_candidates=[{k: (round(v, 6) if isinstance(v, float) else v) for k, v in c.items()} for c in fd["candidates"]],
        crossfit_ece=fd["crossfit_ece"],
        hashes=dict(**{Path(p).name: sha1_file(p) for p in TRACKED if Path(p).exists()},
                    field_split_csv=sha1_file(res / "field_split.csv"),
                    grid_table=sha1_file(res / "field" / "grid_table.csv"),
                    final_field_design_json=sha1_file(res / "field" / "final_field_design.json"))))


def main():
    ap = argparse.ArgumentParser(description="Freeze the field-adapted plan.")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=FROZEN_PATH)
    ap.add_argument("--hash-out", default=HASH_PATH)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if Path(a.out).exists() and not a.force:
        raise SystemExit(f"{a.out} already exists: a frozen plan is not overwritten silently (use --force and say why in the commit).")
    text = yaml.safe_dump(build_plan(a.results), sort_keys=True, default_flow_style=False)
    Path(a.out).write_text(text)
    Path(a.hash_out).write_text(hash_text(text) + "\n")
    print(f"wrote {a.out} and {a.hash_out}; commit both BEFORE any scoring.")


if __name__ == "__main__":
    main()
