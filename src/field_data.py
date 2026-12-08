"""Access to the field slices (Phase 4C, a DISCLOSED EXTENSION).

  train, val : free to use for fine-tuning, recipe selection, temperature, threshold and bias.
  test       : refused unless the CALLER is `src.shifted` (checked from the call stack). Every training, selection and calibration
               module therefore fails loudly if it ever asks for the held-out slice.

The loader verifies results/field_split.csv against configs/field_split.sha1 before returning anything.
"""
import sys
from pathlib import Path

import pandas as pd

from .field_split import SHA_PATH, SPLIT_FILE, sha1_of

ALLOWED_TEST_CALLERS = {"src.shifted"}


class FieldSplitError(RuntimeError):
    pass


def verify_split(results, sha_path: str = None) -> Path:
    """Path of the split file, after checking its sha1 against the committed one. Refuses on mismatch or a missing file."""
    sha_path = sha_path or SHA_PATH                 # module global at call time (tests may point it elsewhere)
    f = Path(results) / SPLIT_FILE
    if not f.exists():
        raise FieldSplitError(f"{f} is missing: build the split first (python -m src.field_split).")
    if not Path(sha_path).exists():
        raise FieldSplitError(f"{sha_path} is missing: the split cannot be verified.")
    want = Path(sha_path).read_text().strip()
    if sha1_of(f) != want:
        raise FieldSplitError(f"{f} does not match {sha_path} (sha1 {sha1_of(f)[:10]} vs {want[:10]}): the split changed after it was frozen.")
    return f


def _caller(depth: int) -> str:
    g = sys._getframe(depth).f_globals
    spec = g.get("__spec__")
    return spec.name if spec is not None else g.get("__name__", "")


def load_slice(name: str, results, sha_path: str = None, _depth: int = 2) -> pd.DataFrame:
    """Rows of one slice: path (= image_id), label, class_name, crop, condition, cluster_id."""
    if name not in ("train", "val", "test"):
        raise ValueError(f"unknown slice {name!r}")
    if name == "test" and _caller(_depth) not in ALLOWED_TEST_CALLERS:
        raise FieldSplitError("The field TEST slice may only be loaded by src.shifted (once per experiment and seed); "
                              f"{_caller(_depth)!r} is not allowed to read it.")
    d = pd.read_csv(verify_split(results, sha_path))
    d = d[d["slice"] == name]
    mp = pd.read_csv(Path(results) / "class_mapping.csv")[["class_id", "class_name", "crop", "condition"]]
    out = d.merge(mp, left_on="class", right_on="class_name", how="left")
    if out["class_id"].isna().any():
        raise FieldSplitError("a class of the split is not in class_mapping.csv")
    out = out.rename(columns={"image_id": "path", "class_id": "label"})
    return out[["path", "label", "class_name", "crop", "condition", "cluster_id"]].reset_index(drop=True)


def small_classes(path: str = "configs/field_split_small_classes.txt") -> list:
    """Class names without a held-out test image (excluded from test macro averages)."""
    p = Path(path)
    return [ln.split("\t")[0] for ln in p.read_text().splitlines() if ln.strip()] if p.exists() else []
