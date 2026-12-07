"""Field-photo split (Phase 4C, a DISCLOSED EXTENSION): three disjoint slices of the PlantDoc images of the shared classes.

Rules are pre-registered in configs/field_split.yaml. Clusters of near-duplicate images (perceptual hash, same code and
settings as the Phase 1 grouping) are the unit: a cluster is never split across slices.

This module reads PlantDoc file names, folder labels and image pixels (for hashing). It reads no model output and no score.
It never imports src.shifted. The test slice is only a label in a CSV here; its images are opened by src.shifted alone.
Usage:  python -m src.field_split [--base configs/ablation_base.yaml]
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

SPLIT_CONFIG = "configs/field_split.yaml"
SPLIT_FILE = "field_split.csv"                   # inside the results folder
SHA_PATH = "configs/field_split.sha1"
SMALL_PATH = "configs/field_split_small_classes.txt"


def load_split_config(path: str = SPLIT_CONFIG) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)["field_split"]


def _h(seed, key) -> str:
    return hashlib.sha1(f"{seed}:{key}".encode()).hexdigest()


def assign_slices(df: pd.DataFrame, clusters: np.ndarray, cfg: dict) -> pd.DataFrame:
    """df: columns image_id, class (name). clusters: one cluster id per row. Returns df + cluster_id + slice (+ notes in .attrs).

    Pure function of (image ids, classes, clusters, config): no pixels, no scores."""
    seed, fr = cfg["seed"], cfg["fractions"]
    rule = cfg["small_class_rule"]
    d = df.reset_index(drop=True).assign(cluster_id=np.asarray(clusters))
    # home class of a cluster = its majority class (ties: the alphabetically first), so a cluster spanning two classes is decided once
    home = {}
    for cid, g in d.groupby("cluster_id"):
        counts = g["class"].value_counts()
        top = counts[counts == counts.max()].index.min()
        home[cid] = top
    n_cross = sum(1 for cid, g in d.groupby("cluster_id") if g["class"].nunique() > 1)
    slice_of = {}
    notes = {}
    for cls in sorted(d["class"].unique()):
        n_total = int((d["class"] == cls).sum())
        cl = sorted((cid for cid, h in home.items() if h == cls),
                    key=lambda c: _h(seed, d.loc[d["cluster_id"] == c, "image_id"].min()))
        size = {c: int((d["cluster_id"] == c).sum()) for c in cl}
        n_home = sum(size.values())
        if n_total <= rule["at_most_goes_to_train_only"]:
            for c in cl:
                slice_of[c] = "train"
            notes[cls] = f"only {n_total} image(s): train only"
            continue
        want_test = max(1, int(round(fr["test"] * n_home)))
        want_val = int(round(fr["val"] * n_home)) if n_home >= 6 else 0
        taken = {"test": 0, "val": 0}
        for c in cl:
            for part, want in (("test", want_test), ("val", want_val)):
                if taken[part] < want and (n_home - taken["test"] - taken["val"] - size[c]) >= 1:   # train keeps >= 1 image
                    slice_of[c] = part
                    taken[part] += size[c]
                    break
            else:
                slice_of[c] = "train"
        if taken["test"] == 0:
            notes[cls] = f"{n_total} images but no cluster could go to test without emptying train: train only"
    d["slice"] = d["cluster_id"].map(slice_of)
    d = d[["image_id", "class", "slice", "cluster_id"]].sort_values("image_id").reset_index(drop=True)
    d.attrs["notes"] = notes
    d.attrs["clusters_spanning_two_classes"] = n_cross
    return d


def split_report(d: pd.DataFrame) -> dict:
    sizes = d.groupby("cluster_id").size()
    test_n = d[d["slice"] == "test"].groupby("class").size()
    small = sorted(set(d["class"]) - set(test_n.index))
    return dict(n_images=int(len(d)), n_clusters=int(len(sizes)), n_clusters_with_duplicates=int((sizes > 1).sum()),
                n_images_in_duplicate_clusters=int(sizes[sizes > 1].sum()),
                clusters_spanning_two_classes=int(d.attrs.get("clusters_spanning_two_classes", 0)),
                images_per_slice={k: int(v) for k, v in d.groupby("slice").size().items()},
                small_classes=small, small_class_notes=d.attrs.get("notes", {}))


def verify_disjoint(d: pd.DataFrame) -> None:
    """Hard checks used by build and by the tests."""
    assert d["image_id"].is_unique, "an image appears twice"
    per_cluster = d.groupby("cluster_id")["slice"].nunique()
    assert (per_cluster == 1).all(), "a near-duplicate cluster crosses slices"
    assert set(d["slice"]) <= {"train", "val", "test"}


def sha1_of(path) -> str:
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def write_split(d: pd.DataFrame, results, sha_path: str = SHA_PATH, small_path: str = SMALL_PATH) -> dict:
    res = Path(results)
    res.mkdir(parents=True, exist_ok=True)
    out = res / SPLIT_FILE
    d.to_csv(out, index=False)
    rep = split_report(d)
    Path(sha_path).write_text(sha1_of(out) + "\n")
    lines = [f"{c}\t{rep['small_class_notes'].get(c, 'no image in the held-out test slice')}" for c in rep["small_classes"]]
    Path(small_path).write_text("\n".join(lines) + ("\n" if lines else ""))
    rep["sha1"] = sha1_of(out)
    return rep


def build(base: str, results=None, smoke: bool = False, sha_path: str = SHA_PATH, small_path: str = SMALL_PATH) -> dict:
    """List the PlantDoc images of the shared classes, hash them, cluster, assign slices, write the files."""
    from .data import compute_hashes, group_near_duplicates, plantdoc_class_folders, resolve_dataset_roots
    from .utils import load_config, results_dir
    cfg = load_config(base)
    if smoke:
        from .utils import apply_smoke_overrides
        cfg = apply_smoke_overrides(cfg)
    res = Path(results) if results else results_dir(cfg)
    split_cfg = load_split_config()
    _, pd_root = resolve_dataset_roots(cfg)
    mapping = pd.read_csv(res / "class_mapping.csv")
    folders = plantdoc_class_folders(pd_root, cfg["data"]["plantdoc_dirs"])
    rows = []
    for r in mapping.itertuples():
        for folder in str(r.plantdoc_folders).split(";"):
            rows += [dict(image_id=p, **{"class": r.class_name}) for p in folders[folder]]
    df = pd.DataFrame(rows).drop_duplicates("image_id").sort_values("image_id").reset_index(drop=True)
    hashes = compute_hashes(df.rename(columns={"image_id": "path"}), pd_root, cfg, res / "field_split_phash_cache.csv",
                            num_proc=max(1, min(8, __import__("os").cpu_count() or 1)))
    clusters = group_near_duplicates(hashes, cfg["data"]["phash_max_distance"])
    d = assign_slices(df, clusters, split_cfg)
    verify_disjoint(d)
    return write_split(d, res, sha_path, small_path)


def main():
    from .plan import BASE_PATH
    ap = argparse.ArgumentParser(description="Build the field split (PlantDoc file names and pixels for hashing only).")
    ap.add_argument("--base", default=BASE_PATH)
    ap.add_argument("--results", default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    rep = build(a.base, a.results, a.smoke)
    print(json.dumps(rep, indent=1, default=str))
    print(f"\nwrote {SHA_PATH} and {SMALL_PATH}; commit them after the real run (the loader refuses a split whose hash differs).")


if __name__ == "__main__":
    main()
