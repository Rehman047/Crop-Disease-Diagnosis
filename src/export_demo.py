"""Build demo_bundle/ from the FROZEN plans (Phase 5). No training, no PlantDoc, no re-tuning.

    python -m src.export_demo --results results --pv-root <PlantVillage color folder> [--out demo_bundle]

Reads configs/frozen_final.yaml (lab-only) and, if present, configs/frozen_field.yaml (field-adapted extension), checks their hashes, copies
the member weights, temperatures, bias b, thresholds tau, class list and high-cost list into the bundle, writes quality thresholds from clean
ID-validation images, copies 12 PlantVillage TEST images as examples, and runs a parity check: one forward pass per member through the app's
engine must match the saved logits of 20 ID-test images (FP32 tolerance 1e-4, INT8 tolerance 0.05, both stated in parity.json).
If the check fails the bundle is NOT finished (no bundle.json is left behind). Never imports shifted.py.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image

FP32_TOL, INT8_TOL = 1e-4, 0.05
MIN_AGREEMENT = 0.95          # a wider tolerance is never accepted if the predicted class changes on more than 5% of the checked images
LICENCE = ("PlantVillage (Hughes & Salathe 2015); the distributor of the copy used lists it as CC0 1.0 (public domain). "
           "Check the licence file of your own copy before redistributing.")


def present(df: pd.DataFrame, pv_root, only_present: bool) -> pd.DataFrame:
    """With only_present, keep rows whose image file exists under pv_root (for a partial local copy of the dataset); otherwise all rows."""
    if not only_present:
        return df
    keep = [(Path(pv_root) / p).exists() for p in df["path"]]
    return df[keep]


def sha1_file(p) -> str:
    return hashlib.sha1(Path(p).read_bytes()).hexdigest()


def _jload(p):
    return json.loads(Path(p).read_text())


# ---------------------------------------------------------------------------------------------- which members does each plan name?
def lab_members(d: dict, plan: dict) -> list:
    """[(design, seed)] of replicate 0 of a frozen lab design (an ensemble definition or a single model, seed 42)."""
    from .ensemble import _parse
    spec = plan["ensemble_definitions"].get(d["base"])
    if d["kind"] == "ensemble" and spec:
        seeds = spec.get("for_seeds", [None])
        return [_parse(m, seeds[0]) for m in spec["members"]]
    return [(d["base"], 42)]


def lab_entry(label: str, d: dict, plan: dict, bench: dict) -> dict:
    fp = plan
    mem = lab_members(d, plan)
    key = f"{d['name']}#0"
    taus = {k.split("#")[2]: v["tau"] for k, v in fp["thresholds_tau"].items() if k.startswith(key + "#")}
    return dict(label=label, group="lab-only", extension=False, tta_flip=bool(d["tta_flip"]), b=float(fp["high_cost_bias_b"].get(key, 0.0)), tau=taus,
                members=[dict(design=x, seed=s, T=float(fp["temperatures"][f"{x}@{s}"]), int8="int8" in x) for x, s in mem],
                frozen_name=d["name"], params_m=d["params_m"], benchmark=bench_for(d, bench), key=key)


def field_entry(fp: dict, bench: dict) -> dict:
    fd = fp["final_design"]
    op = fp["operating_point"][0]
    mem = fd["members"] if fd["kind"] != "single" else fd["members"][:1]
    return dict(label="Field-adapted (extension): " + fd["name"], group="field-adapted", extension=True, tta_flip=bool(fd["tta_flip"]), b=float(op["b"]),
                tau={k: v["tau"] for k, v in op["taus"].items()},
                members=[dict(design=m["experiment"], seed=int(m["seed"]), T=float(fp["temperatures"][f"{m['experiment']}@{m['seed']}"]), int8=False) for m in mem],
                frozen_name=fd["name"], params_m=None, benchmark=None, key=f"field#{op['replicate']}")


def bench_for(d: dict, bench: dict):
    """The one-session benchmark number for a design (ensemble file first, then the single-design file). Another machine than the user's."""
    row = bench["ens"].get(d["name"]) or bench["single"].get(d["name"])
    return dict(cpu_ms_t1=float(row["cpu_ms_t1_mean"]), source=row["_source"], cpu_model=str(row.get("cpu_model", "")), session_id=str(row.get("session_id", ""))) if row is not None else None


def read_bench(results) -> dict:
    out = dict(single={}, ens={})
    for key, name, col in (("single", "benchmark.csv", "design"), ("ens", "benchmark_ensembles.csv", "name")):
        f = Path(results) / "efficiency" / name
        if f.exists():
            for _, r in pd.read_csv(f).iterrows():
                r = r.to_dict()
                r["_source"] = f"results/efficiency/{name}"
                out[key][r[col]] = r
    return out


# ---------------------------------------------------------------------------------------------- writing
def export_member(m: dict, out: Path, runs: Path, classes: list) -> dict:
    """Copy one member's weights to models/ and record its config and hash. FP32: state dict only (weights_only loadable)."""
    run = runs / m["design"] / f"seed_{m['seed']}"
    cfg = _jload(run / "config_used.json")
    text = {k: v for k, v in cfg["text"].items() if k != "bank_path"}
    spec = dict(m, cfg=dict(model={k: v for k, v in cfg["model"].items()}, text=text, image_size=int(cfg["data"]["image_size"])))
    name = f"{m['design']}_s{m['seed']}.pt"
    (out / "models").mkdir(parents=True, exist_ok=True)
    if m["int8"]:
        shutil.copyfile(run / "int8_model.pt", out / "models" / name)
    else:
        ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
        if list(ck["class_names"]) != [c["name"] for c in classes]:
            raise SystemExit(f"{run / 'best.pt'}: class order differs from class_mapping.csv; refusing to export.")
        torch.save(ck["model_state"], out / "models" / name)
    spec.update(file=f"models/{name}", sha1=sha1_file(out / "models" / name))
    return spec


def class_list(results, hc_names: list) -> list:
    m = pd.read_csv(Path(results) / "class_mapping.csv").sort_values("class_id")
    return [dict(id=int(r.class_id), name=r.class_name, readable=f"{str(r.crop).title()}: {r.condition}", high_cost=r.class_name in hc_names) for r in m.itertuples()]


def quality_thresholds(results, pv_root, out: Path, n: int = 400, only_present: bool = False) -> dict:
    from app.engine import fit_quality_thresholds, quality_metrics
    val = present(pd.read_csv(Path(results) / "splits" / "val.csv"), pv_root, only_present)
    rows = val.iloc[np.linspace(0, len(val) - 1, min(n, len(val))).astype(int)]
    th = fit_quality_thresholds([quality_metrics(Image.open(Path(pv_root) / p)) for p in rows["path"]])
    th["source"] = "clean ID-validation images (results/splits/val.csv), every k-th row"
    (out / "quality_thresholds.json").write_text(json.dumps(th, indent=1))
    return th


def copy_examples(results, pv_root, out: Path, n: int = 12, only_present: bool = False) -> list:
    """12 PlantVillage TEST images, one per class (high-cost classes first). Never PlantDoc."""
    test = present(pd.read_csv(Path(results) / "splits" / "test.csv"), pv_root, only_present)
    hc = set(_hc_names())
    first = test.groupby("class_name").head(1)
    first = pd.concat([first[first["class_name"].isin(hc)], first[~first["class_name"].isin(hc)]]).head(n)
    (out / "examples").mkdir(exist_ok=True)
    items = []
    for i, r in enumerate(first.itertuples()):
        Image.open(Path(pv_root) / r.path).convert("RGB").save(out / "examples" / f"example_{i:02d}.jpg", quality=92)
        items.append(dict(file=f"examples/example_{i:02d}.jpg", class_name=r.class_name, crop=r.crop, condition=r.condition,
                          source="PlantVillage TEST split (results/splits/test.csv)", licence=LICENCE))
    (out / "examples.json").write_text(json.dumps(items, indent=1))
    return items


def _hc_names() -> list:
    return yaml.safe_load(open("configs/baseline.yaml"))["eval"]["high_cost_classes"]


# ---------------------------------------------------------------------------------------------- parity check
def parity_check(out: Path, results, pv_root, n: int = 20, fp32_tol: float = FP32_TOL, int8_tol: float = INT8_TOL, only_present: bool = False) -> list:
    """Engine logits vs saved ID-test logits for the first n images of each member. Returns rows; raises SystemExit when one exceeds its tolerance."""
    from app.engine import Engine
    from .text import TextSource
    eng = Engine(out)
    mapping = pd.read_csv(Path(results) / "class_mapping.csv")
    test = pd.read_csv(Path(results) / "splits" / "test.csv").set_index("path")
    rows, seen = [], set()
    for mid, entry in eng.models().items():
        for k, m in enumerate(entry["members"]):
            if (m["design"], m["seed"]) in seen:
                continue
            seen.add((m["design"], m["seed"]))
            f = Path(results) / "runs" / m["design"] / f"seed_{m['seed']}" / "logits_id_test.npz"
            if not f.exists():
                rows.append(dict(model=mid, design=m["design"], seed=m["seed"], n=0, max_abs_diff=None, tolerance=None, ok=True,
                                 note="no saved ID-test logits for this member (field-adapted runs): not compared"))
                continue
            z = np.load(f, allow_pickle=True)                       # our own file; older phases saved paths as an object array
            src = TextSource(dict(m["cfg"]["text"], bank_path="configs/symptom_bank.yaml"), mapping, train=False)
            diffs, agree = [], []
            idx = [i for i in range(len(z["paths"])) if not only_present or (Path(pv_root) / str(z["paths"][i])).exists()][:n]
            if not idx:
                raise SystemExit(f"PARITY CHECK FAILED: none of the saved ID-test images of {m['design']}@{m['seed']} exist under {pv_root}.")
            for i in idx:
                path = str(z["paths"][i])
                ids, mask, _ = src(test.loc[path, "crop"], test.loc[path, "condition"], path)
                lg = eng.member_logits(mid, k, Image.open(Path(pv_root) / path), ids, mask)[0]
                diffs.append(float(np.abs(lg - z["logits"][i]).max()))
                agree.append(int(np.argmax(lg) == np.argmax(z["logits"][i])))
            tol = int8_tol if m["int8"] else fp32_tol
            share = float(np.mean(agree))
            rows.append(dict(model=mid, design=m["design"], seed=m["seed"], n=len(diffs), max_abs_diff=max(diffs), tolerance=tol, argmax_agreement=share,
                             ok=max(diffs) <= tol and share >= MIN_AGREEMENT, note=""))
    bad = [r for r in rows if not r["ok"]]
    if bad:
        raise SystemExit("PARITY CHECK FAILED (the bundle is not finished): " + "; ".join(
            f"{r['design']}@{r['seed']} max diff {r['max_abs_diff']:.2e} (tolerance {r['tolerance']:.0e}), same predicted class on {r['argmax_agreement']:.0%} of {r['n']} images" for r in bad))
    return rows


# ---------------------------------------------------------------------------------------------- main build
def build_bundle(results, out, plan: dict, field_plan: dict, pv_root, runs=None, n_parity: int = 20, fp32_tol: float = FP32_TOL, int8_tol: float = INT8_TOL, only_present: bool = False) -> dict:
    from .utils import git_commit
    results, out = Path(results), Path(out)
    runs = Path(runs) if runs else results / "runs"
    out.mkdir(parents=True, exist_ok=True)
    (out / "bundle.json").unlink(missing_ok=True)
    classes = class_list(results, _hc_names())
    bench = read_bench(results)
    fp = plan["frozen_plan"]
    entries = {"lab_final": lab_entry("Lab-only final design: " + fp["final"]["name"], fp["final"], fp, bench)}
    alt = fp["alternatives"]
    if alt.get("best_fp32_single") and alt["best_fp32_single"]["name"] != fp["final"]["name"]:
        entries["lab_single"] = lab_entry("Lab-only single model: " + alt["best_fp32_single"]["name"], alt["best_fp32_single"], fp, bench)
    if alt.get("best_int8"):
        entries["lab_int8"] = lab_entry("Lab-only INT8: " + alt["best_int8"]["name"], alt["best_int8"], fp, bench)
    if field_plan:
        entries["field_adapted"] = field_entry(field_plan["frozen_field_plan"], bench)
    for e in entries.values():
        if "max_softmax" not in e["tau"]:
            raise SystemExit(f"{e['label']}: no max_softmax threshold in the frozen plan; refusing to export.")
        e["members"] = [export_member(m, out, runs, classes) for m in e["members"]]
    th = quality_thresholds(results, pv_root, out, only_present=only_present)
    examples = copy_examples(results, pv_root, out, only_present=only_present)
    (out / "classes.json").write_text(json.dumps(classes, indent=1))
    from .facts import limits_facts
    fused = next((m["design"] for e in entries.values() for m in e["members"] if "fused" in m["design"] or "text" in m["design"]), None)
    lead = entries["lab_final"]["members"][0]["design"]
    (out / "limits.json").write_text(json.dumps(limits_facts(results, lead, fused or lead), indent=1))
    energy = "not in the frozen plan: no out-of-distribution flag is shown"
    bundle = dict(built_from_git_commit=git_commit(), frozen_final_sha1=fp.get("_sha1"), frozen_field_sha1=(field_plan or {}).get("_sha1"),
                  classes=classes, models=entries, energy_flag=energy, n_examples=len(examples), quality_thresholds_file="quality_thresholds.json",
                  parity_tolerances=dict(fp32=fp32_tol, int8=int8_tol), images_subset=("only images present in a partial local copy of the dataset" if only_present else "all"), hc_classes_in_list=[c["name"] for c in classes if c["high_cost"]],
                  hc_missing=[n for n in _hc_names() if n not in [c["name"] for c in classes]])
    (out / "bundle.json").write_text(json.dumps(bundle, indent=1))
    try:
        rows = parity_check(out, results, pv_root, n_parity, fp32_tol, int8_tol, only_present)
    except SystemExit:
        (out / "bundle.json").unlink()
        raise
    bundle["parity"] = rows
    (out / "bundle.json").write_text(json.dumps(bundle, indent=1))
    (out / "parity.json").write_text(json.dumps(rows, indent=1))
    return bundle


def verify_hashes(results, plan: dict) -> None:
    h = plan["frozen_plan"]["hashes"]
    for key, path in (("final_design_json", Path(results) / "final_design.json"), ("calibration_split", Path(results) / "splits" / "calibration_split.csv")):
        if path.exists() and sha1_file(path) != h[key]:
            raise SystemExit(f"REFUSED: {path} no longer matches the hash in the frozen plan ({key}).")


def main():
    from .freeze import FROZEN_PATH, HASH_PATH, require_frozen
    from .freeze_field import FROZEN_PATH as FF, HASH_PATH as FH, require_frozen_field
    ap = argparse.ArgumentParser(description="Build demo_bundle/ from the frozen plans.")
    ap.add_argument("--results", default="results")
    ap.add_argument("--runs", default=None, help="folder with <design>/seed_<n>/ checkpoints (default results/runs)")
    ap.add_argument("--pv-root", required=True, help="PlantVillage folder that contains the class folders (the same one used for training)")
    ap.add_argument("--out", default="demo_bundle")
    ap.add_argument("--fp32-tol", type=float, default=FP32_TOL)
    ap.add_argument("--int8-tol", type=float, default=INT8_TOL)
    ap.add_argument("--only-present", action="store_true", help="the dataset copy is partial: use only the images that exist (parity check, thresholds, examples). The check still runs.")
    a = ap.parse_args()
    plan = dict(require_frozen())
    plan = dict(frozen_plan=plan["frozen_plan"])
    plan["frozen_plan"]["_sha1"] = sha1_file(FROZEN_PATH)
    verify_hashes(a.results, plan)
    field = None
    if Path(FF).exists():
        field = require_frozen_field()
        field["_sha1"] = sha1_file(FF)
    b = build_bundle(a.results, a.out, plan, field, a.pv_root, a.runs, fp32_tol=a.fp32_tol, int8_tol=a.int8_tol, only_present=a.only_present)
    print(f"wrote {a.out}/ with models {list(b['models'])}; parity ok for {len(b['parity'])} members.")


if __name__ == "__main__":
    main()
