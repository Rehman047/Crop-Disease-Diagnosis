"""Failure analysis (Phase 4B): concrete failure cases with a HYPOTHESIS, a cheap counterfactual test of it, and a proposed fix.
Reporting only. PlantDoc is not read (PlantDoc failure cases come later from the field report tool).

For one model (the final design's primary member, seed 42) the confident MISTAKES on clean ID-test, the distorted validation
set and the hard validation set are collected from saved logits, grouped by (true class, predicted class), and at least five
diverse cases (distinct pairs, each source set represented) are examined. For each case three counterfactuals are run:
  clean       the same image without the corruption (only for damaged-set cases)
  no_note     the note removed (fused models)
  leaf_only   the background painted grey (leaf mask), to test for a background cue
A cause is written ONLY as a hypothesis that one of these tests supports; if none does, the card says so ("not explained")
instead of inventing a cause.
Usage:  python -m src.failures --base <cfg.yaml> [--design NAME] [--min-cases 5] [--smoke]
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
from PIL import Image

from .calibrate import load_logits, softmax


def top_failures(logits, labels, paths, T: float, k: int = 200) -> pd.DataFrame:
    p = softmax(logits, T)
    pred, conf = p.argmax(1), p.max(1)
    df = pd.DataFrame(dict(path=paths, true=labels, pred=pred, conf=conf))
    return df[df["true"] != df["pred"]].sort_values("conf", ascending=False).head(k)


def select_cases(frames: dict, min_cases: int = 5) -> list:
    """Round-robin over the sets, taking the most confident mistake whose (true, pred) pair was not used yet."""
    used, cases = set(), []
    pools = {k: v.to_dict("records") for k, v in frames.items()}
    while len(cases) < min_cases + 1 and any(pools.values()):
        for name in list(pools):
            while pools[name]:
                r = pools[name].pop(0)
                if (r["true"], r["pred"]) not in used:
                    used.add((r["true"], r["pred"]))
                    cases.append(dict(r, source_set=name))
                    break
    return cases


def hypothesis(results: dict, true: int, damaged: bool) -> tuple:
    """(hypothesis text, supported?, proposed fix) from the counterfactual predictions."""
    if damaged and results.get("clean") == true:
        return ("the corruption removes the cue the model needs (the clean image is classified correctly)", True,
                "train with this corruption family (if held-out) or at a higher severity; add it to the seen types and re-check on the hard set")
    if results.get("no_note") == true:
        return ("the note misleads the model (removing it fixes the prediction)", True,
                "text dropout during training, or down-weight the text branch when the note disagrees with the image")
    if results.get("leaf_only") == true:
        return ("the background drives the mistake (painting it grey fixes the prediction)", True,
                "stronger background replacement or a leaf-mask crop before the classifier")
    return ("not explained: none of the three cheap tests (clean image, no note, leaf only) changes the prediction to the right class", False,
            "needs a closer look (for example the confusion with a visually similar class); no fix is claimed")


def main():
    from .corruptions import (all_levels, distort_for_val, hard_val_transform, load_corruption_config, load_hard_config, make_replacer)
    from .data import prepare_data
    from .logits_inventory import class_names, load_model, load_temps
    from .plan import BASE_PATH, PLAN_PATH, experiment_config, load_plan
    from .stress import load_stress_config
    from .text import TextSource, encode_note
    from .utils import results_dir
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE_PATH)
    ap.add_argument("--plan", default=PLAN_PATH)
    ap.add_argument("--design", help="default: the primary member of the winner in results/final_design.json")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-cases", type=int, default=5)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--previous-results", default=None)
    a = ap.parse_args()
    plan, corr, hard = load_plan(a.plan), load_corruption_config(), load_hard_config()
    cfg0 = experiment_config(a.base, plan, "a0_image_only", a.smoke, a.previous_results, pretrained=False)
    res = results_dir(cfg0)
    winner = json.loads((res / "final_design.json").read_text())["winner"]
    if not a.design and winner is None:
        raise SystemExit("no feasible final design in final_design.json: pass --design to examine a specific design.")
    design = a.design or winner.replace("+flip", "")
    if design.startswith("ENS"):                         # an ensemble: examine its first member (the r2 design, seed 42)
        design = "r2_bgmix_fused"
    temps, names = load_temps(res), class_names(res)
    T = temps.get(f"{design}@{a.seed}", 1.0)
    frames = {}
    for tag in ("id_test", "val_distorted", "val_hard"):
        d = load_logits(res, design, a.seed, tag)
        frames[tag] = top_failures(d["logits"], d["labels"], d["paths"], T)
    cases = select_cases(frames, a.min_cases)
    bundle = prepare_data(cfg0, verbose=False, plantdoc_listing=False)
    model, dev, c = load_model(design, a.seed, a.base, plan, a.smoke, a.previous_results)
    model.eval()
    src = TextSource(c["text"], bundle.mapping, train=False)
    size = c["data"]["image_size"]
    from .data import build_transforms
    tfm = build_transforms(size, False)
    lv = all_levels(corr, load_stress_config())
    all_paths = pd.concat([bundle.splits["val"], bundle.splits["test"]]).drop_duplicates("path").set_index("path")
    replacer = make_replacer(bundle, corr["background_replacement"], list(all_paths.index), hard)
    out = res / "failures"
    out.mkdir(exist_ok=True)
    fused = c["model"].get("modality", "image") in ("both", "text")

    @torch.no_grad()
    def predict(img, ids, mask):
        lg, _ = model(tfm(img.convert("RGB"))[None].to(dev), ids[None].to(dev), mask[None].to(dev))
        return softmax(lg.float().cpu().numpy(), T)[0]
    cards = []
    for k, cs in enumerate(cases, 1):
        row = all_paths.loc[cs["path"]]
        clean = Image.open(bundle.pv_root / cs["path"]).convert("RGB")
        ids, mask, info = src(row["crop"], row["condition"], cs["path"])
        damaged = cs["source_set"] != "id_test"
        img = (distort_for_val(clean, cs["path"], corr) if cs["source_set"] == "val_distorted"
               else hard_val_transform(clean, cs["path"], hard, lv, replacer) if damaged else clean)
        probs = predict(img, ids, mask)
        cf = {}
        if damaged:
            cf["clean"] = int(predict(clean, ids, mask).argmax())
        if fused:
            e_ids, e_mask = encode_note("", c["text"])
            cf["no_note"] = int(predict(img, e_ids, e_mask).argmax())
        lm = replacer.leaf_mask(cs["path"], img.size)
        if lm is not None:
            cf["leaf_only"] = int(predict(Image.composite(img, Image.new("RGB", img.size, (124, 124, 124)), lm), ids, mask).argmax())
        hyp, supported, fix = hypothesis(cf, cs["true"], damaged)
        top3 = np.argsort(-probs)[:3]
        cards.append(dict(case=k, source_set=cs["source_set"], path=cs["path"], true=names[cs["true"]], predicted=names[cs["pred"]],
                          confidence=float(probs.max()), top3={names[i]: float(probs[i]) for i in top3}, note=info["note"] if fused else None,
                          counterfactual_predictions={n: names[v] for n, v in cf.items()}, hypothesis=hyp, hypothesis_supported=supported,
                          proposed_fix=fix, fix_tried=False))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
        ax[0].imshow(clean), ax[0].set_title("source image", fontsize=8)
        ax[1].imshow(img), ax[1].set_title(f"{cs['source_set']} input", fontsize=8)
        ax[2].barh([names[i] for i in top3][::-1], probs[top3][::-1]), ax[2].set_title(f"true: {names[cs['true']]}", fontsize=8)
        for x in ax[:2]:
            x.axis("off")
        fig.tight_layout()
        fig.savefig(out / f"case_{k}.png", dpi=110)
        plt.close(fig)
    (out / "failure_cases.json").write_text(json.dumps(cards, indent=1))
    md = ["# Failure cases (hypotheses, not facts)", f"Model: {design} seed {a.seed}, temperature {T:.3f}. Reporting only; PlantDoc failures come from the field report.\n"]
    for x in cards:
        md += [f"## Case {x['case']} ({x['source_set']}): {x['true']} predicted as {x['predicted']} (confidence {x['confidence']:.2f})",
               f"* Counterfactual predictions: {x['counterfactual_predictions']}", f"* Hypothesis: {x['hypothesis']}",
               f"* Proposed fix (not tried): {x['proposed_fix']}\n"]
    (out / "failure_cases.md").write_text("\n".join(md))
    print("\n".join(md))
    if len(cards) < a.min_cases:
        raise SystemExit(f"only {len(cards)} distinct failure cases found; {a.min_cases} are required")


if __name__ == "__main__":
    main()
