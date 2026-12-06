"""Shortcut-learning checks on the ID-test subsample (Phase 4B). Reporting only. PlantDoc is not read.

Using the PlantVillage `segmented` leaf masks:
  leaf_removed        the leaf is painted flat grey, only the BACKGROUND is left: accuracy should fall to about chance (1/28 = 0.036);
                      a high accuracy would mean the model recognises the class from the background (a shortcut)
  background_removed  the background is painted flat grey, only the leaf is left
  grayscale           colour removed
  hue_shift           hue rotated by +0.25 (colour-cast reliance)
`a1_text_only` is already known to reach about 0.75 on lab notes; that is a property of the circular synthetic text, not a finding
about real farmers' notes.
Usage:  python -m src.shortcut --base <cfg.yaml> [--designs a0_image_only r2_bgmix_fused r1b_bgmix_image] [--smoke]
"""
import argparse

import pandas as pd
from PIL import Image

GREY = (124, 124, 124)


def masked(img: Image.Image, mask: Image.Image, keep: str) -> Image.Image:
    """keep='background': leaf painted grey; keep='leaf': background painted grey. `mask` is white where the leaf is."""
    grey = Image.new("RGB", img.size, GREY)
    return Image.composite(grey, img, mask) if keep == "background" else Image.composite(img, grey, mask)


def make_pre(kind: str, replacer):
    from torchvision.transforms import functional as TF

    def f(img, path):
        if kind == "grayscale":
            return img.convert("L").convert("RGB")
        if kind == "hue_shift":
            return TF.adjust_hue(img, 0.25)
        mask = replacer.leaf_mask(path, img.size)
        if mask is None:                                  # no mask for this image: leave it unchanged (counted by the caller)
            return img
        return masked(img, mask, "background" if kind == "leaf_removed" else "leaf")
    return f


def main():
    from .corruptions import load_corruption_config, load_hard_config, make_replacer
    from .data import prepare_data
    from .logits_inventory import hc_indices, load_model, load_temps
    from .plan import BASE_PATH, PLAN_PATH, experiment_config, load_plan
    from .stress import build_loader, multi_logits, row_metrics, subsample_test
    from .text import TextSource
    from .utils import results_dir
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE_PATH)
    ap.add_argument("--plan", default=PLAN_PATH)
    ap.add_argument("--designs", nargs="*", default=["a0_image_only", "r2_bgmix_fused", "r1b_bgmix_image"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--previous-results", default=None)
    a = ap.parse_args()
    from .stress import load_stress_config
    cfg, corr, hard, plan = load_stress_config(), load_corruption_config(), load_hard_config(), load_plan(a.plan)
    cfg0 = experiment_config(a.base, plan, a.designs[0], a.smoke, a.previous_results, pretrained=False)
    res = results_dir(cfg0)
    bundle = prepare_data(cfg0, verbose=False, plantdoc_listing=False)
    test = subsample_test(bundle.splits["test"], cfg)
    if a.smoke:
        test = test.iloc[:40]
    models, cfgs = {}, {}
    for d in a.designs:
        m, dev, c = load_model(d, a.seed, a.base, plan, a.smoke, a.previous_results)
        models[d], cfgs[d] = (m, dev), c
    replacer = make_replacer(bundle, corr["background_replacement"], test["path"], hard)
    missing = int(sum(replacer.leaf_mask(p, (8, 8)) is None for p in test["path"]))
    temps, hc = load_temps(res), hc_indices(res)
    ref = cfgs[a.designs[0]]
    text = TextSource(ref["text"], bundle.mapping, train=False)
    chance = 1.0 / bundle.num_classes
    rows = []
    for kind in ("clean", "leaf_removed", "background_removed", "grayscale", "hue_shift"):
        pre = None if kind == "clean" else make_pre(kind, replacer)
        lg, y = multi_logits(models, build_loader(bundle, ref, test, pre, text))
        for d in a.designs:
            rows.append(dict(condition=kind, design=d, seed=a.seed, chance_accuracy=chance, images_without_mask=missing,
                             **row_metrics(lg[d], y, temps.get(f"{d}@{a.seed}", 1.0), hc)))
    out = res / "shortcut"
    out.mkdir(exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "shortcut.csv", index=False)
    print(df[["condition", "design", "accuracy_before", "macro_f1_before", "chance_accuracy"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    lr = df[df["condition"] == "leaf_removed"]
    for _, r in lr.iterrows():
        flag = "possible BACKGROUND SHORTCUT" if r["accuracy_before"] > 3 * chance else "near chance"
        print(f"[shortcut] {r['design']}: accuracy with the leaf removed {r['accuracy_before']:.3f} (chance {chance:.3f}) -> {flag}")


if __name__ == "__main__":
    main()
