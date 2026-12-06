"""A tiny fake `results/` tree for Phase 4B pipeline tests: split files, class mapping, benchmark and SAVED LOGITS made from
random numbers (no model, no images). Meaningless numbers; used only to exercise code. Never copied into results/."""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

CLASSES = ["tomato___late blight", "potato___late blight", "tomato___healthy", "corn___rust", "apple___scab", "grape___black rot"]
SINGLES = ["a1_image_text_full", "a0_image_only", "r1a_photometric_image", "r1b_bgmix_image", "r2_bgmix_fused",
           "q2_int8_a1_image_text_full", "e1_distill_mobilenet"]


def make_logits(rng, labels, quality: float, scale: float = 3.0):
    C = len(CLASSES)
    z = rng.randn(len(labels), C) * 1.0
    z[np.arange(len(labels)), labels] += quality
    return (z * scale / 2).astype(np.float32)


def make(root: Path, n_val: int = 240, n_test: int = 120, seeds=(42, 123, 456), designs=SINGLES, quality=None) -> Path:
    rng = np.random.RandomState(0)
    (root / "splits").mkdir(parents=True, exist_ok=True)
    (root / "efficiency").mkdir(exist_ok=True)
    pd.DataFrame(dict(class_id=range(len(CLASSES)), class_name=CLASSES)).to_csv(root / "class_mapping.csv", index=False)
    splits = {}
    for name, n in (("val", n_val), ("test", n_test)):
        labels = np.arange(n) % len(CLASSES)
        paths = [f"{CLASSES[l]}/{name}_{i}.jpg" for i, l in enumerate(labels)]
        pd.DataFrame(dict(path=paths, label=labels)).to_csv(root / "splits" / f"{name}.csv", index=False)
        splits[name] = (np.array(paths), labels)
    bench = []
    for k, d in enumerate(designs):
        q = (quality or {}).get(d, 2.5 + 0.2 * (k % 3))
        for s in seeds:
            for tag, split, drop in (("id_val", "val", 0.0), ("id_test", "test", 0.0), ("val_distorted", "val", 0.8), ("val_hard", "val", 1.4)):
                paths, labels = splits[split]
                base = make_logits(rng, labels, q - drop)
                flip = base + rng.randn(*base.shape).astype(np.float32) * 0.3
                for suffix, lg in (("", base), ("_flip", flip)):
                    f = root / "runs" / d / f"seed_{s}" / f"logits_{tag}{suffix}.npz"
                    f.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(f, logits=lg, labels=labels, paths=paths)
        bench.append(dict(design=d, params_m=4.0 + k, cpu_ms_t1_mean=20.0 + 10 * k, size_mb=10.0))
    pd.DataFrame(bench).to_csv(root / "efficiency" / "benchmark.csv", index=False)
    return root
