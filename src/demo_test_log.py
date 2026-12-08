"""Run real image files and degraded copies of them through the demo engine and write docs/demo_test_log.md (Phase 5, final).

    python -m src.demo_test_log --bundle demo_bundle --pv-root <PlantVillage color folder> --workdir <scratch folder> --out docs/demo_test_log.md

The photos are PlantVillage TEST images (the ones that exist in the local copy). Degraded copies (heavy blur, very dark, glare, strong colour cast,
tiny size, wrong note) are written to --workdir as JPEG files and read back from disk, like an upload. Non-leaf pictures (a plain wall, a drawing,
random noise) are made here. Every row is the engine's real output for that file; nothing is edited by hand and no case is hidden. This script does not
touch PlantDoc and never loads the shifted-set code.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

WRONG_NOTE = "my tomato plants have large dark water-soaked patches on the leaves that spread fast after rain"


def degrade(img: Image.Image, kind: str) -> Image.Image:
    a = img.convert("RGB")
    if kind == "heavy blur":
        return a.filter(ImageFilter.GaussianBlur(14))
    if kind == "very dark":
        return ImageEnhance.Brightness(a).enhance(0.1)
    if kind in ("glare (mild)", "glare (strong)"):
        x = np.asarray(a).astype(np.float32)
        h, w = x.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        gain = 1.0 if kind == "glare (mild)" else 2.5                         # strong: a large saturated white patch
        blob = np.clip(gain * np.exp(-(((xx - 0.65 * w) / (0.28 * w)) ** 2 + ((yy - 0.35 * h) / (0.28 * h)) ** 2)), 0, 1)[..., None]
        return Image.fromarray(np.clip(x * (1 - blob) + 255 * blob, 0, 255).astype("uint8"))
    if kind == "colour cast":
        x = np.asarray(a).astype(np.float32) * np.array([1.6, 0.6, 0.35])
        return Image.fromarray(np.clip(x, 0, 255).astype("uint8"))
    if kind == "tiny (48 px)":
        return a.resize((48, 48))
    return a


def non_leaf(kind: str, size=256) -> Image.Image:
    rng = np.random.RandomState(1)
    if kind == "plain wall":
        return Image.fromarray(np.clip(np.full((size, size, 3), (205, 198, 190)) + rng.normal(0, 3, (size, size, 3)), 0, 255).astype("uint8"))
    if kind == "random noise":
        return Image.fromarray((rng.rand(size, size, 3) * 255).astype("uint8"))
    im = Image.new("RGB", (size, size), (90, 140, 200))                     # a drawing: sky, sun, house
    d = ImageDraw.Draw(im)
    d.rectangle([0, 170, size, size], fill=(70, 160, 70)), d.ellipse([190, 20, 240, 70], fill=(250, 220, 40))
    d.rectangle([70, 110, 170, 190], fill=(180, 60, 50)), d.polygon([(60, 110), (120, 60), (180, 110)], fill=(90, 40, 30))
    return im


def pick_photos(res, pv_root, per_class=1):
    test = pd.read_csv(Path(res) / "splits" / "test.csv")
    test = test[[(Path(pv_root) / p).exists() for p in test["path"]]]
    return test.groupby("class_name").head(per_class)


def run(bundle, pv_root, workdir, res="results"):
    from app.engine import Engine
    eng = Engine(bundle)
    mid = list(eng.models())
    notes = pd.read_csv(Path(res) / "text" / "notes_test_full.csv").set_index("path") if (Path(res) / "text" / "notes_test_full.csv").exists() else None
    classes = {c["name"] for c in json.loads((Path(bundle) / "classes.json").read_text())}
    work = Path(workdir)
    work.mkdir(parents=True, exist_ok=True)
    cases = []                                                              # (case label, file, note, true class or None, kind)
    for r in pick_photos(res, pv_root).itertuples():
        base = Image.open(Path(pv_root) / r.path).convert("RGB")
        stem = r.class_name.replace("___", "_").replace(" ", "_")
        truth = r.class_name if r.class_name in classes else None
        right = str(notes.loc[r.path, "note"]) if notes is not None and r.path in notes.index else ""
        for kind in ("original", "heavy blur", "very dark", "glare (mild)", "glare (strong)", "colour cast", "tiny (48 px)", "wrong note"):
            f = work / f"{stem}__{kind.replace(" (", "_").replace(")", "").replace(" ", "_")}.jpg"
            degrade(base, kind).save(f, quality=90)
            cases.append((f"{r.class_name} / {kind}", f, WRONG_NOTE if kind == "wrong note" else right, truth, kind))
        f = work / f"{stem}__no_note.jpg"
        base.save(f, quality=90)
        cases.append((f"{r.class_name} / original, empty note", f, "", truth, "empty note"))
    for kind in ("plain wall", "drawing", "random noise"):
        f = work / f"nonleaf_{kind.replace(' ', '_')}.jpg"
        non_leaf(kind).save(f, quality=90)
        cases.append((f"non-leaf: {kind}", f, "", None, "non-leaf"))
    rows = []
    for label, f, note, truth, kind in cases:
        img = Image.open(f)
        for m in mid:
            o = eng.predict(img, note, m)
            rows.append(dict(case=label, kind=kind, model=m, truth=truth or "(not a known class)", predicted=o["top3"][0]["name"], confidence=o["confidence"], status=o["status"],
                             reasons="; ".join(o["reasons"]), quality_ok=o["quality"]["ok"], quality_flags=", ".join(o["quality"]["failed"]) or "none", note_used=o["note_used"], ms=o["timing_ms"]["total"]))
    return pd.DataFrame(rows), eng


def timings(bundle, n=10):
    """Fresh engine, so the first call of each option includes loading its weights (what a user waits for after choosing it)."""
    from app.engine import Engine
    eng = Engine(bundle)
    img = Image.open(next(Path(bundle).glob("examples/*.jpg")))
    out = []
    for m in eng.models():
        t0 = time.perf_counter()
        eng.predict(img, "", m)
        first = (time.perf_counter() - t0) * 1000
        ts = []
        for _ in range(n):
            ts.append(eng.predict(img, "", m)["timing_ms"]["total"])
        out.append(dict(model=m, first_call_ms=first, median_ms=float(np.median(ts)), p90_ms=float(np.percentile(ts, 90)), runs=n))
    return pd.DataFrame(out)


def streamlit_startup(bundle, port=8597, limit=60.0):
    """Start the real `streamlit run` server (headless) and measure how long until its health check answers. A page is only run when a browser connects."""
    import os
    import subprocess
    import sys
    import urllib.request
    env = dict(os.environ, DEMO_BUNDLE=str(bundle))
    t0 = time.perf_counter()
    proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app/streamlit_app.py", "--server.headless", "true", "--server.port", str(port),
                             "--browser.gatherUsageStats", "false"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ready = None
    try:
        while time.perf_counter() - t0 < limit:
            try:
                if urllib.request.urlopen(f"http://localhost:{port}/_stcore/health", timeout=1).read().strip() == b"ok":
                    ready = time.perf_counter() - t0
                    break
            except Exception:
                time.sleep(0.25)
    finally:
        proc.terminate()
        proc.wait(timeout=10)
    return ready


def app_check(bundle):
    """Drive the real app script with Streamlit's test runner: the example picker replaces the upload widget (the test runner cannot upload files)."""
    import os
    from streamlit.testing.v1 import AppTest
    os.environ["DEMO_BUNDLE"] = str(bundle)
    app = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
    t0 = time.perf_counter()
    at = AppTest.from_file(app, default_timeout=180).run()
    cold = (time.perf_counter() - t0) * 1000
    rows = [dict(step="first page load (no photo), cold start", model="-", ok=not at.exception, ms=cold, shows="limits and example picker" if not at.exception else str(at.exception)[:80])]
    for opt in at.radio[0].options:
        at = AppTest.from_file(app, default_timeout=180).run()
        at.radio[0].set_value(opt)
        at.selectbox[0].select_index(1)
        t = time.perf_counter()
        at.run()
        ms = (time.perf_counter() - t) * 1000
        txt = " ".join(m.value for m in list(at.subheader) + list(at.markdown) + list(at.success) + list(at.warning) + list(at.error) + list(at.info))
        rows.append(dict(step="pick example 1, no note", model=opt, ok=not at.exception and ("ANSWER" in txt or "NOT SURE" in txt), ms=ms,
                         shows="ANSWER" if "ANSWER" in txt else ("NOT SURE" if "NOT SURE" in txt else "no result text")))
        at.checkbox[0].set_value(True)
        t = time.perf_counter()
        at.run()
        ms = (time.perf_counter() - t) * 1000
        rows.append(dict(step="same, with the explanation switched on", model=opt, ok=not at.exception, ms=ms,
                         shows=("explanation message: " + " ".join(m.value for m in at.info)[:90]) if at.info else "map drawn (no message)"))
    return pd.DataFrame(rows)


def md(df: pd.DataFrame) -> str:
    d = df.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda v: f"{v:.3f}" if c == "confidence" else f"{v:.0f}")
    return "| " + " | ".join(d.columns) + " |\n|" + "---|" * len(d.columns) + "\n" + "\n".join("| " + " | ".join(str(v).replace("|", "/") for v in r) + " |" for r in d.itertuples(index=False)) + "\n"


def summary(df: pd.DataFrame) -> str:
    leaf = df[df["truth"] != "(not a known class)"]
    wrong = leaf[(leaf["status"] == "ANSWER") & (leaf["predicted"] != leaf["truth"])]
    silent = df[(df["kind"] == "non-leaf") & (df["status"] == "ANSWER")]
    lines = ["## Summary of what happened (counted from the table below)\n"]
    for m, g in df.groupby("model", sort=False):
        lg = g[g["truth"] != "(not a known class)"]
        nl = g[g["kind"] == "non-leaf"]
        lines.append(f"- **{m}**: {len(lg)} leaf cases; answered {int((lg['status'] == 'ANSWER').sum())}, said NOT SURE {int((lg['status'] != 'ANSWER').sum())}; "
                     f"answered AND wrong {int(((lg['status'] == 'ANSWER') & (lg['predicted'] != lg['truth'])).sum())}. Non-leaf pictures ({len(nl)}): answered {int((nl['status'] == 'ANSWER').sum())}, NOT SURE {int((nl['status'] != 'ANSWER').sum())}.")
    lines.append(f"\nConfident-and-wrong rows (answered, wrong class, known class): {len(wrong)}. Non-leaf pictures that got an ANSWER: {len(silent)}.\n")
    qd = df[(df["kind"].isin(["heavy blur", "very dark", "glare (mild)", "glare (strong)", "tiny (48 px)"]))]
    lines.append(f"Photo-quality check on the 5 damaged-photo types (blur, dark, two glare strengths, tiny): it raised a warning on {int((~qd['quality_ok']).sum())} of {len(qd)} rows. "
                 f"Of those {len(qd)} damaged-photo rows the demo still gave an ANSWER on {int((qd['status'] == 'ANSWER').sum())}. The quality panel is always shown in the app; "
                 "'photo quality too low' is added to the reasons only when the answer is already NOT SURE, and it never changes the answer.\n")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="demo_bundle")
    ap.add_argument("--pv-root", required=True)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="docs/demo_test_log.md")
    a = ap.parse_args()
    df, eng = run(a.bundle, a.pv_root, a.workdir, a.results)
    tm = timings(a.bundle)
    startup = streamlit_startup(a.bundle)
    app = app_check(a.bundle)
    th = json.loads((Path(a.bundle) / "quality_thresholds.json").read_text())
    models = {k: v["label"] for k, v in eng.models().items()}
    text = ("# Demo test log\n\nWritten by `python -m src.demo_test_log`. Every row is the real output of the demo engine (`app/engine.py`) for one image file on this laptop (CPU only). "
            "The photos are PlantVillage TEST images that exist in the local partial copy of the dataset; degraded copies were made here, saved as JPEG and read back from disk. "
            "No PlantDoc image is used. The frozen thresholds were not changed.\n\n"
            "Models: " + "; ".join(f"`{k}` = {v}" for k, v in models.items()) + ".\n\n"
            f"Photo-quality limits in this bundle (`demo_bundle/quality_thresholds.json`): blur below {th['blur_min']:.1f}, brightness below {th['dark_min']:.1f}, glare above {th['glare_max']:.2f}, shorter side below {th['min_side']} px.\n\n"
            + "## Start-up and the app code path\n\n"
            + (f"The real server (`streamlit run app/streamlit_app.py`, headless) answered its health check after {startup:.1f} s; the target is 30 s. " if startup is not None else "The real server did not answer its health check within 60 s. ")
            + "The model weights are loaded when the first photo is processed, not at start-up. The browser upload widget cannot be driven by this test runner, so the example picker stands in for it (the same code runs after the image is chosen).\n\n"
            + md(app) + "\n" + summary(df) + "\n## Time per photo (this laptop, CPU, one photo, empty note; first_call_ms includes loading the weights)\n\n" + md(tm) + "\n## Every case (the first photo of each model also pays for loading its weights, so its ms is higher)\n\n" + md(df.drop(columns=["kind"])))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text)
    df.to_csv(Path(a.workdir) / "demo_test_rows.csv", index=False)
    print(f"wrote {a.out}: {len(df)} rows")


if __name__ == "__main__":
    main()
