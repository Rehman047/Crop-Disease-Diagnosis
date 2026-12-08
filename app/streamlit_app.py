"""Crop disease demo. Runs offline on a CPU laptop:   streamlit run app/streamlit_app.py
The bundle folder is read from the DEMO_BUNDLE environment variable (default: demo_bundle). Uploaded photos are processed in memory only."""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from app.engine import Engine, open_image

BUNDLE = Path(os.environ.get("DEMO_BUNDLE", ROOT / "demo_bundle"))
EXAMPLE_NOTES = ["tomato, leaves have dark spots with yellow rings, started on the lower leaves after rain",
                 "potato plant, brown patches spreading from the leaf edge, wet weather this week",
                 "apple tree, orange-brown spots on the upper side of the leaves"]
EXT_SENTENCE = ("Field-adapted extension: this model was fine-tuned on a field-photo training slice and goes beyond the brief's rule that field "
                "photos are never used for training or tuning; its numbers come from a held-out test slice and are labelled as an extension.")
NOTE_SENTENCE = ("The note channel was trained on synthetic notes written by code, and it mostly confirms what the image shows"
                 "{effect}. Do not expect a note to correct a wrong image reading.")

st.set_page_config(page_title="Crop disease demo", layout="wide")


@st.cache_resource(show_spinner="Loading models...")
def get_engine(path: str) -> Engine:
    return Engine(path)


def load_json(name):
    p = BUNDLE / name
    return json.loads(p.read_text()) if p.exists() else None


def bar_chart(top3, uncertain: bool):
    df = pd.DataFrame({"probability": [t["prob"] for t in top3]}, index=[t["readable"] for t in top3])
    st.bar_chart(df, horizontal=True, height=170)
    if uncertain:
        st.caption("These are the model's best guesses, shown because it is NOT SURE. Do not rely on them.")


def show_result(r: dict, title: str = ""):
    if title:
        st.markdown(f"**{title}**")
    if r["status"] == "ANSWER":
        st.success(f"ANSWER: {r['readable']}  |  calibrated confidence {100 * r['confidence']:.0f}%")
    else:
        st.warning(f"NOT SURE: {'; '.join(r['reasons'])}  |  best guess {r['readable']} at {100 * r['confidence']:.0f}%")
    if r["high_cost"] and r["status"] == "ANSWER":
        st.error("High-cost disease: confirm with an agronomist before acting.")
    elif r["high_cost"]:
        st.error("The best guess is a high-cost disease: ask an agronomist to confirm.")
    bar_chart(r["top3"], r["status"] != "ANSWER")


def quality_panel(q: dict):
    cols = st.columns(4)
    for col, (name, c) in zip(cols, q["checks"].items()):
        (col.success if c["ok"] else col.warning)(f"{name}: {c['text']}")
    if not q["ok"]:
        st.warning(q["suggestion"])


def limits_panel(eng: Engine):
    lim = load_json("limits.json") or {}
    st.subheader("Limits (please read)")
    bullets = ["Trained on lab photos (PlantVillage): plain backgrounds, one leaf per picture. Real field photos are harder.",
               "Colour casts, heavy blur and glare make the model worse; the numbers below come from the project's stress tests."]
    s, sc, n = lim.get("stress"), lim.get("shortcut"), lim.get("note")
    if s and s.get("seen_sev1") is not None:
        h1, h5 = s.get("held-out_sev1"), s.get("held-out_sev5")
        bullets.append(f"Stress test ({s['design']}): macro F1 on corruption types not used in training is "
                       f"{h1:.2f} at severity 1 and {h5:.2f} at severity 5." if h1 is not None and h5 is not None else "Stress numbers: not available.")
    else:
        bullets.append("Stress numbers: not available in this bundle.")
    if sc and "clean" in sc:
        rest = ", ".join(f"{k.replace('_', ' ')} {v:.2f}" for k, v in sc.items() if k not in ("clean", "design", "source"))
        bullets.append(f"Shortcut checks ({sc['design']}, macro F1): clean {sc['clean']:.2f}; {rest}.")
    bullets.append(NOTE_SENTENCE.format(effect=(f" (removing the note changed accuracy by {n['change_points']:+.1f} points in the stress test)" if n else "")))
    bullets.append("This is not a substitute for an agronomist.")
    for b in bullets:
        st.markdown("- " + b)


def speed_tab(eng: Engine, r: dict):
    entry = eng.models()[r["model_id"]]
    t = r["timing_ms"]
    st.metric("This machine, this photo (quality + model)", f"{t['quality'] + t['model']:.0f} ms")
    st.caption(f"Model step {t['model']:.0f} ms, quality check {t['quality']:.0f} ms, explanation {t['explain']:.0f} ms (only when switched on). First call is slower (warm-up).")
    b = entry.get("benchmark")
    if b:
        st.write(f"Benchmark session (a different machine: {b['cpu_model']}, 1 thread): {b['cpu_ms_t1']:.0f} ms. Source: {b['source']}.")
    else:
        st.write("Benchmark session number: not benchmarked.")
    p = entry.get("params_m")
    st.write(f"Parameters: {p:.2f} M" if p else "Parameters: not available.")


def main():
    st.title("Leaf photo + short note: disease diagnosis with a 'not sure' option")
    try:
        eng = get_engine(str(BUNDLE))
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()
    models = eng.models()
    with st.sidebar:
        st.header("Model")
        mid = st.radio("Choose the model", list(models), format_func=lambda k: models[k]["label"])
        explain = st.checkbox("Show explanation (Grad-CAM)", value=False)
        compare = st.checkbox("Compare with image only (no note)", value=False)
        with st.expander("About"):
            st.write("Track C project: a leaf photo and an optional short note give a disease class, a calibrated confidence and a 'not sure' answer. "
                     "Temperatures, thresholds and ensemble members come from the frozen plans; nothing was tuned for this demo. "
                     "Nothing is uploaded or stored: photos are processed in memory.")
            st.write("Bundle built from git commit: " + str(eng.bundle.get("built_from_git_commit")))
        if models[mid]["extension"]:
            st.info(EXT_SENTENCE + (" Its note channel was trained on crop-only notes (symptom words would leak the label), so only the crop name in a note is meaningful."
                                    if any("fused" in m["design"] for m in models[mid]["members"]) else ""))
        else:
            st.caption("Lab-only model: never trained or tuned on field photos.")

    left, right = st.columns([1, 1.3])
    with left:
        up = st.file_uploader("Upload a leaf photo", type=["jpg", "jpeg", "png"])
        ex = load_json("examples.json") or []
        pick = st.selectbox("...or pick an example (PlantVillage test split)", ["(none)"] + [f"{i + 1}. {e['crop']}: {e['condition']}" for i, e in enumerate(ex)])
        if "note" not in st.session_state:
            st.session_state["note"] = ""
        c = st.columns(3)
        for i, text in enumerate(EXAMPLE_NOTES):
            c[i].button(f"Example note {i + 1}", on_click=lambda t=text: st.session_state.update(note=t))
        note = st.text_area("Short note (optional)", key="note", height=90, placeholder="what you see, which crop, how long")
        if note.strip():
            st.caption("Notes are optional. " + NOTE_SENTENCE.format(effect=""))
        image = None
        try:
            if up is not None:
                image = open_image(up)
            elif pick != "(none)":
                image = open_image(BUNDLE / ex[int(pick.split(".")[0]) - 1]["file"])
                st.caption(f"Example image: {ex[int(pick.split('.')[0]) - 1]['licence']}")
        except ValueError as e:
            st.error(str(e))
            image = None
        if image is not None:
            st.image(image, caption="your photo", width="stretch")
    with right:
        if image is None:
            st.info("Upload a photo or pick an example to begin.")
        else:
            r = eng.predict(image, note, mid, explain=explain)
            t_res, t_exp, t_speed = st.tabs(["Result", "Explanation", "Speed and size"])
            with t_res:
                if compare:
                    r0 = eng.predict(image, "", mid)
                    a, b = st.columns(2)
                    with a:
                        show_result(r, "With your note" if note.strip() else "With your note (none given)")
                    with b:
                        show_result(r0, "Image only")
                else:
                    show_result(r)
                quality_panel(r["quality"])
            with t_exp:
                if not explain:
                    st.info("Switch on 'Show explanation' in the sidebar.")
                elif r["cam"] is None:
                    st.info(r["cam_message"])
                else:
                    base, cam = r["cam"]["base"], r["cam"]["cam"]
                    import matplotlib
                    heat = (matplotlib.colormaps["jet"](cam)[..., :3] * 255).astype(np.uint8)
                    st.image(((0.55 * base + 0.45 * heat)).astype(np.uint8), caption=f"Grad-CAM of {r['cam']['member']} for '{r['readable']}'", width=320)
                    st.caption("This shows where the model looked; it is not proof of cause.")
            with t_speed:
                speed_tab(eng, r)
    st.divider()
    limits_panel(eng)


main()
