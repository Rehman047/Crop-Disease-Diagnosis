"""Inference engine for the demo. No Streamlit here: the app and the tests use the same class.

Reads ONLY a demo bundle (see src/export_demo.py): weights, per-member temperature, bias b, threshold tau, class list, quality thresholds.
Nothing is tuned here. Order of operations is the frozen one:  logits -> / T (per member) -> average -> bias b on high-cost classes -> tau.
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

from src.calibrate import softmax
from src.data import build_transforms
from src.hc_adjust import apply_bias
from src.ood import ood_scores
from src.selective import disagreement_score
from src.text import encode_note

MIN_SIDE = 128      # tiny-image rule: a fixed size limit, not fitted from data
GLARE_FLOOR = 0.05  # the glare threshold is never below 5% near-white pixels (assumption, see README)


# ---------------------------------------------------------------------------------------------- photo quality (no training)
def open_image(src) -> Image.Image:
    """Open an uploaded file (path or file-like) and read all of it now. A file that is not an image, or is cut short, gives a ValueError with a plain message
    (instead of a stack trace in the page)."""
    try:
        img = Image.open(src)
        img.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, SyntaxError) as e:
        raise ValueError("This file could not be read as a picture (it may not be an image, or the upload was cut short). Please choose a JPG or PNG leaf photo.") from e
    if min(img.size) < 1:
        raise ValueError("The picture has no pixels. Please choose another file.")
    return img


def quality_metrics(img: Image.Image) -> dict:
    """blur = variance of the Laplacian, brightness = mean grey level, glare = share of near-white pixels, min_side in pixels.
    Measured on a copy shrunk to at most 256 px so a 12-megapixel phone photo and a 256-px dataset image are comparable."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    small = rgb.copy()
    small.thumbnail((256, 256))
    g = np.asarray(small.convert("L"), dtype=np.float32)
    if min(g.shape) >= 3:
        lap = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4 * g[1:-1, 1:-1]
        blur = float(lap.var())
    else:
        blur = 0.0
    return dict(blur=blur, brightness=float(g.mean()), glare=float((g >= 250).mean()), min_side=int(min(w, h)))


def fit_quality_thresholds(metrics: list) -> dict:
    """Set ONCE from clean ID-validation images: 5th percentile of blur and of brightness; 95th percentile of the glare share."""
    arr = {k: np.array([m[k] for m in metrics], dtype=float) for k in ("blur", "brightness", "glare")}
    return dict(blur_min=float(np.percentile(arr["blur"], 5)), dark_min=float(np.percentile(arr["brightness"], 5)),
                glare_max=float(max(np.percentile(arr["glare"], 95), GLARE_FLOOR)), min_side=MIN_SIDE, n_images=len(metrics),
                rule="blur and darkness: 5th percentile of clean ID-validation images; glare: 95th percentile (floor 0.05); size: fixed 128 px")


def check_quality(m: dict, th: dict) -> dict:
    """{'checks': {name: {ok, value, limit, text}}, 'ok': bool, 'suggestion': str}. A warning only: it never changes the prediction."""
    checks = {
        "blur": dict(ok=m["blur"] >= th["blur_min"], value=m["blur"], limit=th["blur_min"], text="sharp enough" if m["blur"] >= th["blur_min"] else "blurry"),
        "darkness": dict(ok=m["brightness"] >= th["dark_min"], value=m["brightness"], limit=th["dark_min"],
                         text="bright enough" if m["brightness"] >= th["dark_min"] else "too dark"),
        "glare": dict(ok=m["glare"] <= th["glare_max"], value=m["glare"], limit=th["glare_max"],
                      text="no strong glare" if m["glare"] <= th["glare_max"] else "overexposed or glare"),
        "size": dict(ok=m["min_side"] >= th["min_side"], value=m["min_side"], limit=th["min_side"],
                     text="large enough" if m["min_side"] >= th["min_side"] else "image too small")}
    ok = all(c["ok"] for c in checks.values())
    bad = [n for n, c in checks.items() if not c["ok"]]
    return dict(checks=checks, ok=ok, failed=bad,
                suggestion="" if ok else "Retake the photo: " + ", ".join(checks[n]["text"] for n in bad) + ". Hold the camera steady, use daylight, fill the frame with one leaf.")


# ---------------------------------------------------------------------------------------------- "not sure" decision
def decide(max_p: float, disagreement, plan: dict, quality_ok: bool = True, energy=None) -> tuple:
    """(status, reasons). Frozen thresholds only. A bad photo is named as a reason ONLY when the answer is already 'not sure'."""
    tau = plan["tau"]
    reasons = []
    if max_p < tau["max_softmax"]:
        reasons.append("low confidence")
    if disagreement is not None and "member_disagreement" in tau and disagreement < tau["member_disagreement"]:
        reasons.append("members disagree")
    if energy is not None and plan.get("energy_threshold") is not None and energy < plan["energy_threshold"]:
        reasons.append("energy score says out-of-distribution")
    if reasons and not quality_ok:
        reasons.insert(0, "photo quality too low")
    return ("NOT SURE" if reasons else "ANSWER"), reasons


def member_probs(views: list, T: float) -> np.ndarray:
    """softmax(logits / T) of each view (plain, and flipped when the plan uses flip TTA), averaged AFTER T."""
    return np.mean([softmax(np.asarray(v, dtype=np.float64)[None], T)[0] for v in views], axis=0)


def combine_members(probs: list, bias_b: float, hc_idx: list) -> np.ndarray:
    """Average the members' probabilities, then add the high-cost bias b (log-space) and renormalise."""
    return apply_bias(np.mean(probs, axis=0)[None], hc_idx, bias_b)[0]


# ---------------------------------------------------------------------------------------------- models
class Member:
    def __init__(self, model, spec: dict):
        self.model, self.spec = model, spec
        self.size = spec["cfg"]["image_size"]
        self.tf = build_transforms(self.size, False)         # the same eval transform as training
        self.text_cfg = spec["cfg"]["text"]
        self.cam = None

    def logits(self, x, ids, mask, flip: bool) -> list:
        """Raw logits of the plain view (and of the flipped view when flip)."""
        views = [x, torch.flip(x, dims=[3])] if flip else [x]
        outs = []
        for v in views:
            with torch.no_grad():
                o = self.model(v, ids, mask)
            outs.append((o[0] if isinstance(o, tuple) else o).float()[0].numpy())
        return outs


def _sha1(path) -> str:
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


class Engine:
    def __init__(self, bundle_dir="demo_bundle"):
        self.dir = Path(bundle_dir)
        bj = self.dir / "bundle.json"
        if not bj.exists():
            raise FileNotFoundError(f"{bj} not found. Build the bundle first: python -m src.export_demo (see README, 'Demo').")
        self.bundle = json.loads(bj.read_text())
        self.classes = self.bundle["classes"]
        self.hc_idx = [c["id"] for c in self.classes if c["high_cost"]]
        self.thresholds = json.loads((self.dir / "quality_thresholds.json").read_text())
        self._loaded = {}

    def models(self) -> dict:
        return self.bundle["models"]

    def _load_member(self, spec: dict) -> Member:
        path = self.dir / spec["file"]
        if _sha1(path) != spec["sha1"]:
            raise RuntimeError(f"{spec['file']} does not match the hash in bundle.json: rebuild the bundle.")
        if spec["int8"]:
            from src.quantize import load_int8
            return Member(load_int8(path), spec)
        from src.model import MultimodalClassifier
        cfg = spec["cfg"]
        m = MultimodalClassifier(len(self.classes), dict(model=dict(cfg["model"], pretrained=False), text=cfg["text"]))
        m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return Member(m.eval(), spec)

    def load(self, model_id: str) -> list:
        if model_id not in self._loaded:
            self._loaded[model_id] = [self._load_member(s) for s in self.models()[model_id]["members"]]
        return self._loaded[model_id]

    # -- used by the exporter's parity check and the tests: one member, tokens given directly -------------------------------
    def member_logits(self, model_id: str, k: int, image: Image.Image, ids, mask, flip: bool = False):
        mem = self.load(model_id)[k]
        x = mem.tf(image.convert("RGB"))[None]
        return mem.logits(x, ids[None], mask[None], flip)

    def predict(self, image: Image.Image, note: str, model_id: str, explain: bool = False) -> dict:
        """note may be empty. Returns a plain dict (see keys below); times are milliseconds measured on THIS machine."""
        t0 = time.perf_counter()
        plan, members = self.models()[model_id], self.load(model_id)
        img = ImageOps.exif_transpose(image).convert("RGB")
        quality = check_quality(quality_metrics(img), self.thresholds)
        t1 = time.perf_counter()
        per_member, energies = [], []
        for mem in members:
            ids, mask = encode_note(note or "", mem.text_cfg)
            views = mem.logits(mem.tf(img)[None], ids[None], mask[None], plan["tta_flip"])
            per_member.append(member_probs(views, mem.spec["T"]))
            energies.append(float(ood_scores(np.mean(views, axis=0)[None].astype(np.float64), mem.spec["T"])["energy"][0]))
        probs = combine_members(per_member, plan["b"], self.hc_idx)
        t2 = time.perf_counter()
        order = np.argsort(-probs)
        top3 = [dict(id=int(i), name=self.classes[i]["name"], readable=self.classes[i]["readable"], prob=float(probs[i])) for i in order[:3]]
        dis = float(disagreement_score([np.asarray(p)[None] for p in per_member])[0]) if len(per_member) > 1 else None
        energy = float(np.mean(energies)) if plan.get("energy_threshold") is not None else None   # no threshold in the plan -> no OOD flag
        status, reasons = decide(float(probs.max()), dis, plan, quality["ok"], energy)
        out = dict(model_id=model_id, label=plan["label"], group=plan["group"], status=status, reasons=reasons, confidence=float(probs.max()),
                   top3=top3, pred_id=int(order[0]), readable=self.classes[order[0]]["readable"], high_cost=bool(self.classes[order[0]]["high_cost"]),
                   quality=quality, disagreement=dis, note_used=bool(note and note.strip()) and any(m.model.has_text for m in members),
                   cam=None, cam_message="")
        if explain:
            out["cam"], out["cam_message"] = self._cam(members, img, note, int(order[0]))
        t3 = time.perf_counter()
        out["timing_ms"] = dict(quality=(t1 - t0) * 1000, model=(t2 - t1) * 1000, explain=(t3 - t2) * 1000, total=(t3 - t0) * 1000)
        return out

    def _cam(self, members, img, note, class_id: int):
        """Grad-CAM of the first FP32 member for the answered class (image branch). cuDNN is switched off inside src.explain.GradCAM."""
        from src.explain import GradCAM, eval_leaf_tf
        mem = next((m for m in members if not m.spec["int8"]), None)
        if mem is None:
            return None, "The explanation needs gradients, so it is not available for the INT8 model."
        if mem.cam is None:
            mem.cam = GradCAM(mem.model)
        ids, mask = encode_note(note or "", mem.text_cfg)
        x = mem.tf(img)[None]
        cm, _ = mem.cam(x, ids[None], mask[None], class_idx=torch.tensor([class_id]), size=(mem.size, mem.size))
        base = np.asarray(eval_leaf_tf(mem.size)(img))
        return dict(base=base, cam=cm[0].numpy(), member=mem.spec["design"]), ""
