"""Models for Phase 2: image trunk, text encoder, and the three fusion strategies.

Image trunks (torchvision, ImageNet weights, selected by name in the config):
  efficientnet_b0 (default, Tan & Le 2019), mobilenet_v3_small (Howard et al. 2019), resnet18 (He et al. 2016).

One class covers every modality, so each ablation is a config change:
  modality = image | text | both
  fusion   = concat | late | cross_attention      (used only when modality = both)

For modality=image the parameter names are identical to the Phase 1 ImageClassifier (features.*, classifier.*),
so the Phase 1 baseline checkpoints still load.

forward(images, text_ids, text_mask) returns (logits, features). With return_extras=True it also returns a dict of
extra outputs (per-head logits, late-fusion weight, attention map) for the Phase 3-4 analyses.
"""
import copy
import time

import torch
import torch.nn as nn
from torchvision import models

from .text import TextEncoder


def build_trunk(name: str, pretrained: bool):
    """Return (feature-map trunk, channels). The trunk maps images to a (B, C, H, W) feature map."""
    if name == "efficientnet_b0":
        net = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        return net.features, net.classifier[1].in_features                  # 1280 channels
    if name == "mobilenet_v3_small":
        net = models.mobilenet_v3_small(
            weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
        return net.features, net.classifier[0].in_features                  # 576 channels
    if name == "resnet18":
        net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        trunk = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool,
                              net.layer1, net.layer2, net.layer3, net.layer4)
        return trunk, net.fc.in_features                                    # 512 channels
    raise ValueError(f"Unknown backbone {name!r}; choose efficientnet_b0 | mobilenet_v3_small | resnet18")


def _mlp(in_dim: int, hidden: int, out_dim: int, dropout: float) -> nn.Sequential:
    """Small fusion classifier. One hidden layer is enough for the two inputs to interact."""
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, out_dim))


class MultimodalClassifier(nn.Module):
    """Image trunk and/or text encoder, combined by the chosen fusion strategy.

    concat          : [pooled image ; text vector] -> MLP -> logits (feature-level fusion)
    late            : image head and text head, logits mixed by a learned weight (decision-level fusion)
    cross_attention : the text vector queries the image feature-map tokens; the output joins the text vector -> MLP
    """

    def __init__(self, num_classes: int, cfg: dict):
        super().__init__()
        m, t = cfg["model"], cfg.get("text", {})
        self.modality = m.get("modality", "image")
        self.fusion = m.get("fusion", "concat")
        if self.modality not in ("image", "text", "both"):
            raise ValueError(f"model.modality must be image | text | both, got {self.modality!r}")
        if self.modality == "both" and self.fusion not in ("concat", "late", "cross_attention"):
            raise ValueError(f"model.fusion must be concat | late | cross_attention, got {self.fusion!r}")
        self.has_image = self.modality in ("image", "both")
        self.has_text = self.modality in ("text", "both")
        self.dropout = nn.Dropout(m["dropout"])          # the trunk is pretrained; dropout regularises the new heads

        img_dim = txt_dim = 0
        if self.has_image:
            self.features, img_dim = build_trunk(m["name"], m["pretrained"])
            self.pool = nn.AdaptiveAvgPool2d(1)          # global average pool: (B, C, H, W) -> (B, C, 1, 1)
        if self.has_text:
            self.text = TextEncoder(t)
            txt_dim = self.text.out_dim
        self.img_dim, self.txt_dim = img_dim, txt_dim

        if self.modality == "image":
            self.classifier = nn.Linear(img_dim, num_classes)              # identical to Phase 1
        elif self.modality == "text":
            self.classifier = nn.Linear(txt_dim, num_classes)
        elif self.fusion == "concat":
            self.classifier = _mlp(img_dim + txt_dim, m["fusion_hidden"], num_classes, m["dropout"])
        elif self.fusion == "late":
            self.image_head = nn.Linear(img_dim, num_classes)
            self.text_head = nn.Linear(txt_dim, num_classes)
            # One learned scalar. sigmoid(0) = 0.5 at the start, so neither modality is favoured before training.
            self.mix = nn.Parameter(torch.zeros(1))
        else:  # cross_attention
            A = m["attn_dim"]
            self.q_proj = nn.Linear(txt_dim, A)
            self.kv_proj = nn.Linear(img_dim, A)
            self.attn = nn.MultiheadAttention(A, m["attn_heads"], batch_first=True)
            self.classifier = _mlp(A + txt_dim, m["fusion_hidden"], num_classes, m["dropout"])

    def forward(self, images, text_ids=None, text_mask=None, return_extras=False):
        extras = {}
        if self.has_image:
            fmap = self.features(images)                                   # (B, C, H, W)
            img = torch.flatten(self.pool(fmap), 1)                        # (B, C)
        if self.has_text:
            txt = self.text(text_ids, text_mask)                           # (B, text_dim)

        if self.modality == "image":
            feats = img
            logits = self.classifier(self.dropout(img))
        elif self.modality == "text":
            feats = txt
            logits = self.classifier(self.dropout(txt))
        elif self.fusion == "concat":
            feats = torch.cat([img, txt], 1)
            logits = self.classifier(self.dropout(feats))
        elif self.fusion == "late":
            li = self.image_head(self.dropout(img))
            lt = self.text_head(self.dropout(txt))
            w = torch.sigmoid(self.mix)
            logits = w * li + (1 - w) * lt
            feats = torch.cat([img, txt], 1)
            extras.update(image_logits=li, text_logits=lt, late_weight=w.detach())
        else:  # cross_attention
            tokens = fmap.flatten(2).transpose(1, 2)                       # (B, H*W, C): one token per location
            q = self.q_proj(txt).unsqueeze(1)                              # (B, 1, A): the note is the query
            kv = self.kv_proj(tokens)
            a, w = self.attn(q, kv, kv, need_weights=True, average_attn_weights=True)
            feats = torch.cat([a.squeeze(1), txt], 1)
            logits = self.classifier(self.dropout(feats))
            extras["attention"] = w.squeeze(1).detach()                    # (B, H*W): where the note looks
        return (logits, feats, extras) if return_extras else (logits, feats)


def forward_batch(model, batch: dict, device, return_extras=False):
    """Move one collated batch to the device and call the model. Inputs a modality does not use are ignored."""
    x = batch["image"].to(device, non_blocking=True)
    ids = batch["text_ids"].to(device, non_blocking=True)
    mask = batch["text_mask"].to(device, non_blocking=True)
    return model(x, ids, mask, return_extras=return_extras)


def count_parameters(model: nn.Module) -> dict:
    """Total, trainable, and a per-component breakdown (the target is <= 25M total)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    breakdown = {}
    for name, p in model.named_parameters():
        top = name.split(".")[0]                                           # features, text, classifier, ...
        breakdown[top] = breakdown.get(top, 0) + p.numel()
    return {"total": total, "trainable": trainable, "breakdown": breakdown}


def build_model(cfg: dict, num_classes: int) -> MultimodalClassifier:
    """Build the model and FAIL if it is over the parameter budget (the brief's 25M limit)."""
    model = MultimodalClassifier(num_classes, cfg)
    budget = cfg["eval"]["targets"]["params_m"] * 1e6
    counts = count_parameters(model)
    if counts["total"] > budget:
        raise RuntimeError(f"Model has {counts['total'] / 1e6:.2f}M parameters, above the {budget / 1e6:.0f}M budget. "
                           "Shrink the model, or change eval.targets.params_m with a written reason.")
    return model


@torch.no_grad()
def measure_latency(model: nn.Module, device: str, image_size: int, warmup: int = 10, runs: int = 50,
                    text_cfg: dict = None) -> dict:
    """Average ms per sample at batch size 1, for the whole model (image and/or text).

    Warm-up runs first: the first calls include lazy initialisation and kernel selection, which would inflate the mean.
    On GPU we synchronise, because CUDA is asynchronous and the clock would otherwise stop early.
    The model is deep-copied, so timing never changes the model being evaluated. Inputs are random: latency depends on
    shapes, not values. Text uses a full-length note (max_tokens words).
    """
    m = copy.deepcopy(model).to(device).eval()
    x = torch.randn(1, 3, image_size, image_size, device=device)
    ids = mask = None
    if m.has_text:
        if text_cfg is None:
            raise ValueError("measure_latency needs text_cfg for a model with a text branch")
        T, G, B = text_cfg["max_tokens"], text_cfg["max_ngrams"], text_cfg["buckets"]
        ids = torch.randint(1, B, (1, T, G), device=device)
        mask = torch.ones(1, T, device=device)
    sync = (lambda: torch.cuda.synchronize()) if device == "cuda" else (lambda: None)
    for _ in range(warmup):
        m(x, ids, mask)
    sync()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        m(x, ids, mask)
        sync()
        times.append((time.perf_counter() - t0) * 1000)
    t = torch.tensor(times)
    return {"device": device, "mean_ms": t.mean().item(), "std_ms": t.std().item(), "runs": runs,
            "cpu_threads": torch.get_num_threads() if device == "cpu" else None}


def measure_latency_all(model, image_size, warmup, runs, text_cfg=None) -> dict:
    """CPU always; GPU too when one is available."""
    out = {"cpu": measure_latency(model, "cpu", image_size, warmup, runs, text_cfg)}
    if torch.cuda.is_available():
        out["gpu"] = measure_latency(model, "cuda", image_size, warmup, runs, text_cfg)
    return out
