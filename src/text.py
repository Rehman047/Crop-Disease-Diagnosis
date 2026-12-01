"""Synthetic farmer notes and a small text encoder (Phase 2 text branch).

HONESTY NOTE (repeated in README and the model card): neither dataset contains text. Every note here is written
by code from templates plus a symptom bank that an AI assistant drafted. The notes model a NOISY farmer under
explicit, configurable assumptions. They are not real farmer data, and results with text must be read with that
in mind.

Why the notes are built the way they are:
  * The crop, growth-stage and context phrases are always or randomly present and do NOT depend on the label.
    Stage and context are distractors: a model that only learns them gains nothing.
  * The symptom phrase describes visible symptoms only and never names the disease. Otherwise fusion "wins" by
    reading the answer (label leakage), and the experiment says nothing about the research question.
  * Noise (missing / wrong symptom, typos, dropped words) is applied identically to train, val, test and the
    shifted set. A farmer's note quality does not depend on whether the photo was taken in a lab or a field.
"""
import hashlib
import random
import re
import zlib
from functools import lru_cache
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

# ----------------------------------------------------------------------------------------------
# Template phrases. Label-independent on purpose (see module docstring).
# ----------------------------------------------------------------------------------------------
CROP_TEMPLATES = ["my {crop} plant", "the {crop} crop in my field", "my {crop} field", "i grow {crop}"]
STAGE_PHRASES = ["it is at the seedling stage", "it is flowering now", "the fruits are forming",
                 "the plants are fully grown", "it is early in the growing season"]
CONTEXT_PHRASES = ["we had rain last week", "it has been dry for a month", "the weather has been humid",
                   "i irrigate with a drip system", "my neighbour has similar plants",
                   "i planted a new batch this season", "the field is near a river"]


def load_symptom_bank(path) -> dict:
    """condition -> list of visible-symptom phrases. Refuses entries with fewer than 4 paraphrases."""
    with open(path, "r") as f:
        raw = yaml.safe_load(f)["conditions"]
    bank = {}
    for cond, phrases in raw.items():
        phrases = [str(p) for p in phrases]
        if len(phrases) < 4:
            raise ValueError(f"symptom_bank: {cond!r} has {len(phrases)} paraphrases; need at least 4")
        bank[str(cond).lower()] = phrases
    return bank


def stable_seed(*parts) -> int:
    """A seed derived from strings, identical in every process.

    WHY not hash(): Python salts str hashes per process, so hash() would change between runs and break
    reproducibility of the audit notes.
    """
    h = hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:12], 16)


# ----------------------------------------------------------------------------------------------
# Tokenisation: hashed character 3-grams (fastText style). A typo changes only a few n-grams, so the word
# vector stays close to the correct word's vector instead of becoming an unknown token.
# ----------------------------------------------------------------------------------------------
@lru_cache(maxsize=65536)
def _word_ngrams(word: str, n_buckets: int, max_ngrams: int) -> tuple:
    padded = f"<{word}>"                                       # boundary marks make prefixes/suffixes distinct
    grams = [padded[i:i + 3] for i in range(max(1, len(padded) - 2))]
    # bucket 0 is reserved for padding; zlib.crc32 is stable across processes (unlike hash())
    return tuple(1 + zlib.crc32(g.encode()) % (n_buckets - 1) for g in grams[:max_ngrams])


def encode_note(note: str, text_cfg: dict):
    """Note -> (ids [max_tokens, max_ngrams] int64, mask [max_tokens] float). Words beyond max_tokens are cut."""
    T, G, B = text_cfg["max_tokens"], text_cfg["max_ngrams"], text_cfg["buckets"]
    ids = torch.zeros(T, G, dtype=torch.long)
    mask = torch.zeros(T, dtype=torch.float32)
    for t, w in enumerate(re.findall(r"[a-z0-9]+", note.lower())[:T]):
        g = _word_ngrams(w, B, G)
        ids[t, :len(g)] = torch.tensor(g, dtype=torch.long)
        mask[t] = 1.0
    return ids, mask


# ----------------------------------------------------------------------------------------------
# Note writer
# ----------------------------------------------------------------------------------------------
class NoteWriter:
    """Writes one farmer note for a (crop, condition). All randomness comes from the `rng` argument.

    text_cfg["mode"]: "full" = crop + stage + symptom + context; "crop_only" = crop + stage + context (no symptom).
    """

    def __init__(self, text_cfg: dict, mapping: pd.DataFrame, bank_path=None):
        self.cfg = text_cfg
        self.bank = load_symptom_bank(bank_path or text_cfg["bank_path"])
        conditions = sorted(set(mapping["condition"]))
        # Fail loudly: a condition with no bank entry would silently produce notes without symptoms for that
        # class, which is a hidden confound between classes.
        missing = [c for c in conditions if c not in self.bank]
        if missing:
            raise ValueError(f"symptom bank has no entry for conditions {missing}. Add (and review) them in "
                             f"{text_cfg['bank_path']} before running.")
        self.conditions = conditions
        self.by_crop = {crop: sorted(set(g["condition"])) for crop, g in mapping.groupby("crop")}

    def _wrong_condition(self, crop, condition, rng):
        """Another condition, preferably of the same crop (a realistic mix-up), else of any crop."""
        same = [c for c in self.by_crop.get(crop, []) if c != condition]
        pool = same or [c for c in self.conditions if c != condition]
        return rng.choice(pool) if pool else None

    def write(self, crop: str, condition: str, rng) -> dict:
        """Returns dict(note, symptom_kind, n_typos, n_dropped). symptom_kind: correct | wrong | missing | none."""
        c = self.cfg
        words_parts = [rng.choice(CROP_TEMPLATES).format(crop=crop), rng.choice(STAGE_PHRASES)]
        kind = "none"
        if c["mode"] == "full":
            if rng.random() < c["p_symptom_missing"]:
                kind = "missing"                                     # farmer did not describe the leaf
            else:
                wrong = self._wrong_condition(crop, condition, rng) if rng.random() < c["p_symptom_wrong"] else None
                if wrong is not None:
                    words_parts.append(rng.choice(self.bank[wrong]))
                    kind = "wrong"                                   # farmer describes another disease's look
                else:
                    words_parts.append(rng.choice(self.bank[condition]))
                    kind = "correct"
        words_parts.append(rng.choice(CONTEXT_PHRASES))
        words = " ".join(words_parts).split()                       # plain lowercase words; punctuation dropped

        # Typos and dropped words, per word.
        out, n_typos, n_dropped = [], 0, 0
        for w in words:
            if rng.random() < c["p_word_drop"]:
                n_dropped += 1
                continue
            if len(w) >= 4 and rng.random() < c["p_typo"]:
                i = rng.randrange(len(w) - 1)
                if rng.random() < 0.5:                              # swap two adjacent letters
                    w = w[:i] + w[i + 1] + w[i] + w[i + 2:]
                else:                                               # delete one letter
                    w = w[:i] + w[i + 1:]
                n_typos += 1
            out.append(w)
        return dict(note=" ".join(out), symptom_kind=kind, n_typos=n_typos, n_dropped=n_dropped)


class TextSource:
    """Turns one dataset row into (ids, mask, note-info).

    train=True : a fresh note on every call (text augmentation). `text_dropout` replaces the whole note by an
                 empty one, which trains the model to cope with missing text (needed for the Phase 4 test).
    train=False: deterministic per (image path, text_seed), so val/test/shifted sets see the same note every time
                 and every seed/variant is compared on identical text.
    """

    def __init__(self, text_cfg: dict, mapping: pd.DataFrame, train: bool):
        self.cfg = text_cfg
        self.train = train
        self.writer = NoteWriter(text_cfg, mapping)

    def __call__(self, crop, condition, path):
        if self.train:
            rng = random                                            # module RNG, seeded per worker by utils.seed_worker
            if rng.random() < self.cfg["text_dropout"]:
                info = dict(note="", symptom_kind="dropout", n_typos=0, n_dropped=0)
            else:
                info = self.writer.write(crop, condition, rng)
        else:
            info = self.writer.write(crop, condition, random.Random(stable_seed(path, self.cfg["text_seed"])))
        ids, mask = encode_note(info["note"], self.cfg)
        return ids, mask, info


def write_audit_csv(df: pd.DataFrame, text_cfg: dict, mapping: pd.DataFrame, out_path, limit=None):
    """Save the deterministic notes for a split to CSV so the team can read exactly what the model saw."""
    src = TextSource(text_cfg, mapping, train=False)
    rows = []
    for r in (df if limit is None else df.head(limit)).itertuples():
        _, _, info = src(r.crop, r.condition, r.path)
        rows.append(dict(path=r.path, crop=r.crop, condition=r.condition, **info))
    pd.DataFrame(rows).to_csv(out_path, index=False)


# ----------------------------------------------------------------------------------------------
# Encoder
# ----------------------------------------------------------------------------------------------
class TextEncoder(nn.Module):
    """Word vectors (mean of their hashed n-gram embeddings) -> bidirectional GRU -> masked mean pool.

    Output: a vector of size 2 * gru_hidden (128 with the defaults).
    Parameter budget: about 0.35M with the defaults, far below the 25M project limit. A frozen DistilBERT would add
    about 66M and break that budget, which is why it is not used.
    """

    def __init__(self, text_cfg: dict):
        super().__init__()
        B, E, H = text_cfg["buckets"], text_cfg["embed_dim"], text_cfg["gru_hidden"]
        self.embed = nn.Embedding(B, E, padding_idx=0)
        self.gru = nn.GRU(E, H, batch_first=True, bidirectional=True)
        self.out_dim = 2 * H

    def forward(self, ids, mask):
        """ids: [B, T, G] long. mask: [B, T] float (1 = real word)."""
        gmask = (ids > 0).float()
        word = (self.embed(ids) * gmask.unsqueeze(-1)).sum(2)
        word = word / gmask.sum(2, keepdim=True).clamp(min=1)       # mean of each word's n-gram vectors
        word = word * mask.unsqueeze(-1)
        # Packing stops the backward GRU direction from reading padding tokens first.
        lengths = mask.sum(1).long().clamp(min=1).cpu()
        packed = pack_padded_sequence(word, lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.gru(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=word.size(1))
        m = mask.unsqueeze(-1)
        return (out * m).sum(1) / m.sum(1).clamp(min=1)              # empty note -> zero vector
