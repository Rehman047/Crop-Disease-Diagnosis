"""Tests for the synthetic farmer notes and the text encoder.

Key properties:
  * notes are deterministic for a fixed (image path, text_seed)
  * a note never contains the condition name, and symptom phrases never contain the condition's words (leakage)
  * the noise rates match the config (large sample)
  * crop_only notes contain no symptom phrase
  * the encoder is small and maps an empty note to a zero vector
"""
import random
import unittest
from pathlib import Path

import pandas as pd
import torch

from src.text import NoteWriter, TextEncoder, TextSource, encode_note, load_symptom_bank

BANK_PATH = Path(__file__).resolve().parent.parent / "configs" / "symptom_bank.yaml"


def _text_cfg(**over):
    cfg = dict(mode="full", bank_path=str(BANK_PATH), text_seed=0, max_tokens=32, max_ngrams=12, buckets=2048,
               embed_dim=128, gru_hidden=64, p_symptom_missing=0.2, p_symptom_wrong=0.15, p_typo=0.05,
               p_word_drop=0.05, text_dropout=0.0)
    cfg.update(over)
    return cfg


def _mapping(bank_conditions):
    """A mapping with one crop per 2 conditions, so 'wrong symptom' has same-crop candidates."""
    rows = []
    for i, cond in enumerate(sorted(bank_conditions)):
        rows.append(dict(crop=f"crop{i // 2}", condition=cond))
    return pd.DataFrame(rows)


class TestSymptomBank(unittest.TestCase):
    def test_every_entry_has_at_least_four_paraphrases(self):
        bank = load_symptom_bank(BANK_PATH)
        for cond, phrases in bank.items():
            self.assertGreaterEqual(len(phrases), 4, cond)

    def test_symptom_phrases_do_not_name_their_own_condition(self):
        # Rule 1 of the bank: no word of the condition name may appear in its own symptom phrases.
        # Prefix match, so 'blight' also catches 'blighted'.
        bank = load_symptom_bank(BANK_PATH)
        for cond, phrases in bank.items():
            tokens = [t for t in cond.split() if len(t) >= 3]
            for p in phrases:
                for w in p.lower().replace("-", " ").split():
                    for t in tokens:
                        self.assertFalse(w.startswith(t), f"bank entry {cond!r} names itself via {w!r} in {p!r}")


class TestNotes(unittest.TestCase):
    def setUp(self):
        self.bank = load_symptom_bank(BANK_PATH)
        self.mapping = _mapping(self.bank.keys())

    def test_deterministic_for_fixed_path_and_seed(self):
        src1 = TextSource(_text_cfg(), self.mapping, train=False)
        src2 = TextSource(_text_cfg(), self.mapping, train=False)
        a = src1("crop0", list(self.bank)[0], "train/Tomato___x/1.jpg")[2]["note"]
        b = src2("crop0", list(self.bank)[0], "train/Tomato___x/1.jpg")[2]["note"]
        self.assertEqual(a, b)

    def test_different_paths_give_different_notes(self):
        src = TextSource(_text_cfg(), self.mapping, train=False)
        notes = {src("crop0", "healthy", f"img/{i}.jpg")[2]["note"] for i in range(40)}
        self.assertGreater(len(notes), 10)

    def test_no_note_contains_the_condition_name(self):
        src = TextSource(_text_cfg(p_symptom_wrong=0.0, p_symptom_missing=0.0, p_typo=0.0, p_word_drop=0.0),
                         self.mapping, train=False)
        for cond in self.bank:
            crop = self.mapping[self.mapping["condition"] == cond]["crop"].iloc[0]
            for i in range(30):
                note = src(crop, cond, f"p/{cond}/{i}.jpg")[2]["note"]
                self.assertNotIn(cond, note, f"note for {cond!r} contains the condition name: {note!r}")

    def test_noise_rates_match_config(self):
        cfg = _text_cfg(p_symptom_missing=0.2, p_symptom_wrong=0.15)
        w = NoteWriter(cfg, self.mapping)
        rng = random.Random(1)
        n, kinds = 4000, {}
        cond = list(self.bank)[0]
        crop = self.mapping[self.mapping["condition"] == cond]["crop"].iloc[0]
        for _ in range(n):
            k = w.write(crop, cond, rng)["symptom_kind"]
            kinds[k] = kinds.get(k, 0) + 1
        self.assertAlmostEqual(kinds.get("missing", 0) / n, 0.2, delta=0.03)
        present = n - kinds.get("missing", 0)
        self.assertAlmostEqual(kinds.get("wrong", 0) / present, 0.15, delta=0.03)

    def test_crop_only_has_no_symptom_phrase(self):
        cfg = _text_cfg(mode="crop_only", p_typo=0.0, p_word_drop=0.0)
        w = NoteWriter(cfg, self.mapping)
        rng = random.Random(2)
        cond = list(self.bank)[0]
        crop = self.mapping[self.mapping["condition"] == cond]["crop"].iloc[0]
        for _ in range(50):
            info = w.write(crop, cond, rng)
            self.assertEqual(info["symptom_kind"], "none")
            for phrase in self.bank[cond]:
                self.assertNotIn(phrase, info["note"])

    def test_missing_bank_entry_fails_loudly(self):
        mapping = _mapping(list(self.bank) + ["made up condition"])
        with self.assertRaises(ValueError) as ctx:
            NoteWriter(_text_cfg(), mapping)
        self.assertIn("made up condition", str(ctx.exception))

    def test_text_dropout_gives_empty_note_in_training(self):
        src = TextSource(_text_cfg(text_dropout=1.0), self.mapping, train=True)
        random.seed(0)
        _, mask, info = src("crop0", list(self.bank)[0], "x.jpg")
        self.assertEqual(info["note"], "")
        self.assertEqual(float(mask.sum()), 0.0)


class TestEncoding(unittest.TestCase):
    def test_encoding_shapes_and_mask(self):
        cfg = _text_cfg()
        ids, mask = encode_note("my tomato plant it is flowering now", cfg)
        self.assertEqual(tuple(ids.shape), (32, 12))
        self.assertEqual(int(mask.sum()), 7)

    def test_typo_keeps_most_ngrams(self):
        cfg = _text_cfg()
        a, _ = encode_note("tomato", cfg)
        b, _ = encode_note("tomatoe", cfg)
        shared = len(set(a[0].tolist()) & set(b[0].tolist()) - {0})
        self.assertGreaterEqual(shared, 4)

    def test_encoder_is_small_and_empty_note_is_zero_vector(self):
        cfg = _text_cfg()
        enc = TextEncoder(cfg).eval()
        self.assertLess(sum(p.numel() for p in enc.parameters()), 1_000_000)
        ids = torch.zeros(2, 32, 12, dtype=torch.long)
        mask = torch.zeros(2, 32)
        ids[0, :3, :4] = torch.randint(1, 2048, (3, 4))
        mask[0, :3] = 1
        with torch.no_grad():
            out = enc(ids, mask)
        self.assertEqual(tuple(out.shape), (2, enc.out_dim))
        self.assertTrue(torch.allclose(out[1], torch.zeros(enc.out_dim)))
        self.assertGreater(float(out[0].abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
