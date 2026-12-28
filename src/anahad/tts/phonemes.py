"""
anahad-tts phoneme inventory (shared by English + Hindi).

One small, explicit set of phoneme symbols with stable integer IDs. Both the G2P (text -> symbols)
and the model (IDs -> audio) agree on this table. At training time, a teacher's phonemes are mapped
into this same set (Phase 4). Keep IDs stable once training starts — append new symbols, never reorder.

Symbols are ASCII tags (not raw IPA) so they're easy to read, diff, and serialize.
"""
from __future__ import annotations

# Special tokens first (ID 0 = pad).
SPECIAL = ["<pad>", "<bos>", "<eos>", "_sp"]   # _sp = short pause / word boundary

# Vowels — shared Latin/Hindi set. "a" = schwa (ə / inherent अ), "aa" = आ, etc.
VOWELS = [
    "a",    # ə  schwa / inherent vowel (अ)
    "aa",   # ɑː आ / English 'ah'
    "i",    # ɪ  इ / 'bit'
    "ii",   # iː ई / 'see'
    "u",    # ʊ  उ / 'put'
    "uu",   # uː ऊ / 'boot'
    "e",    # e  ए / 'bed'-ish
    "ai",   # ɛ/æ ऐ / 'cat','air'
    "o",    # o  ओ
    "au",   # ɔ  औ / 'caught'
    "ri",   # ऋ  (vocalic r)
    # English diphthongs / extra vowels
    "ei",   # eɪ 'day'
    "ay",   # aɪ 'my'
    "ow",   # oʊ 'go'
    "aw",   # aʊ 'how'
    "oy",   # ɔɪ 'boy'
    "er",   # ɝ  'bird'
    "uh",   # ʌ  'cup'
]

# Consonants — Latin + Hindi retroflex/aspirated + nasal set.
CONSONANTS = [
    "k", "kh", "g", "gh", "ng",        # velars (kh/gh aspirated; ng = ŋ/ङ)
    "ch", "chh", "j", "jh", "ny",      # palatals (ch=tʃ, j=dʒ, ny=ɲ)
    "tt", "tth", "dd", "ddh", "nn",    # retroflex ट ठ ड ढ ण (tt=ʈ, nn=ɳ)
    "t", "th", "d", "dh", "n",         # dentals त थ द ध न
    "p", "ph", "b", "bh", "m",         # labials
    "y", "r", "l", "v", "w",           # approximants (v≈ʋ)
    "sh", "ss", "s", "h",              # sibilants (sh=ʃ, ss=retroflex ष)
    "f", "z", "zh",                    # English/Perso-Arabic extras (zh=ʒ)
    "rr",                              # retroflex flap ड़/ɽ
    "nas",                             # nasalization carrier (anusvara / ँ)
]

SYMBOLS = SPECIAL + VOWELS + CONSONANTS
SYM_TO_ID = {s: i for i, s in enumerate(SYMBOLS)}
ID_TO_SYM = {i: s for s, i in SYM_TO_ID.items()}
VOCAB = len(SYMBOLS)

PAD, BOS, EOS, SP = (SYM_TO_ID[s] for s in ("<pad>", "<bos>", "<eos>", "_sp"))


def ids_to_symbols(ids) -> list[str]:
    return [ID_TO_SYM[int(i)] for i in ids]


def symbols_to_ids(syms) -> list[int]:
    out = []
    for s in syms:
        if s not in SYM_TO_ID:
            raise KeyError(f"unknown phoneme symbol {s!r}")
        out.append(SYM_TO_ID[s])
    return out


if __name__ == "__main__":
    print(f"VOCAB = {VOCAB}  ({len(SPECIAL)} special + {len(VOWELS)} vowels + {len(CONSONANTS)} consonants)")
    print("symbols:", " ".join(SYMBOLS))
