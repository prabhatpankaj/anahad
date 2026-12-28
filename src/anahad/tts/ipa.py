"""
IPA phoneme tokenizer for the anahad v3 neural track.

v0-v2 used our own 61-symbol inventory + hand-written G2P. For the neural track we instead use the EXACT
phonemes Kokoro emits (misaki for English, espeak for Hindi), so the training input lines up perfectly with
the teacher audio. Phonemes are tokenized at the Unicode-codepoint level (each IPA symbol, stress mark ˈ ˌ,
and length mark ː is its own token); runs of space collapse to a single word-boundary token.

The vocabulary is built from the corpus and stored with it (and inside the checkpoint), so training and
inference share one symbol->id map.
"""
from __future__ import annotations

import json

PAD, BOS, EOS, SP = 0, 1, 2, 3
SPECIALS = ["<pad>", "<bos>", "<eos>", "<sp>"]


def tokenize(ps: str) -> list[str]:
    """Phoneme string -> list of symbols, with whitespace as a single <sp> boundary token."""
    syms, prev_space = [], False
    for ch in ps.strip():
        if ch.isspace():
            if not prev_space:
                syms.append("<sp>")
            prev_space = True
        else:
            syms.append(ch)
            prev_space = False
    return syms


def build_vocab(ps_list) -> dict[str, int]:
    seen = {}
    for ps in ps_list:
        for s in tokenize(ps):
            if s not in SPECIALS and s not in seen:
                seen[s] = True
    vocab = {s: i for i, s in enumerate(SPECIALS)}
    for s in sorted(seen):
        vocab[s] = len(vocab)
    return vocab


def encode(ps: str, vocab: dict[str, int]) -> list[int]:
    ids = [BOS]
    for s in tokenize(ps):
        ids.append(vocab.get(s, SP))      # unknown symbol -> treat as boundary
    ids.append(EOS)
    return ids


def save_vocab(path: str, vocab: dict[str, int]):
    with open(path, "w") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=0)


def load_vocab(path: str) -> dict[str, int]:
    with open(path) as f:
        return json.load(f)
