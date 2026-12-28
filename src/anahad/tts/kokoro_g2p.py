"""
Kokoro/misaki phoneme frontend for the anahad v3 neural track.

Returns the exact phoneme string Kokoro would use for a text, WITHOUT running the Kokoro acoustic model
(KPipeline.g2p is a standalone grapheme->phoneme call). English uses misaki (Apache-2.0, lexicon + optional
transformer); Hindi uses espeak via misaki. Pipelines are built once and cached per language.
"""
from __future__ import annotations

import glob
import os

# espeak-ng (Homebrew) for Hindi / English OOV
os.environ.setdefault("PATH", "/opt/homebrew/bin:" + os.environ.get("PATH", ""))
if "PHONEMIZER_ESPEAK_LIBRARY" not in os.environ:
    for c in glob.glob("/opt/homebrew/Cellar/espeak-ng/*/lib/libespeak-ng.dylib"):
        os.environ["PHONEMIZER_ESPEAK_LIBRARY"] = c
        break

import torch

# torch 2.16 dropped torch.jit.script attr that curated_transformers (misaki en) decorates with
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda obj=None, *a, **k: (obj if obj is not None else (lambda f: f))

_LANG_CODE = {"en": "a", "hi": "h"}
_pipes: dict[str, object] = {}


def _pipe(lang: str):
    if lang not in _pipes:
        from kokoro import KPipeline
        # model=False: load the G2P frontend only, not the Kokoro-82M acoustic model (we only phonemize).
        _pipes[lang] = KPipeline(lang_code=_LANG_CODE[lang], model=False)
    return _pipes[lang]


def phonemes(text: str, lang: str = "en") -> str:
    """Grapheme text -> Kokoro phoneme string (IPA)."""
    out = _pipe(lang).g2p(text)
    return out[0] if isinstance(out, tuple) else out


def _is_devanagari(ch: str) -> bool:
    return "\u0900" <= ch <= "\u097f"


def _segment(text: str):
    """Split mixed text into (lang, run) chunks by script: Devanagari -> hi, else -> en.
    Whitespace and shared punctuation attach to the current run so word order is preserved."""
    runs, cur, cur_lang = [], [], None
    for ch in text:
        if ch.isspace() or not (ch.isalpha() or _is_devanagari(ch)):
            cur.append(ch)                                  # neutral: keep in current run
            continue
        lang = "hi" if _is_devanagari(ch) else "en"
        if cur_lang is None:
            cur_lang = lang
        elif lang != cur_lang:
            runs.append((cur_lang, "".join(cur))); cur, cur_lang = [], lang
        cur.append(ch)
    if cur:
        runs.append((cur_lang or "en", "".join(cur)))
    return runs


def phonemes_mixed(text: str) -> str:
    """Code-switched (Hinglish) text -> one IPA string, each run phonemized in its own language."""
    parts = []
    for lang, run in _segment(text):
        if run.strip():
            parts.append(phonemes(run, lang))
    return " ".join(p for p in parts if p)
