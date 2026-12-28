"""
Grapheme-to-phoneme for anahad-tts: text -> phoneme IDs in the anahad inventory (see phonemes.py).

Permissive & self-contained (no espeak/GPL dependency by default):
  * Hindi  (Devanagari): rule-based. Devanagari is near-phonetic, so this is accurate; the one
    real approximation is schwa deletion, where we apply the high-value word-final rule and leave
    harder medial cases for later.
  * English: a pragmatic rule set + a small exceptions lexicon. English spelling is irregular, so
    this v0 is approximate; `backend="espeak"` uses espeak-ng (if installed) for higher accuracy
    at the cost of a GPL dependency — opt-in only.

Public API:
    g2p(text, lang)        -> list[str]  phoneme symbols
    text_to_ids(text, lang)-> list[int]  phoneme IDs (with <bos>/<eos>, pauses for spaces)
"""
from __future__ import annotations

import re
from . import phonemes as ph


# ============================ HINDI (Devanagari) ============================
_H_CONS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "ny",
    "ट": "tt", "ठ": "tth", "ड": "dd", "ढ": "ddh", "ण": "nn",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v", "ळ": "l",
    "श": "sh", "ष": "ss", "स": "s", "ह": "h",
    # nukta forms (Perso-Arabic / flaps)
    "क़": "k", "ख़": "kh", "ग़": "g", "ज़": "z", "ड़": "rr", "ढ़": "rr", "फ़": "f", "य़": "y",
}
_H_VOWEL_IND = {   # independent vowels
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ii", "उ": "u", "ऊ": "uu",
    "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "ऋ": "ri", "ॠ": "ri",
    "ऑ": "au", "ऒ": "o", "ऍ": "ai",
}
_H_MATRA = {       # dependent vowel signs (attach to preceding consonant)
    "ा": "aa", "ि": "i", "ी": "ii", "ु": "u", "ू": "uu",
    "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ृ": "ri",
    "ॉ": "au", "ॆ": "e", "ॊ": "o", "ॅ": "ai",
}
_H_HALANT = "्"
_H_ANUSVARA = {"ं", "ँ", "ऀ"}   # nasalization
_H_VISARGA = "ः"
_H_NUKTA = "़"
_H_DIGITS = {"०": "0", "१": "1", "२": "2", "३": "3", "४": "4",
             "५": "5", "६": "6", "७": "7", "८": "8", "९": "9"}


def _hindi_word(word: str) -> list[str]:
    """One Devanagari word -> phoneme symbols, with word-final schwa deletion."""
    out: list[str] = []
    inherent: list[bool] = []    # parallel flag: was this phone an auto-added inherent schwa?
    chars = list(word)
    i = 0
    n = len(chars)
    while i < n:
        c = chars[i]
        # merge a following nukta into the base (क + ़)
        if i + 1 < n and chars[i + 1] == _H_NUKTA and (c + _H_NUKTA) in _H_CONS:
            c = c + _H_NUKTA
            i += 1
        if c in _H_CONS:
            out.append(_H_CONS[c]); inherent.append(False)
            nxt = chars[i + 1] if i + 1 < n else ""
            if nxt == _H_HALANT:
                i += 2; continue                      # schwa killed, no vowel
            elif nxt in _H_MATRA:
                out.append(_H_MATRA[nxt]); inherent.append(False); i += 2
            else:
                out.append("a"); inherent.append(True); i += 1   # inherent schwa
            continue
        if c in _H_VOWEL_IND:
            out.append(_H_VOWEL_IND[c]); inherent.append(False); i += 1; continue
        if c in _H_ANUSVARA:
            out.append("nas"); inherent.append(False); i += 1; continue
        if c == _H_VISARGA:
            out.append("h"); inherent.append(False); i += 1; continue
        i += 1   # skip anything else (matra with no base, punctuation, etc.)
    # word-final schwa deletion (the dominant Hindi rule)
    if out and inherent[-1] and out[-1] == "a":
        out.pop(); inherent.pop()
    return out


# ============================ ENGLISH (rules + lexicon) ============================
# A small exceptions lexicon for common irregular words (extend over time).
_EN_LEX = {
    "the": ["dh", "a"], "a": ["a"], "to": ["t", "uu"], "of": ["uh", "v"],
    "and": ["a", "n", "d"], "is": ["i", "z"], "you": ["y", "uu"], "i": ["ay"],
    "hello": ["h", "e", "l", "ow"], "world": ["w", "er", "l", "d"],
    "one": ["w", "uh", "n"], "two": ["t", "uu"], "do": ["d", "uu"],
    "are": ["aa", "r"], "was": ["w", "uh", "z"], "he": ["h", "ii"], "she": ["sh", "ii"],
    "name": ["n", "ei", "m"], "my": ["m", "ay"], "this": ["dh", "i", "s"],
    "water": ["w", "au", "t", "er"], "yes": ["y", "e", "s"], "no": ["n", "ow"],
}
_EN_DIGRAPH = {   # multi-letter graphemes, longest-match
    "tch": ["ch"], "sch": ["s", "k"], "sh": ["sh"], "ch": ["ch"], "th": ["th"],
    "ph": ["f"], "wh": ["w"], "ck": ["k"], "ng": ["ng"], "qu": ["k", "w"],
    "ee": ["ii"], "ea": ["ii"], "oo": ["uu"], "ou": ["aw"], "ow": ["aw"],
    "ai": ["ei"], "ay": ["ei"], "oa": ["ow"], "oy": ["oy"], "oi": ["oy"],
    "igh": ["ay"], "ar": ["aa", "r"], "or": ["au", "r"], "er": ["er"], "ir": ["er"],
    "ur": ["er"], "aw": ["au"], "au": ["au"],
}
_EN_SINGLE = {
    "a": ["a"], "b": ["b"], "c": ["k"], "d": ["d"], "e": ["e"], "f": ["f"],
    "g": ["g"], "h": ["h"], "i": ["i"], "j": ["j"], "k": ["k"], "l": ["l"],
    "m": ["m"], "n": ["n"], "o": ["o"], "p": ["p"], "q": ["k"], "r": ["r"],
    "s": ["s"], "t": ["t"], "u": ["uh"], "v": ["v"], "w": ["w"], "x": ["k", "s"],
    "y": ["y"], "z": ["z"],
}
_EN_VOWELS = set("aeiou")


def _english_word(word: str) -> list[str]:
    """One English word -> phoneme symbols (approximate rule-based v0)."""
    w = word.lower()
    if w in _EN_LEX:
        return list(_EN_LEX[w])
    # 'magic e': final 'e' after consonant often silent and lengthens the vowel (crude).
    silent_e = len(w) >= 3 and w.endswith("e") and w[-2] not in _EN_VOWELS
    core = w[:-1] if silent_e else w
    out: list[str] = []
    i = 0
    n = len(core)
    while i < n:
        matched = False
        for L in (3, 2):                    # longest-match digraphs
            if i + L <= n and core[i:i + L] in _EN_DIGRAPH:
                out += _EN_DIGRAPH[core[i:i + L]]; i += L; matched = True; break
        if matched:
            continue
        ch = core[i]
        # 'c' before e/i/y -> s
        if ch == "c" and i + 1 < n and core[i + 1] in "eiy":
            out.append("s"); i += 1; continue
        # final silent e turns a prior short vowel long (very rough)
        if ch in _EN_SINGLE:
            out += _EN_SINGLE[ch]
        i += 1
    if silent_e and out:
        # lengthen the last vowel we produced (map short->long where we can)
        longmap = {"a": "ei", "i": "ay", "o": "ow", "uh": "uu", "e": "ii"}
        for k in range(len(out) - 1, -1, -1):
            if out[k] in longmap:
                out[k] = longmap[out[k]]; break
    return out or ["uh"]


def _english_espeak(word: str) -> list[str] | None:
    """Optional higher-accuracy backend via espeak-ng, if installed. Returns None if unavailable."""
    try:
        from phonemizer import phonemize            # type: ignore
    except Exception:
        return None
    try:
        ipa = phonemize(word, language="en-us", backend="espeak", strip=True)
    except Exception:
        return None
    return _ipa_to_symbols(ipa)


# Minimal IPA -> anahad symbol map (for the optional espeak path; extend as needed).
_IPA = {
    "eɪ": "ei", "aɪ": "ay", "oʊ": "ow", "aʊ": "aw", "ɔɪ": "oy", "ɜ": "er", "ɝ": "er",
    "ɑ": "aa", "ɔ": "au", "æ": "ai", "ʌ": "uh", "ə": "a", "ɪ": "i", "iː": "ii", "i": "i",
    "ʊ": "u", "uː": "uu", "u": "uu", "ɛ": "e", "e": "e", "o": "o",
    "tʃ": "ch", "dʒ": "j", "ʃ": "sh", "ʒ": "zh", "θ": "th", "ð": "dh", "ŋ": "ng",
    "p": "p", "b": "b", "t": "t", "d": "d", "k": "k", "g": "g", "m": "m", "n": "n",
    "f": "f", "v": "v", "s": "s", "z": "z", "h": "h", "l": "l", "r": "r", "ɹ": "r",
    "j": "y", "w": "w",
}


def _ipa_to_symbols(ipa: str) -> list[str]:
    out, i, n = [], 0, len(ipa)
    while i < n:
        for L in (2, 1):
            if ipa[i:i + L] in _IPA:
                out.append(_IPA[ipa[i:i + L]]); i += L; break
        else:
            i += 1   # skip stress marks, length marks, unknowns
    return out


# ============================ dispatch ============================
def g2p(text: str, lang: str, backend: str = "rules") -> list[str]:
    """text -> flat list of phoneme symbols, with '_sp' between words."""
    lang = lang.lower()
    words = re.findall(r"[^\s]+", text.strip())
    syms: list[str] = []
    for wi, raw in enumerate(words):
        if wi:
            syms.append("_sp")
        word = re.sub(r"[^\w\u0900-\u097F]", "", raw)   # strip punctuation (keep Devanagari block)
        if not word:
            continue
        if lang in ("hi", "hin", "hindi"):
            syms += _hindi_word(word)
        elif lang in ("en", "eng", "english"):
            if backend == "espeak":
                es = _english_espeak(word)
                syms += es if es is not None else _english_word(word)
            else:
                syms += _english_word(word)
        else:
            raise ValueError(f"unsupported language {lang!r} (use 'en' or 'hi')")
    return syms


def text_to_ids(text: str, lang: str, backend: str = "rules") -> list[int]:
    """text -> phoneme IDs, wrapped with <bos>/<eos>."""
    syms = g2p(text, lang, backend)
    return [ph.BOS] + ph.symbols_to_ids(syms) + [ph.EOS]


if __name__ == "__main__":
    tests = [
        ("en", "hello world"),
        ("en", "my name is"),
        ("hi", "नमस्ते"),
        ("hi", "मेरा नाम"),
        ("hi", "राम"),
        ("hi", "भारत"),
    ]
    for lang, t in tests:
        syms = g2p(t, lang)
        print(f"[{lang}] {t!r:18} -> {' '.join(syms)}")
        print(f"       ids: {text_to_ids(t, lang)}")
