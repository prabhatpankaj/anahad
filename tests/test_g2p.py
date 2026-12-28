"""Phase-2 tests for the English + Hindi G2P."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from anahad.tts import g2p  # noqa: E402
from anahad.tts import phonemes as ph  # noqa: E402


def test_hindi_final_schwa_deletion():
    # राम -> raam (final inherent schwa dropped), not raama
    assert g2p.g2p("राम", "hi") == ["r", "aa", "m"]


def test_hindi_halant_kills_schwa():
    # नमस्ते -> na-ma-s-te  (स् has halant)
    assert g2p.g2p("नमस्ते", "hi") == ["n", "a", "m", "a", "s", "t", "e"]


def test_hindi_matra_and_wordspace():
    assert g2p.g2p("मेरा नाम", "hi") == ["m", "e", "r", "aa", "_sp", "n", "aa", "m"]


def test_hindi_anusvara_nasal():
    # ं should emit a nasalization marker
    assert "nas" in g2p.g2p("हिंदी", "hi")


def test_english_lexicon_words():
    assert g2p.g2p("hello world", "en") == ["h", "e", "l", "ow", "_sp", "w", "er", "l", "d"]


def test_english_rule_fallback_runs():
    # a non-lexicon word still produces valid symbols
    syms = g2p.g2p("bright", "en")
    assert all(s in ph.SYM_TO_ID for s in syms) and len(syms) > 0


def test_ids_wrapped_with_bos_eos():
    ids = g2p.text_to_ids("राम", "hi")
    assert ids[0] == ph.BOS and ids[-1] == ph.EOS


def test_all_symbols_in_inventory():
    for lang, t in [("en", "the quick brown fox"), ("hi", "भारत एक देश है")]:
        for s in g2p.g2p(t, lang):
            assert s in ph.SYM_TO_ID, s


def test_unsupported_language_raises():
    try:
        g2p.g2p("hola", "es")
        assert False
    except ValueError:
        pass
