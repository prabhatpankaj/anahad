"""Phase-0 tests for the harmonic-plus-noise synthesizer."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from anahad.tts import synth  # noqa: E402


def test_shapes_and_length():
    c = synth.make_vowel(50, 120.0, [730.0, 1090.0])
    assert c.shape == (50, synth.N_CTRL)
    y = synth.render(c)
    assert y.shape == ((50 - 1) * synth.HOP,)
    assert y.dtype == np.float32


def test_deterministic():
    c = synth.make_vowel(40, 130.0, [500.0, 1500.0])
    assert np.array_equal(synth.render(c, seed=3), synth.render(c, seed=3))


def test_different_seed_changes_noise():
    c = synth.make_fricative(40)
    assert not np.array_equal(synth.render(c, seed=1), synth.render(c, seed=2))


def test_pitch_is_correct():
    c = synth.make_vowel(80, 150.0, [700.0, 1200.0])
    y = synth.render(c)
    seg = y[synth.SR // 8: synth.SR // 8 + 4096]
    ac = np.correlate(seg, seg, "full")[len(seg) - 1:]
    lo, hi = int(synth.SR / 400), int(synth.SR / 60)
    lag = lo + int(np.argmax(ac[lo:hi]))
    assert abs(synth.SR / lag - 150.0) < 6.0


def test_rejects_bad_controls():
    for bad in (np.zeros((1, synth.N_CTRL)), np.zeros((10, 5))):
        try:
            synth.render(bad)
            assert False, "should have raised"
        except ValueError:
            pass
