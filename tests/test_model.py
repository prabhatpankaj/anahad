"""Phase-1 tests for the ConvNeXt-1D acoustic+duration model."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from anahad.tts import model, synth  # noqa: E402


def _m():
    return model.Model.random(model.Config())


def test_param_count_in_target_band():
    m = _m()
    assert 26_000 <= m.n_weights <= 110_000, m.n_weights


def test_end_to_end_shapes():
    m = _m()
    ids = [1, 5, 9, 12, 3, 7, 2]
    x, dur = m.durations(ids)
    assert x.shape == (len(ids), m.cfg.d)
    assert dur.shape == (len(ids),) and (dur >= 1).all()
    h = m.controls(x, dur)
    assert h.shape == (int(dur.sum()), synth.N_CTRL)
    audio = m.synthesize_ids(ids)
    assert audio.shape == ((int(dur.sum()) - 1) * synth.HOP,)
    assert np.isfinite(audio).all()


def test_length_scale_changes_duration():
    m = _m()
    ids = [1, 2, 3, 4, 5]
    _, d_fast = m.durations(ids, length_scale=0.5)
    _, d_slow = m.durations(ids, length_scale=2.0)
    assert d_slow.sum() > d_fast.sum()


def test_rejects_out_of_range_ids():
    m = _m()
    for bad in ([-1, 2, 3], [0, m.cfg.vocab, 1]):
        try:
            m.durations(bad)
            assert False, "should have raised"
        except ValueError:
            pass


def test_deterministic_given_seed():
    m = _m()
    ids = [2, 4, 6, 8]
    assert np.array_equal(m.synthesize_ids(ids, seed=5), m.synthesize_ids(ids, seed=5))
