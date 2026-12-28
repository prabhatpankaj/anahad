"""
Audio analysis for anahad-tts (Phase 3): waveform -> the 66 synth controls.

This is the inverse of synth.py. It lets us do analysis-resynthesis (audio -> controls -> audio) to
prove the harmonic-plus-noise representation can carry real speech, and it produces the regression
TARGETS the model is trained to predict in Phase 4.

    analyze(audio, sr) -> controls [T, 66]   (same layout synth.render consumes)

Method (classic, light, numpy-only):
  * STFT (Hann, win=1024, hop=256).
  * F0 + voicing per frame by normalized autocorrelation.
  * Spectral envelope -> 40 harmonic mel bands and 24 noise mel bands (triangular filterbank, log).
  * Voicing gates harmonic vs noise at resynthesis (as in synth.render).
"""
from __future__ import annotations

import numpy as np

from . import synth

SR = synth.SR
HOP = synth.HOP
N_FFT = synth.N_FFT
HARM_BANDS = synth.HARM_BANDS
NOISE_BANDS = synth.NOISE_BANDS
N_CTRL = synth.N_CTRL
F0_MIN, F0_MAX = 70.0, 400.0


def _mel_filterbank(n_bands: int, n_bins: int, sr: int = SR) -> np.ndarray:
    """Triangular mel filterbank [n_bands, n_bins] peaking at synth.mel_centres()."""
    bin_f = np.fft.rfftfreq(N_FFT, 1.0 / sr)
    centres = synth.mel_centres(n_bands)
    edges = np.concatenate([[0.0], centres, [sr / 2]])
    fb = np.zeros((n_bands, n_bins))
    for b in range(n_bands):
        lo, c, hi = edges[b], edges[b + 1], edges[b + 2]
        left = (bin_f - lo) / max(c - lo, 1e-6)
        right = (hi - bin_f) / max(hi - c, 1e-6)
        fb[b] = np.clip(np.minimum(left, right), 0.0, None)
    return fb


_FB_HARM = _mel_filterbank(HARM_BANDS, N_FFT // 2 + 1)
_FB_NOISE = _mel_filterbank(NOISE_BANDS, N_FFT // 2 + 1)
_WIN = np.hanning(N_FFT)


def _median_filter(x: np.ndarray, k: int) -> np.ndarray:
    """1-D median filter, odd window k, edge-replicated."""
    if k <= 1 or x.size == 0:
        return x
    pad = k // 2
    xp = np.pad(x, pad, mode="edge")
    return np.array([np.median(xp[i:i + k]) for i in range(x.size)])


def _frame(audio: np.ndarray, n_frames: int) -> np.ndarray:
    """Centred frames [n_frames, N_FFT] with reflect padding."""
    pad = N_FFT // 2
    a = np.pad(audio, pad, mode="reflect")
    out = np.zeros((n_frames, N_FFT))
    for i in range(n_frames):
        s = i * HOP
        out[i] = a[s:s + N_FFT]
    return out


def _f0_voicing(frames: np.ndarray):
    """Per-frame F0 (Hz) and voicing (0..1) via normalized autocorrelation."""
    t = frames.shape[0]
    f0 = np.zeros(t)
    voic = np.zeros(t)
    lag_lo, lag_hi = int(SR / F0_MAX), int(SR / F0_MIN)
    for i in range(t):
        x = frames[i] * _WIN
        x = x - x.mean()
        energy = np.dot(x, x) + 1e-9
        ac = np.correlate(x, x, "full")[N_FFT - 1:]
        seg = ac[lag_lo:lag_hi]
        if seg.size == 0:
            continue
        k = int(np.argmax(seg))
        peak = seg[k] / energy
        if peak > 0.35:                      # periodic enough -> voiced
            f0[i] = SR / (lag_lo + k)
            voic[i] = min(1.0, peak)

    # ---- clean up F0: octave-error correction + median smoothing on voiced frames ----
    idx = np.where(f0 > 0)[0]
    if idx.size >= 3:
        vf = f0[idx].copy()
        med = np.median(vf)
        # fix obvious octave jumps against the global median
        vf = np.where(vf > 1.6 * med, vf / 2.0, vf)
        vf = np.where(vf < 0.6 * med, vf * 2.0, vf)
        vf = _median_filter(vf, 5)
        f0[idx] = vf

    # fill unvoiced F0 by interpolation so pitch is continuous through the synth
    if idx.size >= 2:
        f0 = np.interp(np.arange(t), idx, f0[idx])
    elif idx.size == 1:
        f0[:] = f0[idx[0]]
    else:
        f0[:] = 130.0
    voic = _median_filter(voic, 3)           # de-speckle the voicing decision
    return np.clip(f0, F0_MIN, F0_MAX), voic


def analyze(audio: np.ndarray, sr: int = SR) -> np.ndarray:
    """Waveform -> controls [T, 66]."""
    audio = np.asarray(audio, dtype=np.float64)
    if sr != SR:
        raise ValueError(f"expected {SR} Hz audio, got {sr}")
    n = audio.shape[0]
    t = max(2, n // HOP + 1)
    frames = _frame(audio, t)

    mag = np.abs(np.fft.rfft(frames * _WIN, axis=1))          # [T, n_bins]
    harm_e = mag @ _FB_HARM.T                                  # [T, HARM_BANDS]
    noise_e = mag @ _FB_NOISE.T                                # [T, NOISE_BANDS]
    log_harm = np.log(harm_e + 1e-5)
    log_noise = np.log(noise_e + 1e-5)

    f0, voic = _f0_voicing(frames)

    ctrl = np.zeros((t, N_CTRL))
    ctrl[:, 0] = np.log(f0)
    ctrl[:, 1] = voic * 12.0 - 6.0                            # soft 0..1 -> logit-ish
    ctrl[:, 2:2 + HARM_BANDS] = log_harm
    ctrl[:, 2 + HARM_BANDS:] = log_noise
    return ctrl


def resynthesize(audio: np.ndarray, sr: int = SR, seed: int = 7) -> np.ndarray:
    """Convenience: audio -> controls -> audio (the round trip)."""
    return synth.render(analyze(audio, sr), seed=seed)


if __name__ == "__main__":
    import os
    import wave
    for name in ("en_hello", "hi_namaste"):
        p = os.path.join(os.path.dirname(__file__), "..", "..", "data", "ref", f"{name}.wav")
        p = os.path.abspath(p)
        if not os.path.exists(p):
            continue
        w = wave.open(p)
        a = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float64) / 32768.0
        ctrl = analyze(a)
        out = synth.render(ctrl)
        outp = os.path.join(os.path.dirname(p), f"{name}_resynth.wav")
        synth.write_wav(outp, out)
        vr = (ctrl[:, 1] > 0).mean()
        print(f"{name}: {len(a)/SR:.2f}s -> {ctrl.shape[0]} frames, voiced {vr*100:.0f}% -> {os.path.relpath(outp)}")
