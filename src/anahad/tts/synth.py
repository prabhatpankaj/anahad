"""
Harmonic-plus-noise vocoder for anahad-tts (Phase 0).

This is the fixed, parameter-free "decoder". A model (later phases) predicts per-frame CONTROLS;
this file turns controls into a waveform. Written from scratch (standard source-filter / HNM DSP),
informed by the sanoTTS analysis in docs/REVERSE_ENGINEERING.md but not copied from it.

Control layout, one row per HOP-sample frame, shape [T, N_CTRL]:
    [0]            log F0   (natural log of pitch in Hz)
    [1]            voicing  (logit; sigmoid -> 0..1 mix between harmonics and noise)
    [2 : 2+HB]     harmonic log-envelope, HB mel-spaced bands
    [2+HB : N_CTRL] noise   log-envelope, NB mel-spaced bands

render(controls) -> float32 mono waveform at SR, length (T-1)*HOP.
Deterministic: the noise is drawn from a seeded RNG, so output is reproducible.
"""
from __future__ import annotations

import math
import wave

import numpy as np

SR = 24_000          # output sample rate
HOP = 256            # samples per control frame  (~94 frames/sec)
N_FFT = 1024         # noise synthesis window
N_HARM = 90          # max harmonics
HARM_BANDS = 80      # harmonic envelope resolution (finer -> crisper formants)
NOISE_BANDS = 40     # noise envelope resolution
N_CTRL = 2 + HARM_BANDS + NOISE_BANDS   # 122
F0_MIN, F0_MAX = 60.0, 500.0

# Fixed per-harmonic phase dispersion. All-in-phase harmonics make a buzzy impulse ("robot" tone);
# dispersing the phases spreads the glottal pulse and sounds far more natural. Deterministic.
THETA = np.random.default_rng(1234).uniform(0.0, 2.0 * np.pi, N_HARM)


# ---- mel helpers -------------------------------------------------------------
def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, float) / 700.0)


def mel_centres(n_bands: int, fmax: float = SR / 2) -> np.ndarray:
    """Centre frequency (Hz) of each envelope band, evenly spaced in mel."""
    mels = np.linspace(0.0, _hz_to_mel(fmax), n_bands)
    return 700.0 * (10.0 ** (mels / 2595.0) - 1.0)


def _interp_log_env(log_env: np.ndarray, freqs: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """log_env [B] (per band) sampled at arbitrary `freqs` [K], linear in mel. Returns LINEAR amplitude."""
    n = centres.size
    mel_c = _hz_to_mel(centres)
    mel_f = _hz_to_mel(np.maximum(freqs, 0.0))
    pos = np.clip(mel_f / mel_c[-1] * (n - 1), 0.0, n - 1)
    lo = np.clip(np.floor(pos).astype(np.int64), 0, n - 2)
    a = pos - lo
    v = log_env[lo] * (1.0 - a) + log_env[lo + 1] * a
    return np.exp(v)


def _interp_log_env_frames(log_env: np.ndarray, freqs: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """Vectorized per-frame: log_env [T, B], freqs [T] -> linear amplitude [T]."""
    t, b = log_env.shape
    mel_c = _hz_to_mel(centres)
    mel_f = _hz_to_mel(np.maximum(freqs, 0.0))
    pos = np.clip(mel_f / mel_c[-1] * (b - 1), 0.0, b - 1)
    lo = np.clip(np.floor(pos).astype(np.int64), 0, b - 2)
    a = pos - lo
    rows = np.arange(t)
    v = log_env[rows, lo] * (1.0 - a) + log_env[rows, lo + 1] * a
    return np.exp(v)


def _upsample_frames(x: np.ndarray, n_samples: int) -> np.ndarray:
    """Linear-interpolate a per-frame signal x [T] to n_samples (frame i is at sample i*HOP)."""
    t = x.shape[0]
    fp = np.arange(n_samples) / HOP
    i = np.clip(fp.astype(np.int64), 0, t - 2)
    a = fp - i
    return x[i] * (1.0 - a) + x[i + 1] * a


# ---- the synthesizer ---------------------------------------------------------
def render(controls: np.ndarray, seed: int = 7) -> np.ndarray:
    """Controls [T, N_CTRL] -> float32 waveform, (T-1)*HOP samples at SR."""
    controls = np.asarray(controls, dtype=np.float64)
    if controls.ndim != 2 or controls.shape[1] != N_CTRL:
        raise ValueError(f"controls must be [T, {N_CTRL}], got {controls.shape}")
    t = controls.shape[0]
    if t < 2:
        raise ValueError("need at least 2 frames")
    n = (t - 1) * HOP

    log_f0 = controls[:, 0]
    voicing = 1.0 / (1.0 + np.exp(-controls[:, 1]))              # [T]
    harm_env = controls[:, 2:2 + HARM_BANDS]                      # [T, HB]
    noise_env = controls[:, 2 + HARM_BANDS:]                      # [T, NB]

    f0 = np.clip(np.exp(log_f0), F0_MIN, F0_MAX)                  # [T] Hz
    harm_c = mel_centres(HARM_BANDS)

    # Per-sample instantaneous pitch & voicing (continuous phase across frames).
    f0_s = _upsample_frames(f0, n)
    voic_s = _upsample_frames(voicing, n)
    base_phase = np.cumsum(2.0 * np.pi * f0_s / SR)              # fundamental phase [N]

    # ---- harmonic (voiced) part: additive sinusoids locked to f0, with phase dispersion ----
    voiced = np.zeros(n)
    nyq = (SR / 2) * 0.98
    for k in range(1, N_HARM + 1):
        fk_frame = k * f0                                        # [T] this harmonic's freq per frame
        alive = fk_frame < nyq
        if not alive.any():
            break
        ak = _interp_log_env_frames(harm_env, fk_frame, harm_c)  # [T] vectorized
        ak = np.where(alive, ak, 0.0)
        amp_s = _upsample_frames(ak, n)
        voiced += amp_s * np.sin(k * base_phase + THETA[k - 1])  # fixed dispersion -> natural tone
    voiced *= voic_s

    # ---- noise (unvoiced) part: white noise shaped by the noise envelope, overlap-add ----
    rng = np.random.default_rng(seed)
    noise = _shaped_noise(noise_env, n, rng)
    noise *= (1.0 - voic_s)

    out = voiced + noise
    peak = np.max(np.abs(out))
    if peak > 1.0:
        out = out / peak
    return out.astype(np.float32)


def _shaped_noise(noise_env: np.ndarray, n: int, rng) -> np.ndarray:
    """White noise filtered frame-by-frame by the noise log-envelope, Hann overlap-add."""
    nb = noise_env.shape[0]
    centres = mel_centres(NOISE_BANDS)
    win = np.hanning(N_FFT)
    bin_freqs = np.fft.rfftfreq(N_FFT, 1.0 / SR)
    n_frames = (n + N_FFT) // HOP
    buf_len = (n_frames - 1) * HOP + N_FFT       # fits every frame's overlap-add window
    out = np.zeros(buf_len)
    norm = np.zeros(buf_len)
    for f in range(n_frames):
        start = f * HOP
        frame_idx = min(int(round(start / HOP)), nb - 1)
        gain = _interp_log_env(noise_env[frame_idx], bin_freqs, centres)   # [N_BINS] linear
        spec = (rng.standard_normal(bin_freqs.size) + 1j * rng.standard_normal(bin_freqs.size)) * gain
        seg = np.fft.irfft(spec, N_FFT) * win
        out[start:start + N_FFT] += seg
        norm[start:start + N_FFT] += win ** 2
    out = out[:n] / np.maximum(norm[:n], 1e-8)
    return out * 0.05   # modest default noise level


# ---- helpers to hand-build controls (for the Phase-0 smoke test) -------------
def make_vowel(n_frames: int, f0_hz: float, formants_hz, bw=120.0) -> np.ndarray:
    """A steady voiced vowel: formant peaks in the harmonic envelope, quiet noise."""
    c = np.zeros((n_frames, N_CTRL))
    c[:, 0] = math.log(f0_hz)
    c[:, 1] = 6.0                       # strongly voiced
    hc = mel_centres(HARM_BANDS)
    env = np.full(HARM_BANDS, -6.0)     # low floor (log amplitude)
    for ff in formants_hz:
        env += 5.0 * np.exp(-0.5 * ((hc - ff) / bw) ** 2)
    c[:, 2:2 + HARM_BANDS] = env
    c[:, 2 + HARM_BANDS:] = -8.0        # almost no noise
    return c


def make_fricative(n_frames: int, lo=4000.0, hi=10000.0) -> np.ndarray:
    """An unvoiced fricative: no harmonics, high-frequency noise band."""
    c = np.zeros((n_frames, N_CTRL))
    c[:, 0] = math.log(120.0)
    c[:, 1] = -6.0                      # unvoiced
    c[:, 2:2 + HARM_BANDS] = -12.0
    nc = mel_centres(NOISE_BANDS)
    env = np.full(NOISE_BANDS, -10.0)
    env[(nc >= lo) & (nc <= hi)] = 2.0
    c[:, 2 + HARM_BANDS:] = env
    return c


def write_wav(path: str, audio: np.ndarray, sr: int = SR) -> None:
    a = np.clip(audio, -1.0, 1.0)
    pcm = (a * 32767.0).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


if __name__ == "__main__":
    import os
    out_dir = os.path.join(os.path.dirname(__file__), "..", "..", "data")
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    # ~0.6 s each (frame rate ~94/s)
    ah = make_vowel(60, 120.0, [730.0, 1090.0, 2440.0])   # "ah" as in father
    ee = make_vowel(60, 140.0, [270.0, 2290.0, 3010.0])   # "ee" as in see
    s = make_fricative(50)

    write_wav(os.path.join(out_dir, "demo_ah.wav"), render(ah))
    write_wav(os.path.join(out_dir, "demo_ee.wav"), render(ee))
    write_wav(os.path.join(out_dir, "demo_s.wav"), render(s))
    # a tiny "sequence": ah -> ee -> s
    seq = np.vstack([ah, ee, s])
    write_wav(os.path.join(out_dir, "demo_seq.wav"), render(seq))
    print("wrote:", ", ".join(f"data/demo_{x}.wav" for x in ("ah", "ee", "s", "seq")))
    print(f"SR={SR} HOP={HOP} N_CTRL={N_CTRL} (1 + 1 + {HARM_BANDS} harmonic + {NOISE_BANDS} noise)")
