# Reverse-engineering sanoTTS (the "tiny voice" family)

Source studied: `github.com/ampixa/sanoTTS` @ `master` (cloned read-only into `reference/`).
Focus: the tiny/nano voice path (`pypkg/sanotts/nano_tiny.py`, `nano_dsp.py`, `piper_g2p.py`,
`qr/qr_to_tts.py`), the SNT1 model format, and the distillation pipeline (`tools/train_roota_piper_*`).

> The reference is **GPL-3.0-or-later** (copyleft inherited from bundled eSpeak NG). We keep it in
> `reference/` (git-ignored) for study only. Our code is a clean reimplementation of what are, at bottom,
> standard techniques (ConvNeXt-1D, harmonic-plus-noise vocoding, knowledge distillation). See
> `PLAN.md` for the licensing stance.

---

## 1. The big idea (why 9k–110k params is enough)

A normal neural TTS spends millions of parameters because a neural **vocoder** generates the 22–24 kHz
waveform sample-by-sample. sanoTTS **does not do that**. It splits the problem:

- A **tiny neural network** predicts only *frame-rate control signals* (~94 frames/sec): pitch, voicing,
  and two spectral envelopes.
- A **fixed, parameter-free DSP synthesizer** (classic harmonic-plus-noise / source-filter) turns those
  controls into the waveform.

The network never sees or emits audio samples or a mel spectrogram — it emits 66 numbers per 256-sample
frame. That is the entire reason the model is 1000× smaller than a neural vocoder.

```
text ──► [G2P: espeak-ng / lexicon] ──► phoneme IDs (Piper id-space)
      ──► [tiny net: ConvNeXt-1D] ──► durations + per-frame 66 controls
      ──► [HNM DSP synth: fixed] ──► 24 kHz waveform
```

The news framing ("eSpeak generates the sound") is **wrong**: eSpeak only does text→phonemes. The
66-control HNM synth is sanoTTS's own and is what makes the sound.

---

## 2. The tiny network (`nano_tiny.py`)

Pure NumPy, no torch/onnx. Two stacks of the **same ConvNeXt-1D block**, with a duration step between.

**Block** (`_block`, lines 143–154) — per phoneme/frame, operating on `[T, d]`:
1. **Depthwise 1-D conv**, kernel `kern` (odd), zero-padded `kern//2` each side.
2. **LayerNorm**.
3. **Pointwise MLP**: `d → d*mult → d` with **GELU** (exact-erf).
4. **Gated residual**: `x + gamma * y` (per-channel learned `gamma`).

**Forward pass:**
1. **Embed + project**: `emb[ids] @ proj_w.T + proj_b` → `[N, d]`.
2. **`n_tok` token blocks** (phoneme-level context).
3. **Duration head**: `logd = x·dur_w + dur_b`; `dur = round(expm1(logd) * length_scale)`, min 1.
   (log-domain duration, i.e. the model predicts `log(1+frames)`.)
4. **Upsample** tokens by their durations, and add **3 positional features** per frame via `pos_w`:
   `a = (pos+0.5)/dur`, `1-a`, `log(dur)/3` — i.e. where-in-the-phone + phone-length.
5. **`n_frm` frame blocks** (frame-level smoothing/context).
6. **Head** → `[T, 66]` controls.

**The 66 controls** (`N_OUT=66 = 1 + 1 + 40 + 24`):
| slot | count | meaning |
|---|---|---|
| 0 | 1 | log pitch (F0) |
| 1 | 1 | voicing logit |
| 2–41 | 40 | harmonic log-envelope bands (mel-spaced) |
| 42–65 | 24 | noise log-envelope bands (mel-spaced) |

Tiny dims (e.g. `en-hfc-26k`): small `e` (embedding), small `d` (channels), a handful of blocks. All weights
are **f16**.

---

## 3. The SNT1 model format (`parse_blob`, lines 85–140)

A single little-endian blob, `tiny_f16.bin`. Also read by the C99 (`mcu/src/snt_tiny.c`) and JS
(`web/tiny_voice.js`) runtimes — one format, three runtimes.

```
0    char[4] "SNT1"; u16 version(1); u16 header_bytes(64)
8    u16 vocab, e, d, n_tok, n_frm, kern, mult, n_out(66)
24   u16 harm_bands(40), noise_bands(24), noise_fft(1024), flags
32   u32 n_weights; f32 reserved; 24 zero bytes
64   f32[80] theta            # harmonic phase constants (the synth's only stored numbers)
384  f16[n_weights]           # emb, proj, token blocks, dur, pos, frame blocks, head (in order)
```

A block's weights in order: `dw_w[d,kern], dw_b[d], norm_w[d], norm_b[d], p1_w[d*mult,d], p1_b[d*mult],
p2_w[d,d*mult], p2_b[d], gamma[d]`.

Total stored numbers = network weights + 80 theta. For the QR voice that's **8,979**.

---

## 4. The harmonic-plus-noise synth (`nano_dsp.py`)

Constants: `SR=24000, HOP=256, N_FFT=1024, N_HARM=80, HARM_BANDS=40, NOISE_BANDS=24`.
Contract: controls `[T,66]` → `(T-1)*256` samples @ 24 kHz. Deterministic; noise is a counter-based hash
so streaming == one-shot to float rounding.

Per frame:
- **Harmonics**: up to 80 sinusoids locked to F0 (running-sum phase), amplitudes from the 40-band harmonic
  envelope interpolated in mel; phases are **minimum-phase** of the envelope plus the 80 `theta` constants.
  Rendered via a **1024-point wavetable with Catmull-Rom (cubic) interpolation** (max error 1.1e-4 of peak).
- **Noise**: white noise shaped by the 24-band noise envelope, synthesized by **iSTFT** overlap-add
  (the same iSTFT as the nano neural path, `nano.py`).
- Voicing logit gates harmonic vs noise energy.

This is the only "decoder". It has **no learned weights** beyond the 80 phase constants.

---

## 5. Front end / G2P (`piper_g2p.py`, `frontend.py`, `nano_g2p.py`)

Two interchangeable ways to reach the **Piper phoneme-id space**:
1. **espeak-ng** via phonemizer-fork, then Piper's exact `phonemes_to_ids` framing (`frontend.py`).
   Works for **any espeak language, including Hindi (`hi`)**. This is the default and the simplest.
2. **espeak-free lexicon** (`nano_g2p.py`): misaki's Apache-2.0 English dictionaries + a tiny NumPy
   out-of-vocabulary predictor, with a mapping layer (`piper_g2p.py`) that reconciles misaki's compressed
   phoneme alphabet with the espeak codepoints Piper was trained on. **English only** today.

Key point for us: **Hindi G2P is free via espeak-ng `hi`**, and Hindi's Devanagari is far more phonetic than
English, so a rule-based espeak-free Hindi G2P is also realistic later.

---

## 6. Training = distillation from a Piper VITS teacher (`tools/train_roota_piper_*`)

The tiny student is **distilled from a full Piper/VITS teacher voice**, not trained from raw audio:
- `build_piper_vits_roota_probe_pack.py` — run the teacher over a sentence set, capture its internal signals.
- `train_roota_piper_duration_student.py` — student learns the teacher's phoneme durations.
- `train_roota_piper_latent_student.py` — student learns the teacher's acoustic latents (→ the 66 controls).
- `train_roota_piper_decoder_student.py` — align the HNM synth to the teacher's audio.
- `train_roota_joint_*_finetune.py` — joint finetune end-to-end.
- `export_*_q8.py` / repack — export int8 / f16, build the package.

So the recipe is: **pick a good open Piper teacher → generate a probe pack → distill duration + controls →
fit the HNM synth → quantize**. Piper has both **English and Hindi** voices, which is exactly what we need.

---

## 7. Quantization to the QR code (`qr/qr_to_tts.py`, `tools/mcu_quant_sim.py`, `qat_ste.py`)

- Baseline: 8,979 × f16 = 18.3 KB. QR voice: **2,795 bytes = 2.49 bits/param**.
- `qat_ste.py` = **quantization-aware training with straight-through estimator**; `mcu_quant_sim.py`
  simulates the low-bit effect. A fractional 2.49 bits/param implies **codebook / vector quantization**
  (cluster weights into a tiny shared codebook, store indices + the codebook), not plain integer rounding.
- Packed into one **QR Version 40-L** code and served from a URL `#fragment` (decoded in RAM in the browser).
  The "QR code" is a delivery gimmick; the engineering is the sub-100k model + HNM synth.

---

## 8. Measured quality (reference's own numbers, developer-reported)

| voice | params | WER↓ | UTMOS↑ |
|---|---|---|---|
| QR (9.0k @ 2.49-bit) | 8,979 | 11.04% | 2.46 |
| 9.0k @ f16 | 8,979 | 6.09% | 2.92 |
| en-hfc-26k | 26,435 | 4.23% | 3.69 |
| en-hfc-nano | 110,143 | 3.89% | 4.19 |
| heart | ~888k | 2.83% | 4.05 |

Takeaway for our target: **~26k–110k params is the sweet spot** for usable-but-tiny. The 9k QR point is a
demo. We'll aim at the 26k–110k range per language.
