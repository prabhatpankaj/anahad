# anahad-tts — build plan (Hindi + English, light)

**anahad** (अनाहद = "sound"). A tiny, sanoTTS-style TTS for **English and Hindi only**: a small ConvNeXt-1D
network that predicts frame-rate controls, driven through a fixed harmonic-plus-noise synth. Target:
**~26k–110k parameters per voice**, pure-NumPy inference first, then optional WASM/C.

See `REVERSE_ENGINEERING.md` for how the reference works. This file is *our* plan.

## Goals & non-goals
- **In scope:** English + Hindi, one small voice each; CPU/pure-NumPy inference; ~24 kHz output; a clean,
  readable codebase we own.
- **Out of scope (for now):** other languages, microcontroller/WASM ports, QR packaging (a gimmick), SOTA quality.

## Architecture (reused, reimplemented cleanly)
- **G2P:** espeak-ng for both `en` and `hi` (phoneme IDs). Hindi is highly phonetic, so a rule-based
  Devanagari G2P is a realistic later step to drop the espeak dependency.
- **Model:** our own `anahad/model.py` — embedding → N ConvNeXt-1D blocks → duration head → upsample +
  positional features → M ConvNeXt-1D blocks → 66-control head. (Clean reimplementation; same math class.)
- **Synth:** our own `anahad/synth.py` — harmonic-plus-noise vocoder (F0 + voicing + 40 harmonic + 24 noise
  bands → 24 kHz). Deterministic.
- **Format:** our own simple container (NPZ to start; a compact binary later). We are NOT bound to SNT1.

## Licensing stance (important)
- The reference is **GPL-3.0** because it *bundles* espeak-ng. espeak-ng itself is GPL.
- If we call espeak-ng at **training time only** (to label the teacher's phonemes) and ship a **lexicon/rule
  G2P at inference**, our shipped runtime can stay permissive (MIT/Apache).
- **Decision:** espeak-ng is fine for the first working version (fast path). Before any distribution, revisit
  to either (a) accept GPL, or (b) swap in an espeak-free G2P (English lexicon like the reference; Hindi
  Devanagari rules). Track this in an issue; don't copy GPL code from `reference/`.

## Teachers (distillation sources)
- **English:** a Piper/VITS English voice (e.g. an `en_US` hfc/amy-class voice).
- **Hindi:** a Piper Hindi voice (`hi_IN-*`, e.g. pratham / priyamvada). Verify availability & license first.
- Recipe (from reference §6): probe-pack the teacher → distill duration → distill the 66 controls →
  fit the HNM synth → (optional) joint finetune → quantize.

## Phased plan
1. **Phase 0 — scaffold & synth** *(start here)*: implement `synth.py` (HNM vocoder) + a tiny hand-set
   control generator, and prove we can make an intelligible vowel/sine from controls. No training yet.
2. **Phase 1 — model forward pass**: implement `model.py` (ConvNeXt-1D + duration + control head) and a
   NumPy inference path; load random/あtest weights and confirm shapes end-to-end (phoneme IDs → audio).
3. **Phase 2 — G2P**: wire espeak-ng for `en` + `hi` → Piper id-space; add a tiny OOV/normalizer.
4. **Phase 3 — teacher & probe pack**: fetch a Piper `en` + `hi` teacher, build a sentence probe pack
   (phonemes, durations, audio).
5. **Phase 4 — distillation training**: duration student → control student → synth fit (PyTorch for
   training; export to NumPy/our format for inference).
6. **Phase 5 — eval & quantize**: WER (ASR) + a MOS proxy; f16 then codebook quantization toward ~2–4 bits.

## Repo layout
```
anahad-tts/
  docs/            REVERSE_ENGINEERING.md, PLAN.md
  src/anahad/      synth.py, model.py, g2p.py, format.py, cli.py
  tests/           unit tests (synth determinism, shape checks, g2p)
  data/            teachers/, probe/ (git-ignored)
  reference/       sanoTTS clone (GPL, git-ignored, study only)
```

## Immediate next step
Phase 0: write `src/anahad/synth.py` (harmonic-plus-noise vocoder) and a smoke test that renders a short
vowel from hand-set controls to a `.wav`, so we hear the synth before any model/training exists.
