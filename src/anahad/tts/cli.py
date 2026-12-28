"""
anahad-tts command line: text -> phonemes -> (model) -> audio.wav

Until a trained voice exists (Phase 4), this uses an untrained random model, so the audio is NOT speech —
it only proves the full text->audio pipeline is wired. Once we have a trained voicepack, `--voice PATH`
will load it instead of the random model.

    python -m anahad.tts.cli "hello world" --lang en -o out.wav
    python -m anahad.tts.cli "नमस्ते" --lang hi -o out.wav
"""
from __future__ import annotations

import argparse
import numpy as np

from . import g2p, synth
from . import phonemes as ph
from .model import Model, Config


def synthesize(text: str, lang: str, *, backend: str = "rules", voice: str | None = None,
               length_scale: float = 1.0, seed: int = 7):
    ids = g2p.text_to_ids(text, lang, backend=backend)
    syms = ph.ids_to_symbols(ids)
    m = Model.load_npz(voice) if voice else Model.random(Config())
    audio = m.synthesize_ids(ids, length_scale=length_scale, seed=seed)
    return audio, syms


def main(argv=None):
    p = argparse.ArgumentParser(prog="anahad", description="tiny English/Hindi TTS (anahad)")
    p.add_argument("text")
    p.add_argument("--lang", required=True, choices=["en", "hi"])
    p.add_argument("--backend", default="rules", choices=["rules", "espeak"])
    p.add_argument("--voice", default=None, help="path to a trained voicepack .npz (omit = untrained)")
    p.add_argument("-o", "--out", default="out.wav")
    p.add_argument("--length-scale", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args(argv)

    audio, syms = synthesize(a.text, a.lang, backend=a.backend, voice=a.voice,
                             length_scale=a.length_scale, seed=a.seed)
    synth.write_wav(a.out, audio)
    note = "" if a.voice else "  (NOTE: untrained random model, not real speech yet)"
    print(f"text   : {a.text!r} ({a.lang})")
    print(f"voice  : {a.voice or 'untrained-random'}")
    print(f"phones : {' '.join(s for s in syms if s not in ('<bos>', '<eos>'))}")
    print(f"audio  : {audio.shape[0]/synth.SR:.2f}s -> {a.out}{note}")


if __name__ == "__main__":
    main()
