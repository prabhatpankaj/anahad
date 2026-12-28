"""Command-line text-to-speech: ``anahad-tts "hello" -o out.wav``.

Uses the neural Anahad model. If ``--voice`` is not given and no local checkpoint
is found, the weights are downloaded once from Hugging Face.
"""
from __future__ import annotations

import argparse
import os

HF_REPO = "prabhatpankaj/anahad-tts"
WEIGHTS_FILE = "anahad_v0.pt"
_LOCAL_CANDIDATES = ["voices/anahad_v0.pt", os.path.expanduser("~/.cache/anahad/anahad_v0.pt")]


def resolve_voice(voice: str | None) -> str:
    """Return a path to a checkpoint: the one given, a local default, or a HF download."""
    if voice:
        return voice
    for p in _LOCAL_CANDIDATES:
        if os.path.exists(p):
            return p
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=HF_REPO, filename=WEIGHTS_FILE)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="anahad-tts", description="Anahad text-to-speech (English / Hindi / Hinglish)")
    ap.add_argument("text", help="text to speak (Devanagari and/or Latin)")
    ap.add_argument("--lang", default="auto", choices=["en", "hi", "mixed", "auto"],
                    help="'en', 'hi', 'mixed'/'auto' for code-switched Hinglish (default: auto)")
    ap.add_argument("--voice", default=None, help="path to a checkpoint (default: local, else download from HF)")
    ap.add_argument("--speed", type=float, default=1.0, help="speaking rate multiplier (default: 1.0)")
    ap.add_argument("-o", "--out", default="out.wav", help="output WAV path (default: out.wav)")
    args = ap.parse_args(argv)

    from anahad.tts import Anahad, write_wav
    tts = Anahad(resolve_voice(args.voice))
    wav = tts.say(args.text, lang=args.lang, speed=args.speed)
    write_wav(args.out, wav, 24000)
    print(f"{len(wav) / 24000:.1f}s -> {args.out}")


if __name__ == "__main__":
    main()
