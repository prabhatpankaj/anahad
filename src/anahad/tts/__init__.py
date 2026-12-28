"""anahad.tts — text-to-speech for English, Hindi, and code-switched Hinglish.

Quick start::

    from anahad.tts import Anahad, write_wav
    tts = Anahad("voices/anahad_v0.pt")
    write_wav("out.wav", tts.say("hello, my name is anahad", lang="en"), 24000)

``Anahad`` loads lazily; importing this package does not import torch.
"""


def __getattr__(name):
    # Lazy re-export so `import anahad.tts` stays cheap (no torch at import time).
    if name in ("Anahad", "write_wav"):
        from . import tts2
        return getattr(tts2, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["Anahad", "write_wav"]
