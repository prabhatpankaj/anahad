"""
anahad inference: text -> G2P -> acoustic model -> mel -> Vocos neural decoder -> waveform.

Runs on PyTorch and uses the Vocos (MIT) iSTFT decoder for natural quality. The acoustic model is
anahad's own (2.3M params), distilled from Kokoro. This is the v0 release model.

    from anahad.tts import Anahad
    tts = Anahad("voices/anahad_v0.pt")
    wav = tts.say("hello my name is anahad", lang="en")   # float32 @ 24 kHz
"""
from __future__ import annotations

import numpy as np
import torch

from . import acoustic as A
from . import ipa


class Anahad:
    def __init__(self, ckpt_path, device=None):
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.net, self.mean, self.std, self.vocab = A.load_ckpt(ckpt_path, self.device)
        from vocos import Vocos
        self.vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(self.device).eval()
        self.sr = A.SR

    @torch.no_grad()
    def say(self, text, lang="en", speed=1.0):
        """lang: 'en', 'hi', or 'mixed'/'auto' for code-switched Hinglish (per-word script routing)."""
        from . import kokoro_g2p                               # exact Kokoro phonemes (lazy: heavy import)
        ps = (kokoro_g2p.phonemes_mixed(text) if lang in ("mixed", "auto")
              else kokoro_g2p.phonemes(text, lang))
        ids = torch.tensor(ipa.encode(ps, self.vocab), dtype=torch.long, device=self.device)
        mel_n = self.net.infer(ids, speed=speed)              # [T, n_mels] normalised
        mel = (mel_n * self.std + self.mean).T.unsqueeze(0)    # [1, n_mels, T] denormalised log-mel
        wav = self.vocos.decode(mel).squeeze(0).detach().cpu().numpy().astype(np.float32)
        peak = np.abs(wav).max()
        return wav / peak * 0.97 if peak > 0 else wav


def write_wav(path, wav, sr=A.SR):
    import soundfile as sf
    sf.write(path, wav, sr)
