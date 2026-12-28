"""
anahad v2 acoustic model (PyTorch): phonemes -> Vocos mel-spectrogram.

This is the "distilled" model. It mirrors the v0/v1 ConvNeXt-1D architecture (encoder -> duration +
length-regulated decoder) but its target is the 100-bin log-mel that the Vocos neural decoder consumes,
instead of the 122 DSP controls. Alignment is learned with Monotonic Alignment Search (no external labels).
At inference the predicted mel is denormalised and handed to Vocos (MIT) for natural waveform synthesis.

The model is used by tools/train_acoustic.py (training) and anahad.tts.tts2 (inference).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_MELS = 100           # Vocos vocos-mel-24khz
HOP = 256
N_FFT = 1024
SR = 24000


@dataclass
class ACfg:
    vocab: int
    e: int = 64
    d: int = 192
    kern: int = 7
    mult: int = 3
    n_enc: int = 4
    n_dec: int = 6
    n_mels: int = N_MELS


class Block(nn.Module):
    """ConvNeXt-1D: depthwise conv -> LayerNorm -> MLP(GELU) -> gated residual."""

    def __init__(self, d, kern, mult):
        super().__init__()
        self.dw = nn.Conv1d(d, d, kern, padding=kern // 2, groups=d)
        self.norm = nn.LayerNorm(d)
        self.p1 = nn.Linear(d, d * mult)
        self.p2 = nn.Linear(d * mult, d)
        self.gamma = nn.Parameter(torch.full((d,), 1e-3))

    def forward(self, x):                                   # x [T, d]
        y = self.dw(x.T.unsqueeze(0)).squeeze(0).T
        y = self.norm(y)
        y = self.p2(F.gelu(self.p1(y)))
        return x + self.gamma * y


class Acoustic(nn.Module):
    def __init__(self, cfg: ACfg):
        super().__init__()
        self.cfg = cfg
        d = cfg.d
        self.emb = nn.Embedding(cfg.vocab, cfg.e)
        self.proj = nn.Linear(cfg.e, d)
        self.enc = nn.ModuleList([Block(d, cfg.kern, cfg.mult) for _ in range(cfg.n_enc)])
        self.dur = nn.Linear(d, 1)
        self.mu = nn.Linear(d, cfg.n_mels)                  # per-phoneme prior (MAS only)
        self.pos = nn.Linear(3, d)
        self.dec = nn.ModuleList([Block(d, cfg.kern, cfg.mult) for _ in range(cfg.n_dec)])
        self.head = nn.Linear(d, cfg.n_mels)

    def encode(self, ids):                                  # ids [N] -> h [N, d]
        x = self.proj(self.emb(ids))
        for b in self.enc:
            x = b(x)
        return x

    def _frames(self, h, dur):
        idx = torch.repeat_interleave(torch.arange(dur.size(0), device=h.device), dur)
        start = torch.cumsum(dur, 0) - dur
        pos = torch.arange(idx.size(0), device=h.device) - start[idx]
        dd = dur[idx].float()
        a = (pos + 0.5) / dd
        pf = torch.stack([a, 1.0 - a, torch.log(dd) / 3.0], 1)
        hf = h[idx] + self.pos(pf)
        for b in self.dec:
            hf = b(hf)
        return self.head(hf)

    def decode(self, h, dur):                               # teacher-forced durations -> mel [T, n_mels]
        return self._frames(h, dur)

    @torch.no_grad()
    def infer(self, ids, speed=1.0, min_dur=1):
        h = self.encode(ids)
        logd = self.dur(h).squeeze(-1)
        dur = torch.clamp(torch.round(torch.expm1(logd) / speed).long(), min=min_dur)
        return self._frames(h, dur)                         # [T, n_mels]


@torch.no_grad()
def mas(x, mu):
    """Monotonic Alignment Search. x [T,C] target mel, mu [N,C] per-phoneme means -> durations [N].

    Vectorised over phonemes: the DP recurrence is sequential in time t but the update across all N
    phonemes at each t is a single numpy vector op, so this is ~N x faster than the double loop.
    """
    T, N = x.shape[0], mu.shape[0]
    # -log N(x_t; mu_n): squared-error cost, computed without the [T,N,C] tensor
    lp = (-0.5 * ((x * x).sum(-1)[:, None] - 2.0 * (x @ mu.T) + (mu * mu).sum(-1)[None, :])).cpu().numpy()
    NEG = -1e18
    n_idx = np.arange(N)
    Q = np.full(N, NEG)
    Q[0] = lp[0, 0]
    back = np.zeros((T, N), dtype=np.int8)                    # 1 = advanced from n-1
    for t in range(1, T):
        adv = np.empty(N)
        adv[0] = NEG
        adv[1:] = Q[:-1]                                      # come from n-1
        take_adv = adv > Q                                    # else stay at n
        Q = np.where(take_adv, adv, Q) + lp[t]
        back[t] = take_adv
        reach = (N - 1 - n_idx) > (T - 1 - t)                 # can't still fit remaining phonemes
        Q[reach | (n_idx > t)] = NEG
    dur = np.zeros(N, dtype=np.int64)
    n = N - 1
    for t in range(T - 1, -1, -1):
        dur[n] += 1
        if back[t, n] == 1:
            n -= 1
    return torch.tensor(dur, device=x.device)


def save_ckpt(path, net: Acoustic, mean, std, vocab=None):
    torch.save({"cfg": asdict(net.cfg), "state": net.state_dict(),
                "mel_mean": np.asarray(mean, np.float32), "mel_std": np.asarray(std, np.float32),
                "vocab": vocab}, path)


def load_ckpt(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    net = Acoustic(ACfg(**ck["cfg"])).to(device).eval()
    net.load_state_dict(ck["state"])
    mean = torch.tensor(ck["mel_mean"], device=device)
    std = torch.tensor(ck["mel_std"], device=device)
    return net, mean, std, ck.get("vocab")
