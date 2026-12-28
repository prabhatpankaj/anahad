"""
Train a anahad voice (Phase 4b).

A PyTorch model that mirrors the numpy inference model (ConvNeXt-1D encoder -> duration + decoder ->
66/122 synth controls). Alignment (phoneme -> frames) is learned with Monotonic Alignment Search (MAS),
so no external forced-alignment labels are needed. After training, weights are exported to a numpy
voicepack (.npz) that anahad.tts.model.Model.load_npz reads for pure-numpy inference.

    python tools/train.py --epochs 400 --out voices/_archive/dsp_anahad.npz

    NOTE: legacy DSP track (robotic), superseded by the neural model in train_acoustic.py.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from anahad.tts import model as npmodel
from anahad.tts import phonemes as ph  # noqa: E402
from anahad.tts import synth  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
N_CTRL = synth.N_CTRL
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


# ---------------- data ----------------
def load_corpus(path):
    data = []
    for f in sorted(glob.glob(os.path.join(path, "*.npz"))):
        z = np.load(f, allow_pickle=True)
        data.append((torch.tensor(z["ids"], dtype=torch.long),
                     torch.tensor(z["ctrl"], dtype=torch.float32)))
    return data


# ---------------- model ----------------
class Block(nn.Module):
    """ConvNeXt-1D: depthwise conv -> LayerNorm -> MLP(GELU) -> gated residual. Matches npmodel._block."""
    def __init__(self, d, kern, mult):
        super().__init__()
        self.dw = nn.Conv1d(d, d, kern, padding=kern // 2, groups=d)
        self.norm = nn.LayerNorm(d)
        self.p1 = nn.Linear(d, d * mult)
        self.p2 = nn.Linear(d * mult, d)
        self.gamma = nn.Parameter(torch.full((d,), 1e-3))

    def forward(self, x):                    # x [T, d]
        y = self.dw(x.T.unsqueeze(0)).squeeze(0).T    # depthwise conv over time
        y = self.norm(y)
        y = self.p2(F.gelu(self.p1(y)))
        return x + self.gamma * y


class Net(nn.Module):
    def __init__(self, cfg: npmodel.Config):
        super().__init__()
        self.cfg = cfg
        d = cfg.d
        self.emb = nn.Embedding(cfg.vocab, cfg.e)
        self.proj = nn.Linear(cfg.e, d)
        self.tok = nn.ModuleList([Block(d, cfg.kern, cfg.mult) for _ in range(cfg.n_tok)])
        self.dur = nn.Linear(d, 1)
        self.mu = nn.Linear(d, N_CTRL)       # per-phoneme control prior (for MAS only)
        self.pos = nn.Linear(3, d)           # positional features inside a phoneme
        self.frm = nn.ModuleList([Block(d, cfg.kern, cfg.mult) for _ in range(cfg.n_frm)])
        self.head = nn.Linear(d, N_CTRL)

    def encode(self, ids):                   # ids [N] -> h [N, d]
        x = self.proj(self.emb(ids))
        for b in self.tok:
            x = b(x)
        return x

    def decode(self, h, dur):                # h [N,d], dur [N] -> controls [T, N_CTRL]
        idx = torch.repeat_interleave(torch.arange(dur.size(0), device=h.device), dur)
        start = torch.cumsum(dur, 0) - dur
        pos = torch.arange(idx.size(0), device=h.device) - start[idx]
        dd = dur[idx].float()
        a = (pos + 0.5) / dd
        pf = torch.stack([a, 1.0 - a, torch.log(dd) / 3.0], 1)
        hf = h[idx] + self.pos(pf)
        for b in self.frm:
            hf = b(hf)
        return self.head(hf)


@torch.no_grad()
def mas(x, mu):
    """Monotonic Alignment Search. x [T, C] targets, mu [N, C] per-phoneme means -> durations [N] (int)."""
    T, N = x.shape[0], mu.shape[0]
    # log-prob of frame t under phoneme n = -0.5 * ||x_t - mu_n||^2  (unit-variance Gaussian)
    lp = (-0.5 * ((x[:, None, :] - mu[None, :, :]) ** 2).sum(-1)).cpu().numpy()  # [T, N]
    NEG = -1e18
    Q = np.full((T, N), NEG)
    back = np.zeros((T, N), dtype=np.int8)
    Q[0, 0] = lp[0, 0]
    for t in range(1, T):
        n_hi = min(t, N - 1)
        for n in range(0, n_hi + 1):
            if (N - 1 - n) > (T - 1 - t):            # reachability: must still fit remaining phonemes
                continue
            stay = Q[t - 1, n]
            adv = Q[t - 1, n - 1] if n > 0 else NEG
            if stay >= adv:
                Q[t, n] = stay + lp[t, n]; back[t, n] = 0
            else:
                Q[t, n] = adv + lp[t, n]; back[t, n] = 1
    dur = np.zeros(N, dtype=np.int64)
    n = N - 1
    for t in range(T - 1, -1, -1):
        dur[n] += 1
        if back[t, n] == 1:
            n -= 1
    return torch.tensor(dur, device=x.device)


def train(args):
    data = load_corpus(os.path.join(ROOT, "data", "corpus"))
    print(f"device={DEV}  utterances={len(data)}  N_CTRL={N_CTRL}  vocab={ph.VOCAB}")
    cfg = npmodel.Config(e=args.e, d=args.d, kern=args.kern, mult=args.mult,
                         n_tok=args.n_tok, n_frm=args.n_frm)
    net = Net(cfg).to(DEV)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"trainable params (incl. training-only mu head): {n_params:,}")
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)

    for ep in range(1, args.epochs + 1):
        order = np.random.permutation(len(data))
        tot_c = tot_d = tot_m = 0.0
        for i in order:
            ids, x = data[i]
            ids, x = ids.to(DEV), x.to(DEV)
            h = net.encode(ids)
            mu = net.mu(h)
            dur_tgt = mas(x, mu)                           # [N]
            # control loss under teacher-forced (MAS) durations
            yhat = net.decode(h, dur_tgt)
            c_loss = F.l1_loss(yhat, x)
            # prior/alignment loss: pull mu toward aligned frames
            mu_frames = torch.repeat_interleave(mu, dur_tgt, dim=0)
            m_loss = F.mse_loss(mu_frames, x)
            # duration loss (log domain, matching npmodel: dur = round(expm1(logd)))
            logd = net.dur(h).squeeze(-1)
            d_loss = F.mse_loss(logd, torch.log1p(dur_tgt.float()))
            loss = c_loss + 0.5 * m_loss + 0.1 * d_loss
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            tot_c += c_loss.item(); tot_d += d_loss.item(); tot_m += m_loss.item()
        if ep % args.log_every == 0 or ep == 1:
            n = len(data)
            print(f"ep {ep:4d}  ctrl_L1 {tot_c/n:.3f}  mu_MSE {tot_m/n:.3f}  dur_MSE {tot_d/n:.3f}")

    export(net, cfg, os.path.join(ROOT, args.out))


def export(net: Net, cfg: npmodel.Config, out: str):
    """Copy torch weights into a numpy Model and save a voicepack."""
    net = net.cpu().eval()
    g = lambda t: t.detach().numpy().astype(np.float64)

    def blocks(mlist):
        out_b = []
        for b in mlist:
            out_b.append(npmodel.Block(
                dw_w=g(b.dw.weight)[:, 0, :], dw_b=g(b.dw.bias),
                n_w=g(b.norm.weight), n_b=g(b.norm.bias),
                p1_w=g(b.p1.weight), p1_b=g(b.p1.bias),
                p2_w=g(b.p2.weight), p2_b=g(b.p2.bias),
                gamma=g(b.gamma)))
        return out_b

    m = npmodel.Model(
        cfg=cfg,
        emb=g(net.emb.weight), proj_w=g(net.proj.weight), proj_b=g(net.proj.bias),
        tok=blocks(net.tok),
        dur_w=g(net.dur.weight)[0], dur_b=float(g(net.dur.bias)[0]),
        pos_w=g(net.pos.weight), pos_b=g(net.pos.bias),
        frm=blocks(net.frm),
        head_w=g(net.head.weight), head_b=g(net.head.bias),
        theta=synth.THETA.copy(),
    )
    os.makedirs(os.path.dirname(out), exist_ok=True)
    m.save_npz(out)
    print(f"exported voicepack -> {os.path.relpath(out, ROOT)}  ({m.n_weights:,} inference params)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--e", type=int, default=48)
    p.add_argument("--d", type=int, default=96)
    p.add_argument("--kern", type=int, default=5)
    p.add_argument("--mult", type=int, default=2)
    p.add_argument("--n-tok", type=int, default=3)
    p.add_argument("--n-frm", type=int, default=4)
    p.add_argument("--out", default="voices/_archive/dsp_anahad.npz")
    train(p.parse_args())
