"""
Train the anahad acoustic model: phonemes -> Vocos log-mel, distilled from the Kokoro corpus.

    PYTHONPATH=src python tools/train_acoustic.py --epochs 60 --out voices/anahad_v0.pt
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from anahad.tts import acoustic as A  # noqa: E402
from anahad.tts import ipa  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


def load_corpus(path):
    stats = np.load(os.path.join(path, "_stats.npz"))
    mean = torch.tensor(stats["mel_mean"])
    std = torch.tensor(stats["mel_std"])
    vocab = ipa.load_vocab(os.path.join(path, "_vocab.json"))
    data = []
    for f in sorted(glob.glob(os.path.join(path, "*.npz"))):
        if os.path.basename(f).startswith("_"):
            continue
        z = np.load(f, allow_pickle=True)
        mel = (torch.tensor(z["mel"], dtype=torch.float32) - mean) / std      # normalised
        data.append((torch.tensor(z["ids"], dtype=torch.long), mel))
    return data, mean, std, vocab


def train(args):
    data, mean, std, vocab = load_corpus(os.path.join(ROOT, "data", "corpus_v3"))
    print(f"device={DEV}  utterances={len(data)}  n_mels={A.N_MELS}  vocab={len(vocab)} IPA symbols")
    cfg = A.ACfg(vocab=len(vocab), e=args.e, d=args.d, kern=args.kern, mult=args.mult,
                 n_enc=args.n_enc, n_dec=args.n_dec)
    net = A.Acoustic(cfg).to(DEV)
    print(f"acoustic params: {sum(p.numel() for p in net.parameters()):,}")
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)

    for ep in range(1, args.epochs + 1):
        order = np.random.permutation(len(data))
        tc = td = tm = 0.0
        for i in order:
            ids, mel = data[i]
            ids, mel = ids.to(DEV), mel.to(DEV)
            h = net.encode(ids)
            mu = net.mu(h)
            dur = A.mas(mel, mu)
            yhat = net.decode(h, dur)
            c = F.l1_loss(yhat, mel)
            m = F.mse_loss(torch.repeat_interleave(mu, dur, dim=0), mel)
            logd = net.dur(h).squeeze(-1)
            d = F.mse_loss(logd, torch.log1p(dur.float()))
            loss = c + 0.5 * m + 0.1 * d
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            tc += c.item(); td += d.item(); tm += m.item()
        sched.step()
        if ep % args.log_every == 0 or ep == 1:
            n = len(data)
            print(f"ep {ep:4d}  mel_L1 {tc/n:.3f}  mu_MSE {tm/n:.3f}  dur_MSE {td/n:.3f}  lr {sched.get_last_lr()[0]:.1e}",
                  flush=True)
        if args.save_every and ep % args.save_every == 0 and ep < args.epochs:
            out = os.path.join(ROOT, args.out)
            os.makedirs(os.path.dirname(out), exist_ok=True)
            A.save_ckpt(out, net.eval(), mean.numpy(), std.numpy(), vocab=vocab)
            net.to(DEV).train()
            print(f"  [checkpoint @ ep {ep} -> {os.path.relpath(out, ROOT)}]", flush=True)

    out = os.path.join(ROOT, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    A.save_ckpt(out, net.cpu().eval(), mean.numpy(), std.numpy(), vocab=vocab)
    print(f"saved acoustic checkpoint -> {os.path.relpath(out, ROOT)}  "
          f"({sum(p.numel() for p in net.parameters()):,} params)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--e", type=int, default=64)
    p.add_argument("--d", type=int, default=192)
    p.add_argument("--kern", type=int, default=7)
    p.add_argument("--mult", type=int, default=3)
    p.add_argument("--n-enc", type=int, default=4)
    p.add_argument("--n-dec", type=int, default=6)
    p.add_argument("--save-every", type=int, default=0)
    p.add_argument("--out", default="voices/anahad_v0.pt")
    train(p.parse_args())
