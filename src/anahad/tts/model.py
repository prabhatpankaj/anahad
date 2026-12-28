"""
The tiny acoustic+duration model for anahad-tts (Phase 1).

Pure-NumPy forward pass, written from scratch (standard ConvNeXt-1D + log-duration + upsampling).
Maps phoneme IDs -> per-frame synth controls, which synth.py turns into audio.

    ids [N]
      -> embed + project                     [N, d]
      -> n_tok ConvNeXt-1D blocks            [N, d]   (phoneme-level context)
      -> duration head  dur = round(expm1(x·w)·scale)
      -> upsample by duration + 3 positional features
      -> n_frm ConvNeXt-1D blocks            [T, d]   (frame-level context)
      -> head                                [T, 66]  (synth controls)

A ConvNeXt-1D block: depthwise conv (k) -> LayerNorm -> pointwise MLP (d -> d*mult -> d, GELU)
-> gated residual (x + gamma * y).

Weights live in a Model dataclass; `Model.random(cfg)` makes a runnable (not-yet-trained) model so the
whole phonemes->audio path can be exercised before any training exists.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from . import synth
from . import phonemes as ph

N_CTRL = synth.N_CTRL  # 66


# ---- math ops ----------------------------------------------------------------
def _gelu(x: np.ndarray) -> np.ndarray:
    # exact-erf GELU (torch default)
    return 0.5 * x * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def _layernorm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


@dataclass
class Config:
    vocab: int = ph.VOCAB  # phoneme vocabulary size (matches the anahad inventory)
    e: int = 24           # embedding dim
    d: int = 48           # channel dim
    kern: int = 5         # depthwise conv kernel (odd)
    mult: int = 2         # MLP expansion
    n_tok: int = 2        # phoneme-level blocks
    n_frm: int = 3        # frame-level blocks

    def __post_init__(self):
        if self.kern % 2 == 0:
            raise ValueError("kern must be odd")


@dataclass
class Block:
    dw_w: np.ndarray   # [d, kern]
    dw_b: np.ndarray   # [d]
    n_w: np.ndarray    # [d]
    n_b: np.ndarray    # [d]
    p1_w: np.ndarray   # [d*mult, d]
    p1_b: np.ndarray   # [d*mult]
    p2_w: np.ndarray   # [d, d*mult]
    p2_b: np.ndarray   # [d]
    gamma: np.ndarray  # [d]

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """x [T, d] -> [T, d]."""
        k = self.dw_w.shape[1]
        t, d = x.shape
        xp = np.concatenate([np.zeros((k // 2, d)), x, np.zeros((k // 2, d))], 0)
        y = np.zeros_like(x)
        for j in range(k):
            y += xp[j:j + t] * self.dw_w[:, j]      # depthwise conv
        y += self.dw_b
        y = _layernorm(y, self.n_w, self.n_b)
        y = _gelu(y @ self.p1_w.T + self.p1_b) @ self.p2_w.T + self.p2_b
        return x + self.gamma * y                   # gated residual


@dataclass
class Model:
    cfg: Config
    emb: np.ndarray       # [vocab, e]
    proj_w: np.ndarray    # [d, e]
    proj_b: np.ndarray    # [d]
    tok: list             # [Block] * n_tok
    dur_w: np.ndarray     # [d]
    dur_b: float
    pos_w: np.ndarray     # [d, 3]
    pos_b: np.ndarray     # [d]
    frm: list             # [Block] * n_frm
    head_w: np.ndarray    # [66, d]
    head_b: np.ndarray    # [66]
    theta: np.ndarray     # [80] synth phase constants

    # ---- forward pieces ----
    def durations(self, ids, length_scale: float = 1.0):
        ids = np.asarray(ids, dtype=np.int64)
        if ids.ndim != 1 or ids.size == 0:
            raise ValueError("need a non-empty 1-D phoneme id sequence")
        if ids.min() < 0 or ids.max() >= self.cfg.vocab:
            raise ValueError(f"phoneme id out of range [0, {self.cfg.vocab})")
        x = self.emb[ids] @ self.proj_w.T + self.proj_b
        for b in self.tok:
            x = b(x)
        logd = x @ self.dur_w + self.dur_b
        dur = np.maximum(np.round(np.expm1(logd) * length_scale), 1.0).astype(np.int64)
        return x, dur

    def controls(self, x: np.ndarray, dur: np.ndarray) -> np.ndarray:
        idx = np.repeat(np.arange(dur.size), dur)
        start = np.cumsum(dur) - dur
        pos = np.arange(idx.size) - start[idx]
        dd = dur[idx].astype(np.float64)
        a = (pos + 0.5) / dd
        pf = np.stack([a, 1.0 - a, np.log(dd) / 3.0], 1)         # 3 positional features
        h = x[idx] + pf @ self.pos_w.T + self.pos_b
        for b in self.frm:
            h = b(h)
        return h @ self.head_w.T + self.head_b                   # [T, 66]

    def synthesize_ids(self, ids, *, length_scale: float = 1.0, seed: int = 7) -> np.ndarray:
        x, dur = self.durations(ids, length_scale)
        if int(dur.sum()) < 2:
            raise ValueError("need at least 2 total frames")
        h = self.controls(x, dur)
        return synth.render(_as_synth_controls(h, self.theta), seed=seed)

    @property
    def n_weights(self) -> int:
        n = self.emb.size + self.proj_w.size + self.proj_b.size + self.dur_w.size + 1
        n += self.pos_w.size + self.pos_b.size + self.head_w.size + self.head_b.size
        for b in self.tok + self.frm:
            for f in ("dw_w", "dw_b", "n_w", "n_b", "p1_w", "p1_b", "p2_w", "p2_b", "gamma"):
                n += getattr(b, f).size
        return n

    # ---- persistence (voicepack) ----
    def save_npz(self, path: str) -> None:
        a = {
            "cfg": np.array([self.cfg.vocab, self.cfg.e, self.cfg.d, self.cfg.kern,
                             self.cfg.mult, self.cfg.n_tok, self.cfg.n_frm], dtype=np.int64),
            "emb": self.emb, "proj_w": self.proj_w, "proj_b": self.proj_b,
            "dur_w": self.dur_w, "dur_b": np.array([self.dur_b]),
            "pos_w": self.pos_w, "pos_b": self.pos_b,
            "head_w": self.head_w, "head_b": self.head_b, "theta": self.theta,
        }
        for stack, blocks in (("tok", self.tok), ("frm", self.frm)):
            for i, b in enumerate(blocks):
                for f in ("dw_w", "dw_b", "n_w", "n_b", "p1_w", "p1_b", "p2_w", "p2_b", "gamma"):
                    a[f"{stack}{i}_{f}"] = getattr(b, f)
        np.savez(path, **{k: (v.astype(np.float32) if hasattr(v, "dtype") and v.dtype.kind == "f" else v)
                          for k, v in a.items()})

    @classmethod
    def load_npz(cls, path: str) -> "Model":
        z = np.load(path, allow_pickle=False)
        vocab, e, d, kern, mult, n_tok, n_frm = (int(x) for x in z["cfg"])
        cfg = Config(vocab=vocab, e=e, d=d, kern=kern, mult=mult, n_tok=n_tok, n_frm=n_frm)

        def load_blocks(stack, n):
            out = []
            for i in range(n):
                out.append(Block(**{f: z[f"{stack}{i}_{f}"].astype(np.float64)
                                    for f in ("dw_w", "dw_b", "n_w", "n_b", "p1_w",
                                              "p1_b", "p2_w", "p2_b", "gamma")}))
            return out

        g = lambda k: z[k].astype(np.float64)
        return cls(cfg=cfg, emb=g("emb"), proj_w=g("proj_w"), proj_b=g("proj_b"),
                   tok=load_blocks("tok", n_tok), dur_w=g("dur_w"), dur_b=float(z["dur_b"][0]),
                   pos_w=g("pos_w"), pos_b=g("pos_b"), frm=load_blocks("frm", n_frm),
                   head_w=g("head_w"), head_b=g("head_b"), theta=g("theta"))

    # ---- construction ----
    @classmethod
    def random(cls, cfg: Config, seed: int = 0) -> "Model":
        rng = np.random.default_rng(seed)
        d, e, mult, k = cfg.d, cfg.e, cfg.mult, cfg.kern

        def blocks(n):
            out = []
            for _ in range(n):
                out.append(Block(
                    dw_w=rng.standard_normal((d, k)) * (0.5 / math.sqrt(k)),
                    dw_b=np.zeros(d),
                    n_w=np.ones(d), n_b=np.zeros(d),
                    p1_w=rng.standard_normal((d * mult, d)) * (1.0 / math.sqrt(d)),
                    p1_b=np.zeros(d * mult),
                    p2_w=rng.standard_normal((d, d * mult)) * (1.0 / math.sqrt(d * mult)),
                    p2_b=np.zeros(d),
                    gamma=np.full(d, 1e-3),          # small -> near-identity at init (stable)
                ))
            return out

        return cls(
            cfg=cfg,
            emb=rng.standard_normal((cfg.vocab, e)) * 0.1,
            proj_w=rng.standard_normal((d, e)) * (1.0 / math.sqrt(e)),
            proj_b=np.zeros(d),
            tok=blocks(cfg.n_tok),
            dur_w=rng.standard_normal(d) * (1.0 / math.sqrt(d)),
            dur_b=math.log1p(6.0),                  # ~7 frames/phoneme at init (expm1 inverse)
            pos_w=rng.standard_normal((d, 3)) * 0.1,
            pos_b=np.zeros(d),
            frm=blocks(cfg.n_frm),
            head_w=rng.standard_normal((N_CTRL, d)) * (1.0 / math.sqrt(d)),
            head_b=_default_control_bias(),
            theta=np.zeros(synth.N_HARM),
        )


def _default_control_bias() -> np.ndarray:
    """Head bias that makes an untrained model emit plausible (audible) controls rather than silence."""
    b = np.zeros(N_CTRL)
    b[0] = math.log(130.0)        # ~130 Hz pitch
    b[1] = 2.0                    # mostly voiced
    b[2:2 + synth.HARM_BANDS] = -4.0
    b[2 + synth.HARM_BANDS:] = -9.0
    return b


def _as_synth_controls(h: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """The model's 66-wide head output is already in synth's control layout; theta rides in the synth itself
    later. For now theta is unused by synth.render (kept for format parity)."""
    return h


if __name__ == "__main__":
    cfg = Config()
    m = Model.random(cfg)
    ids = [1, 5, 9, 12, 3, 7, 2]                 # dummy phoneme ids
    x, dur = m.durations(ids)
    audio = m.synthesize_ids(ids)
    print(f"config: vocab={cfg.vocab} d={cfg.d} e={cfg.e} kern={cfg.kern} mult={cfg.mult} "
          f"n_tok={cfg.n_tok} n_frm={cfg.n_frm}")
    print(f"parameters: {m.n_weights:,}")
    print(f"ids={list(ids)}  durations={dur.tolist()}  total frames={int(dur.sum())}")
    print(f"audio: {audio.shape[0]} samples = {audio.shape[0]/synth.SR:.2f}s @ {synth.SR} Hz, "
          f"peak={np.abs(audio).max():.3f}")
