"""Band normalization and differentiable rate (bits) estimates for training.

Normalization (Phase 6 §3, verified):  LL: X = 2W/255 - 1 ;  LH, HL: X = W/255 ;  HH: X = W/510.
Spatial-domain control: every channel is a pixel plane, X = 2W/255 - 1.

Training rates use discretized logistics; they are estimates. Reported sizes always come
from the real coder (p3.codec). Latent: per-channel (mu, s) over {0..255}.
Residual: zero-mean, per coefficient-channel scale s, with r = W - W_hat_ste.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

LN2 = math.log(2.0)

# band type per coefficient channel: 0 = LL-type (range [0,255]), 1 = LH/HL ([-255,255]), 2 = HH ([-510,510])
def band_types(C, domain="wavelet", bands=(0, 1, 2, 3)):
    if domain == "spatial":
        return [0] * (len(bands) * C)
    t = {0: 0, 1: 1, 2: 1, 3: 2}
    return [t[b] for _ in range(C) for b in bands]


BAND_LIMITS = {0: (0, 255), 1: (-255, 255), 2: (-510, 510)}
RESIDUAL_M = {0: 255, 1: 510, 2: 1020}         # |W - clip(W_hat)| bound per band type


def normalize(W: torch.Tensor, types) -> torch.Tensor:
    t = torch.tensor(types, device=W.device).view(1, -1, 1, 1)
    W = W.float()
    return torch.where(t == 0, 2 * W / 255 - 1, torch.where(t == 1, W / 255, W / 510))


def unnormalize(X: torch.Tensor, types) -> torch.Tensor:
    t = torch.tensor(types, device=X.device).view(1, -1, 1, 1)
    return torch.where(t == 0, 127.5 * (X + 1), torch.where(t == 1, 255 * X, 510 * X))


def clip_bands(W: torch.Tensor, types) -> torch.Tensor:
    t = torch.tensor(types, device=W.device).view(1, -1, 1, 1)
    lo = torch.where(t == 0, 0, torch.where(t == 1, -255, -510)).to(W.dtype)
    hi = torch.where(t == 0, 255, torch.where(t == 1, 255, 510)).to(W.dtype)
    return torch.maximum(torch.minimum(W, hi), lo)


def _disc_logistic_bits(x, mu, s, lo=None, hi=None):
    """-log2 P(x) for integer-valued x under a discretized logistic (mu, s)."""
    up = torch.sigmoid((x + 0.5 - mu) / s)
    dn = torch.sigmoid((x - 0.5 - mu) / s)
    if hi is not None:
        up = torch.where(x >= hi, torch.ones_like(up), up)
    if lo is not None:
        dn = torch.where(x <= lo, torch.zeros_like(dn), dn)
    return -torch.log(torch.clamp(up - dn, min=1e-9)) / LN2


class LatentPrior(nn.Module):
    """Factorized per-channel discretized logistic over Z in {0..255}."""

    def __init__(self, channels):
        super().__init__()
        self.mu = nn.Parameter(torch.full((channels,), 127.5))
        self.log_s = nn.Parameter(torch.full((channels,), math.log(20.0)))

    def bits(self, z):                         # z: (N, Cz, h, w) values in [0,255] (STE)
        mu = self.mu.view(1, -1, 1, 1)
        s = self.log_s.exp().view(1, -1, 1, 1)
        return _disc_logistic_bits(z, mu, s, 0, 255).sum()

    def freq_tables(self):
        from .entropy import logistic_freq_table
        return np.stack([logistic_freq_table(0, 255, float(m), float(math.exp(ls)))
                         for m, ls in zip(self.mu.detach().cpu(), self.log_s.detach().cpu())])


class ResidualPrior(nn.Module):
    """Zero-mean discretized logistic per coefficient channel (global scale, training only)."""

    def __init__(self, n_coef_channels):
        super().__init__()
        self.log_s = nn.Parameter(torch.full((n_coef_channels,), math.log(4.0)))

    def bits(self, r):
        s = self.log_s.exp().view(1, -1, 1, 1)
        return _disc_logistic_bits(r, 0.0, s).sum()


def residual_ste(W: torch.Tensor, X_hat: torch.Tensor, types) -> torch.Tensor:
    """r = W - clip(round(unnorm(X_hat))) with straight-through rounding (gradient flows to X_hat)."""
    w_c = unnormalize(X_hat, types)
    w_r = w_c + (torch.round(w_c) - w_c).detach()
    return W.float() - clip_bands(w_r, types)
