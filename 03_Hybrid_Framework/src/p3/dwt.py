"""Reversible integer-to-integer Haar DWT (S-transform, lifting form).

Pair step on integers (a, b):   d = b - a ;  s = a + floor(d / 2)
Inverse:                         a = s - floor(d / 2) ;  b = a + d
Exact for any integers: the inverse subtracts the same floor(d/2) that was added.

2-D, one level (band naming follows Paper 1, which Phase 6 inverted):
  horizontal step on column pairs -> L (low), H (high), each H x W/2
  vertical step on row pairs of L -> LL (low), LH (high)
  vertical step on row pairs of H -> HL (low), HH (high)
Band order in every tensor: [LL, LH, HL, HH].
Ranges for 8-bit input: LL [0,255], LH [-255,255], HL [-255,255], HH [-510,510].

Images are (C, H, W) uint8; coefficients are (4C, H/2, W/2) int32 ordered
channel-major: [LL_c0, LH_c0, HL_c0, HH_c0, LL_c1, ...].
"""
from __future__ import annotations

import numpy as np

try:
    import torch
except ImportError:  # numpy-only use
    torch = None

BAND_NAMES = ("LL", "LH", "HL", "HH")
BAND_RANGE = {"LL": (0, 255), "LH": (-255, 255), "HL": (-255, 255), "HH": (-510, 510)}


def _split(x, axis):
    a = np.take(x, np.arange(0, x.shape[axis], 2), axis=axis)
    b = np.take(x, np.arange(1, x.shape[axis], 2), axis=axis)
    d = b - a
    return a + (d >> 1), d          # >> 1 is floor(d/2) for int32, including negatives


def _merge(s, d, axis):
    a = s - (d >> 1)
    b = a + d
    out_shape = list(a.shape)
    out_shape[axis] *= 2
    out = np.empty(out_shape, dtype=a.dtype)
    idx_a = [slice(None)] * a.ndim
    idx_b = [slice(None)] * a.ndim
    idx_a[axis] = slice(0, None, 2)
    idx_b[axis] = slice(1, None, 2)
    out[tuple(idx_a)] = a
    out[tuple(idx_b)] = b
    return out


def haar2d(img: np.ndarray) -> np.ndarray:
    """(C,H,W) or (H,W) integer image -> (4C, H/2, W/2) int32 coefficients."""
    x = np.asarray(img)
    if x.ndim == 2:
        x = x[None]
    if x.shape[-1] % 2 or x.shape[-2] % 2:
        raise ValueError("height and width must be even")
    x = x.astype(np.int32)
    L, H = _split(x, -1)
    LL, LH = _split(L, -2)
    HL, HH = _split(H, -2)
    return np.stack([LL, LH, HL, HH], axis=1).reshape(-1, LL.shape[-2], LL.shape[-1])


def ihaar2d(coef: np.ndarray, channels: int | None = None) -> np.ndarray:
    """Inverse of haar2d. Returns (C, H, W) int32."""
    w = np.asarray(coef, dtype=np.int32)
    C = w.shape[0] // 4 if channels is None else channels
    w = w.reshape(C, 4, w.shape[-2], w.shape[-1])
    L = _merge(w[:, 0], w[:, 1], -2)
    H = _merge(w[:, 2], w[:, 3], -2)
    return _merge(L, H, -1)


def haar2d_levels(img: np.ndarray, levels: int):
    """Multi-level pyramid: returns (coarsest LL (C,h,w), [details per level, finest first])."""
    x = np.asarray(img).astype(np.int32)
    if x.ndim == 2:
        x = x[None]
    C = x.shape[0]
    details = []
    for _ in range(levels):
        w = haar2d(x).reshape(C, 4, x.shape[-2] // 2, x.shape[-1] // 2)
        details.append(w[:, 1:].copy())
        x = w[:, 0]
    return x, details


def ihaar2d_levels(ll: np.ndarray, details) -> np.ndarray:
    x = np.asarray(ll, dtype=np.int32)
    C = x.shape[0]
    for det in reversed(details):
        w = np.concatenate([x[:, None], det], axis=1).reshape(4 * C, x.shape[-2], x.shape[-1])
        x = ihaar2d(w, C)
    return x


def band_ranges(channels: int) -> np.ndarray:
    """(4C, 2) array of [min, max] per coefficient channel."""
    r = [BAND_RANGE[b] for b in BAND_NAMES] * channels
    return np.array(r, dtype=np.int32)


# ---------------------------------------------------------------- torch version (training)
def haar2d_torch(x):
    """Batched exact integer Haar in torch. x: (N,C,H,W) integer tensor -> (N,4C,H/2,W/2) int32."""
    x = x.to(torch.int32)
    a, b = x[..., 0::2], x[..., 1::2]
    d = b - a
    L, H = a + torch.div(d, 2, rounding_mode="floor"), d

    def vsplit(t):
        a, b = t[..., 0::2, :], t[..., 1::2, :]
        d = b - a
        return a + torch.div(d, 2, rounding_mode="floor"), d

    LL, LH = vsplit(L)
    HL, HH = vsplit(H)
    N, C = x.shape[:2]
    return torch.stack([LL, LH, HL, HH], dim=2).reshape(N, 4 * C, LL.shape[-2], LL.shape[-1])


def spatial_polyphase(img: np.ndarray) -> np.ndarray:
    """Spatial-domain control for ablation A7 (Paper 1's polyphase layout).
    (C,H,W) -> (4C, H/2, W/2): the four pixels of each 2x2 block as channels."""
    x = np.asarray(img).astype(np.int32)
    if x.ndim == 2:
        x = x[None]
    C, H, W = x.shape
    return x.reshape(C, H // 2, 2, W // 2, 2).transpose(0, 2, 4, 1, 3).reshape(4 * C, H // 2, W // 2)


def ispatial_polyphase(w: np.ndarray, channels: int) -> np.ndarray:
    C = channels
    h, wd = w.shape[-2:]
    return np.asarray(w).reshape(C, 2, 2, h, wd).transpose(0, 3, 1, 4, 2).reshape(C, 2 * h, 2 * wd)


def spatial_ranges(channels: int) -> np.ndarray:
    return np.array([(0, 255)] * (4 * channels), dtype=np.int32)
