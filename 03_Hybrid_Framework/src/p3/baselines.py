"""Conventional lossless codecs used as baselines (each followed by AES-256-GCM).

All functions map a (C,H,W) uint8 image to bytes and back, and every one is checked
for exact reconstruction by the test suite. Library codecs come from imagecodecs.

BL07 dwt_ec : integer Haar (1 level); LL coded with MED + forward-adaptive logistic;
              each detail band coded with its own forward-adaptive zero-mean logistic.
BL08 med    : LOCO-I median edge detector (MED) prediction; residuals mod-256 folded
              to [-128,127]; coded with 8 activity contexts, each with its own scale index.
"""
from __future__ import annotations

import zlib

import numpy as np
import imagecodecs as ic

from . import dwt, entropy

# ------------------------------------------------------------------ helpers
def _hwc(img):
    return img[0] if img.shape[0] == 1 else np.ascontiguousarray(img.transpose(1, 2, 0))


def _chw(a, C):
    a = np.asarray(a)
    return a[None] if C == 1 else np.ascontiguousarray(a.transpose(2, 0, 1))


# ------------------------------------------------------------------ library codecs
def raw_enc(img): return img.tobytes()
def raw_dec(b, C, H, W): return np.frombuffer(b, np.uint8).reshape(C, H, W)

def zlib_enc(img): return zlib.compress(img.tobytes(), 9)
def zlib_dec(b, C, H, W): return np.frombuffer(zlib.decompress(b), np.uint8).reshape(C, H, W)

def png_enc(img): return ic.png_encode(_hwc(img), level=9)
def png_dec(b, C, H, W): return _chw(ic.png_decode(b), C)

def webp_enc(img):
    x = _hwc(img)
    if x.ndim == 2:                       # WebP has no grey mode: replicate to RGB
        x = np.repeat(x[..., None], 3, -1)
    return ic.webp_encode(x, lossless=True, level=100, method=6)

def webp_dec(b, C, H, W):
    x = ic.webp_decode(b)
    return x[..., 0][None] if C == 1 else _chw(x[..., :3], C)

def j2k_enc(img): return ic.jpeg2k_encode(_hwc(img), level=0, reversible=True, codecformat="j2k")
def j2k_dec(b, C, H, W): return _chw(ic.jpeg2k_decode(b), C)

def jpegls_enc(img): return ic.jpegls_encode(_hwc(img), level=0)
def jpegls_dec(b, C, H, W): return _chw(ic.jpegls_decode(b), C)

def jpegxl_enc(img): return ic.jpegxl_encode(_hwc(img), lossless=True, effort=9)
def jpegxl_dec(b, C, H, W): return _chw(ic.jpegxl_decode(b), C)


# ------------------------------------------------------------------ MED predictor codec
_MED_BANK = None
_SCALES = entropy.default_scale_grid()


def _med_bank():
    global _MED_BANK
    if _MED_BANK is None:
        _MED_BANK = entropy.ScaleBank(128, _SCALES)   # alphabet [-128,128] covers folded residuals
    return _MED_BANK


def med_predict(x: np.ndarray) -> np.ndarray:
    """LOCO-I MED predictor on one plane; causal neighbours a=W, b=N, c=NW (0 outside)."""
    x = x.astype(np.int32)
    p = np.zeros_like(x)
    pad = np.zeros((x.shape[0] + 1, x.shape[1] + 1), np.int32)
    pad[1:, 1:] = x
    a, b, c = pad[1:, :-1], pad[:-1, 1:], pad[:-1, :-1]
    mx, mn = np.maximum(a, b), np.minimum(a, b)
    p = np.where(c >= mx, mn, np.where(c <= mn, mx, a + b - c))
    return p


def med_context(x: np.ndarray, n_ctx: int = 8) -> np.ndarray:
    """Activity context from causal gradients |a-c| + |b-c| + |c-d| (quantized)."""
    x = x.astype(np.int32)
    pad = np.zeros((x.shape[0] + 1, x.shape[1] + 2), np.int32)
    pad[1:, 1:-1] = x
    a, b, c, d = pad[1:, :-2], pad[:-1, 1:-1], pad[:-1, :-2], pad[:-1, 2:]
    g = np.abs(a - c) + np.abs(b - c) + np.abs(c - d)
    edges = np.array([1, 3, 7, 15, 31, 63, 127])[: n_ctx - 1]
    return np.searchsorted(edges, g, side="right")


def _fold(r):            # mod-256 residual to [-128, 127]
    return ((r + 128) % 256) - 128


def med_plane_encode(x, n_ctx=8):
    bank = _med_bank()
    r = _fold(x.astype(np.int32) - med_predict(x))
    ctx = med_context(x, n_ctx)
    ks, chunks = [], []
    for k in range(n_ctx):
        rk = r[ctx == k]
        idx = bank.best_index(rk) if rk.size else 0
        ks.append(idx)
    return bytes(ks), r, ctx


def med_enc(img, n_ctx=8):
    """Sequential raster coding requires causal decoding; context and prediction depend only
    on already-decoded pixels, so we code pixel-by-pixel per context group in raster order."""
    bank = _med_bank()
    side = bytearray()
    symbols, tables = [], []
    for c in range(img.shape[0]):
        ks, r, ctx = med_plane_encode(img[c], n_ctx)
        side += ks
        tab = np.stack([bank.tables[k] for k in ks])
        symbols.append(r.ravel())
        tables.append(tab[ctx.ravel()])
    sym = np.concatenate(symbols)
    tabs = np.concatenate(tables)
    return bytes(side) + _encode_per_symbol(sym, tabs, -128)


def _encode_per_symbol(sym, tabs, offset):
    import constriction
    enc = constriction.stream.queue.RangeEncoder()
    model = constriction.stream.model.Categorical(perfect=False)
    enc.encode((sym - offset).astype(np.int32), model, tabs.astype(np.float64) / entropy.TOTAL)
    return enc.get_compressed().astype("<u4").tobytes()


def med_dec(b, C, H, W, n_ctx=8):
    """Causal decoder: pixels are decoded in raster order; each needs its context (from decoded
    neighbours) before its symbol can be decoded."""
    import constriction
    bank = _med_bank()
    side, data = b[: C * n_ctx], b[C * n_ctx:]
    dec = constriction.stream.queue.RangeDecoder(np.frombuffer(data, "<u4").astype(np.uint32))
    model_cache = {}
    out = np.zeros((C, H, W), np.int32)
    edges = np.array([1, 3, 7, 15, 31, 63, 127])[: n_ctx - 1]
    for c in range(C):
        ks = side[c * n_ctx:(c + 1) * n_ctx]
        pad = np.zeros((H + 1, W + 2), np.int32)
        for i in range(H):
            for j in range(W):
                a, bb, cc, d = pad[i + 1, j], pad[i, j + 1], pad[i, j], pad[i, j + 2]
                g = abs(a - cc) + abs(bb - cc) + abs(cc - d)
                k = ks[int(np.searchsorted(edges, g, side="right"))]
                if k not in model_cache:
                    model_cache[k] = constriction.stream.model.Categorical(
                        bank.tables[k].astype(np.float64) / entropy.TOTAL, perfect=False)
                r = int(dec.decode(model_cache[k], 1)[0]) - 128
                mx, mn = max(a, bb), min(a, bb)
                p = mn if cc >= mx else (mx if cc <= mn else a + bb - cc)
                v = (p + r) % 256
                pad[i + 1, j + 1] = v
        out[c] = pad[1:, 1:-1]
    return out.astype(np.uint8)


# ------------------------------------------------------------------ DWT + entropy coding (BL07)
_DET_BANKS = None


def _det_banks():
    global _DET_BANKS
    if _DET_BANKS is None:
        _DET_BANKS = {255: entropy.ScaleBank(255, _SCALES), 510: entropy.ScaleBank(510, _SCALES)}
    return _DET_BANKS


def dwt_ec_enc(img):
    C = img.shape[0]
    w = dwt.haar2d(img).reshape(C, 4, img.shape[1] // 2, img.shape[2] // 2)
    banks = _det_banks()
    ll = w[:, 0].astype(np.uint8)                         # LL in [0,255]
    ll_bytes = med_enc(ll)
    side, chunks = bytearray(), []
    for c in range(C):
        for b, m in ((1, 255), (2, 255), (3, 510)):
            k = banks[m].best_index(w[c, b])
            side.append(k)
            chunks.append((w[c, b], banks[m].tables[k], -m))
    det = entropy.Coder.encode(chunks)
    return entropy.uvarint(len(ll_bytes)) + ll_bytes + bytes(side) + det


def dwt_ec_dec(b, C, H, W):
    n, pos = entropy.read_uvarint(b, 0)
    ll = med_dec(b[pos:pos + n], C, H // 2, W // 2).astype(np.int32)
    pos += n
    side = b[pos:pos + 3 * C]
    pos += 3 * C
    banks = _det_banks()
    specs, i = [], 0
    for c in range(C):
        for m in (255, 255, 510):
            specs.append(((H // 2) * (W // 2), banks[m].tables[side[i]], -m))
            i += 1
    dets = entropy.Coder.decode(b[pos:], specs)
    w = np.zeros((C, 4, H // 2, W // 2), np.int32)
    w[:, 0] = ll
    i = 0
    for c in range(C):
        for bnd in (1, 2, 3):
            w[c, bnd] = dets[i].reshape(H // 2, W // 2)
            i += 1
    return dwt.ihaar2d(w.reshape(4 * C, H // 2, W // 2), C).astype(np.uint8)


CODECS = {
    "raw": (raw_enc, raw_dec), "zlib": (zlib_enc, zlib_dec), "png": (png_enc, png_dec),
    "webp": (webp_enc, webp_dec), "j2k": (j2k_enc, j2k_dec), "jpegls": (jpegls_enc, jpegls_dec),
    "jpegxl": (jpegxl_enc, jpegxl_dec), "dwt_ec": (dwt_ec_enc, dwt_ec_dec), "med": (med_enc, med_dec),
}


def available_codecs():
    out = {}
    probe = (np.arange(64 * 64 * 3) % 251).astype(np.uint8).reshape(3, 64, 64)
    for name, (e, d) in CODECS.items():
        try:
            for C in (1, 3):
                x = probe[:C]
                ok = np.array_equal(d(e(x), C, 64, 64), x)
            out[name] = bool(ok)
        except Exception as ex:   # library missing or codec unsupported
            out[name] = f"unavailable: {type(ex).__name__}: {ex}"
    return out
