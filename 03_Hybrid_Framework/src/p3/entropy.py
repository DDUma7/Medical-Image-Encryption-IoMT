"""Lossless entropy coding with finite integer probability tables.

Determinism design (correction to Phase 6 §8, which left CDFs unspecified):
  * Every probability model used for coding is an INTEGER frequency table whose
    entries are >= 1 and sum to exactly 2**PREC (PREC = 16).
  * Tables are built once (float64 logistic CDF), then frozen as int arrays and saved
    with the model artifact; encoder and decoder load the same integers.
  * They are handed to constriction as freq / 2**PREC. Those float64 values are exact
    dyadic rationals, so constriction's internal quantization sees bit-identical input
    on every platform.
  * Symbols outside a table's finite alphabet are impossible by construction: the
    alphabet is the full integer range of the quantity (latent 0..255, residual
    ranges derived from clipped band ranges).

Forward-adaptive residual model: for each residual band of each image the encoder
picks one of S scales of a zero-mean discretized logistic and stores the scale index
(1 byte). Selection uses float costs at the encoder only, so it needs no determinism.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
import constriction

PREC = 16
TOTAL = 1 << PREC


def _logistic_cdf(t):
    return 0.5 * (1.0 + np.tanh(0.5 * t))  # numerically stable sigmoid


def freq_table_from_probs(p: np.ndarray, total: int = TOTAL) -> np.ndarray:
    """Probabilities (n,) -> int64 frequencies, each >= 1, summing exactly to `total`.
    Deterministic largest-remainder allocation."""
    p = np.asarray(p, dtype=np.float64)
    n = p.size
    if n > total:
        raise ValueError("alphabet larger than table precision")
    p = np.maximum(p, 0)
    p = p / p.sum()
    spare = total - n                       # one count reserved per symbol
    raw = p * spare
    base = np.floor(raw).astype(np.int64)
    rem = spare - int(base.sum())
    if rem > 0:
        frac = raw - base
        order = np.lexsort((np.arange(n), -frac))   # largest fraction first, ties by index
        base[order[:rem]] += 1
    f = base + 1
    assert int(f.sum()) == total and f.min() >= 1
    return f


def discretized_logistic_probs(lo: int, hi: int, mu: float, s: float) -> np.ndarray:
    """P(v) for integer v in [lo, hi]; the two end bins absorb the tails."""
    v = np.arange(lo, hi + 1, dtype=np.float64)
    upper = _logistic_cdf((v + 0.5 - mu) / s)
    lower = _logistic_cdf((v - 0.5 - mu) / s)
    upper[-1] = 1.0
    lower[0] = 0.0
    return np.maximum(upper - lower, 0.0)


def logistic_freq_table(lo, hi, mu, s):
    return freq_table_from_probs(discretized_logistic_probs(lo, hi, mu, s))


def default_scale_grid(n: int = 64, smin: float = 0.05, smax: float = 600.0) -> np.ndarray:
    return np.geomspace(smin, smax, n)


class ScaleBank:
    """Zero-mean discretized-logistic tables for one symmetric alphabet [-m, m], one per scale."""

    def __init__(self, m: int, scales: np.ndarray):
        self.m = int(m)
        self.lo, self.hi = -self.m, self.m
        self.scales = np.asarray(scales, dtype=np.float64)
        self.tables = np.stack([logistic_freq_table(self.lo, self.hi, 0.0, s) for s in self.scales])
        self.neglog2 = -np.log2(self.tables / TOTAL)       # cost per symbol, encoder only

    def best_index(self, r: np.ndarray) -> int:
        idx = (np.asarray(r).ravel() - self.lo).astype(np.int64)
        hist = np.bincount(idx, minlength=self.hi - self.lo + 1).astype(np.float64)
        return int(np.argmin(self.neglog2 @ hist))

    def cost_bits(self, r, k):
        idx = (np.asarray(r).ravel() - self.lo).astype(np.int64)
        return float(self.neglog2[k][idx].sum())


def table_digest(*arrays) -> bytes:
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype).encode() + str(a.shape).encode())
        h.update(a.tobytes())
    return h.digest()


# ------------------------------------------------------------------ range coding
class Coder:
    """Thin wrapper: encode a sequence of (symbols, freq_table, offset) chunks into one stream."""

    @staticmethod
    def _model(freq):
        return constriction.stream.model.Categorical(np.asarray(freq, np.float64) / TOTAL, perfect=False)

    @staticmethod
    def encode(chunks) -> bytes:
        enc = constriction.stream.queue.RangeEncoder()
        for sym, freq, offset in chunks:
            s = (np.asarray(sym).ravel().astype(np.int64) - offset)
            if s.size == 0:
                continue
            if s.min() < 0 or s.max() >= len(freq):
                raise ValueError("symbol outside finite alphabet")
            enc.encode(s.astype(np.int32), Coder._model(freq))
        return enc.get_compressed().astype("<u4").tobytes()

    @staticmethod
    def decode(data: bytes, specs):
        """specs: list of (count, freq_table, offset). Returns list of int64 arrays."""
        words = np.frombuffer(data, dtype="<u4").astype(np.uint32)
        dec = constriction.stream.queue.RangeDecoder(words)
        out = []
        for count, freq, offset in specs:
            if count == 0:
                out.append(np.zeros(0, np.int64))
                continue
            out.append(dec.decode(Coder._model(freq), int(count)).astype(np.int64) + offset)
        return out


def ideal_bits(sym, freq, offset) -> float:
    s = np.asarray(sym).ravel().astype(np.int64) - offset
    return float(-np.log2(np.asarray(freq, np.float64)[s] / TOTAL).sum())


# ------------------------------------------------------------------ small helpers
def uvarint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def read_uvarint(buf: bytes, pos: int):
    shift = n = 0
    while True:
        b = buf[pos]
        pos += 1
        n |= (b & 0x7F) << shift
        shift += 7
        if not b & 0x80:
            return n, pos
