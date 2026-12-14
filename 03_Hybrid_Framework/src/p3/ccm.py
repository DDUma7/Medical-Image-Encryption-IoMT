"""Chaotic Cat Map (CCM) and Logistic-map diffusion.

Byte-stream CCM (Phase 6 §10, kept, with two corrections):
  The serialized payload of L bytes is split into m = L // 64 complete blocks of 64
  bytes viewed as 8x8 grids, plus a tail of r = L % 64 bytes left unchanged
  (length preserved, no padding). Each block is permuted with the generalized
  Arnold cat map v' = M^k v (mod 8), M = [[1, p], [q, p*q + 1]], det M = 1.

  Correction 1: modulo 8 the map has order 2..8 for every p, q in 1..7, so M^k can
  be the identity (e.g. p = q = 1, k = 6). Parameters are therefore validated:
  M^k mod N must not be I.
  Correction 2: the number of distinct block permutations is tiny (at most 8 per
  (p, q) pair), so CCM parameters are NOT a key space. They are public
  configuration. All confidentiality comes from AES-256-GCM.

Image CCM + Logistic diffusion (Paper 2 §3.5-3.6) is reproduced for baseline PR04.
"""
from __future__ import annotations

import numpy as np


def cat_matrix(p: int, q: int) -> np.ndarray:
    return np.array([[1, p], [q, p * q + 1]], dtype=np.int64)


def matrix_order(p: int, q: int, n: int) -> int:
    M = cat_matrix(p, q) % n
    A, k = M.copy(), 1
    while not np.array_equal(A, np.eye(2, dtype=np.int64)):
        A = (A @ cat_matrix(p, q)) % n
        k += 1
    return k


def cat_permutation(n: int, p: int, q: int, k: int) -> np.ndarray:
    """Gather index perm with out.flat = in.flat[perm] for an n x n grid, M^k applied."""
    order = matrix_order(p, q, n)
    if k % order == 0:
        raise ValueError(f"M^k is the identity mod {n} (order {order}); choose another k")
    Mk = np.eye(2, dtype=np.int64)
    for _ in range(k):
        Mk = (Mk @ cat_matrix(p, q)) % n
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    src = np.stack([i.ravel(), j.ravel()])
    dst = (Mk @ src) % n
    dst_flat = dst[0] * n + dst[1]
    perm = np.empty(n * n, dtype=np.int64)
    perm[dst_flat] = np.arange(n * n)        # pixel at src goes to dst
    return perm


class ByteCCM:
    """Reversible, length-preserving block cat map on a byte string."""

    def __init__(self, p: int = 1, q: int = 2, k: int = 3, n: int = 8):
        self.n, self.p, self.q, self.k = n, p, q, k
        self.block = n * n
        self.perm = cat_permutation(n, p, q, k)
        self.inv = np.argsort(self.perm)
        self.identity_positions = int((self.perm == np.arange(self.block)).sum())

    def forward(self, data: bytes) -> bytes:
        a = np.frombuffer(data, np.uint8)
        m = len(a) // self.block
        head = a[: m * self.block].reshape(m, self.block)[:, self.perm]
        return head.tobytes() + a[m * self.block:].tobytes()

    def inverse(self, data: bytes) -> bytes:
        a = np.frombuffer(data, np.uint8)
        m = len(a) // self.block
        head = a[: m * self.block].reshape(m, self.block)[:, self.inv]
        return head.tobytes() + a[m * self.block:].tobytes()


# ------------------------------------------------------------------ Logistic diffusion
def logistic_keystream(length: int, x0=0.3141592653589793, mu=3.99, n0=1000, kappa=14) -> np.ndarray:
    """Paper 2 Eq. (5)-(6): z_{k+1} = mu z_k (1 - z_k); phi = round(z * 10^kappa) mod 256."""
    z = x0
    for _ in range(n0):
        z = mu * z * (1.0 - z)
    out = np.empty(length, dtype=np.uint8)
    for i in range(length):
        z = mu * z * (1.0 - z)
        out[i] = int(round(z * 10 ** kappa)) % 256
    return out


class LogisticDiffusion:
    """Paper 2 Eq. (7)-(8) on bytes: c_k = phi_k XOR ((s_k + phi_k) mod 256) XOR c_{k-1}, c_0 = S.
    Keystream is cached up to the longest length seen (it is plaintext-independent)."""

    def __init__(self, x0=0.3141592653589793, mu=3.99, n0=1000, kappa=14, seed_byte=97):
        self.params = (x0, mu, n0, kappa)
        self.S = seed_byte
        self._ks = np.zeros(0, np.uint8)

    def _keystream(self, n):
        if n > len(self._ks):
            self._ks = logistic_keystream(max(n, 2 * len(self._ks), 4096), *self.params)
        return self._ks[:n]

    def forward(self, data: bytes) -> bytes:
        s = np.frombuffer(data, np.uint8).astype(np.uint16)
        phi = self._keystream(len(s)).astype(np.uint16)
        A = (phi ^ ((s + phi) & 0xFF)).astype(np.uint8)
        c = np.bitwise_xor.accumulate(np.concatenate([[self.S], A]).astype(np.uint8))[1:]
        return c.tobytes()

    def inverse(self, data: bytes) -> bytes:
        c = np.frombuffer(data, np.uint8)
        prev = np.concatenate([[self.S], c[:-1]]).astype(np.uint8)
        phi = self._keystream(len(c))
        A = phi ^ c ^ prev
        s = (A.astype(np.int16) - phi.astype(np.int16)) % 256
        return s.astype(np.uint8).tobytes()


# ------------------------------------------------------------------ Paper 2 chaos-only (PR04)
class ImageChaos:
    """Paper 2 chaotic stage on a C x N x N uint8 image: R rounds of (pixel-major
    Logistic diffusion, then cat-map permutation with a, b, n iterations per round)."""

    def __init__(self, a=5, b=7, iters=12, rounds=3, **logistic_kw):
        self.a, self.b, self.iters, self.rounds = a, b, iters, rounds
        self.diff = LogisticDiffusion(**logistic_kw)
        self._perm = {}

    def _p(self, n):
        if n not in self._perm:
            self._perm[n] = cat_permutation(n, self.a, self.b, self.iters)
        return self._perm[n]

    def forward(self, img: np.ndarray) -> np.ndarray:
        C, N, _ = img.shape
        perm, L = self._p(N), C * N * N
        ks = self.diff._keystream(self.rounds * L)
        u = img.copy()
        for r in range(self.rounds):
            s = u.transpose(1, 2, 0).ravel().astype(np.uint16)       # pixel-major
            phi = ks[r * L:(r + 1) * L].astype(np.uint16)
            A = (phi ^ ((s + phi) & 0xFF)).astype(np.uint8)
            c = np.bitwise_xor.accumulate(np.concatenate([[self.diff.S], A]).astype(np.uint8))[1:]
            u = c.reshape(N, N, C).transpose(2, 0, 1)
            u = u.reshape(C, N * N)[:, perm].reshape(C, N, N)
        return np.ascontiguousarray(u)

    def inverse(self, E: np.ndarray) -> np.ndarray:
        C, N, _ = E.shape
        perm, L = self._p(N), C * N * N
        inv = np.argsort(perm)
        ks = self.diff._keystream(self.rounds * L)
        u = E.copy()
        for r in reversed(range(self.rounds)):
            u = u.reshape(C, N * N)[:, inv].reshape(C, N, N)
            c = u.transpose(1, 2, 0).ravel()
            prev = np.concatenate([[self.diff.S], c[:-1]]).astype(np.uint8)
            phi = ks[r * L:(r + 1) * L]
            s = ((phi ^ c ^ prev).astype(np.int16) - phi.astype(np.int16)) % 256
            u = s.astype(np.uint8).reshape(N, N, C).transpose(2, 0, 1)
        return np.ascontiguousarray(u)
