"""Foundational verification tests (Phase 7 gates 2-7). Run: python -m pytest -q tests"""
import numpy as np
import pytest
import torch

from p3 import aead, ccm, dwt, entropy
from p3.config import CHANNELS
from p3.data import EXPECTED

RNG = np.random.default_rng(2026)


def images(C, n=50):
    fixed = [np.zeros((C, 64, 64), np.uint8), np.full((C, 64, 64), 255, np.uint8),
             (np.indices((C, 64, 64)).sum(0) % 2 * 255).astype(np.uint8)]
    return fixed + [RNG.integers(0, 256, (C, 64, 64), dtype=np.uint8) for _ in range(n)]


# ---------------------------------------------------------------- datasets
def test_split_totals():
    tr = sum(v[0] for v in EXPECTED.values()); va = sum(v[1] for v in EXPECTED.values())
    te = sum(v[2] for v in EXPECTED.values())
    assert (tr, va, te, tr + va + te) == (309765, 42568, 68843, 421176)
    assert CHANNELS["dermamnist"] == 3 and sum(c == 1 for c in CHANNELS.values()) == 5


# ---------------------------------------------------------------- integer DWT
@pytest.mark.parametrize("C", [1, 3])
def test_haar_roundtrip_and_ranges(C):
    r = dwt.band_ranges(C)
    for x in images(C):
        w = dwt.haar2d(x)
        assert w.shape == (4 * C, 32, 32)
        assert np.array_equal(dwt.ihaar2d(w, C), x)
        assert (w.min((1, 2)) >= r[:, 0]).all() and (w.max((1, 2)) <= r[:, 1]).all()


def test_haar_range_attained():
    x = np.zeros((1, 64, 64), np.uint8)
    x[0, 0::2, 1::2] = 255; x[0, 1::2, 0::2] = 255
    assert dwt.haar2d(x)[3].min() == -510
    x = 255 - x
    assert dwt.haar2d(x)[3].max() == 510


def test_haar_torch_matches_numpy():
    x = torch.from_numpy(RNG.integers(0, 256, (8, 3, 64, 64)).astype(np.uint8))
    t = dwt.haar2d_torch(x).numpy()
    for i in range(8):
        assert np.array_equal(t[i], dwt.haar2d(x[i].numpy()))


def test_multilevel_and_polyphase():
    x = RNG.integers(0, 256, (3, 64, 64))
    ll, det = dwt.haar2d_levels(x, 3)
    assert ll.shape == (3, 8, 8) and np.array_equal(dwt.ihaar2d_levels(ll, det), x)
    assert np.array_equal(dwt.ispatial_polyphase(dwt.spatial_polyphase(x), 3), x)


# ---------------------------------------------------------------- residual arithmetic
def test_arbitrary_integer_residual_correction():
    for C in (1, 3):
        r = dwt.band_ranges(C)
        for x in images(C, 20):
            W = dwt.haar2d(x).astype(np.int64)
            W_hat = np.stack([RNG.integers(lo, hi + 1, (32, 32)) for lo, hi in r])   # any prediction
            R = W - W_hat
            assert np.abs(R).max() <= 1020                                           # alphabet bound
            assert np.array_equal(dwt.ihaar2d(W_hat + R, C), x)


# ---------------------------------------------------------------- entropy coding
def test_freq_tables_exact_total():
    for (lo, hi) in [(0, 255), (-255, 255), (-510, 510), (-1020, 1020)]:
        for s in entropy.default_scale_grid():
            f = entropy.logistic_freq_table(lo, hi, 0.0, s)
            assert f.sum() == entropy.TOTAL and f.min() >= 1 and f.size == hi - lo + 1


def test_coder_roundtrip_extremes():
    bank = entropy.ScaleBank(1020, entropy.default_scale_grid())
    for r in [np.full(1024, -1020), np.full(1024, 1020), RNG.integers(-1020, 1021, 1024),
              np.round(RNG.laplace(0, 2, 1024)).astype(int)]:
        k = bank.best_index(r)
        b = entropy.Coder.encode([(r, bank.tables[k], -1020)])
        assert np.array_equal(entropy.Coder.decode(b, [(r.size, bank.tables[k], -1020)])[0], r)


def test_coder_rejects_out_of_alphabet():
    bank = entropy.ScaleBank(10, entropy.default_scale_grid(4))
    with pytest.raises(ValueError):
        entropy.Coder.encode([(np.array([11]), bank.tables[0], -10)])


# ---------------------------------------------------------------- CCM and diffusion
def test_ccm_identity_parameters_rejected():
    with pytest.raises(ValueError):
        ccm.ByteCCM(5, 7, 12)          # Paper 2's (a, b, n) are the identity on 8x8 blocks
    with pytest.raises(ValueError):
        ccm.ByteCCM(1, 1, 6)


@pytest.mark.parametrize("L", [0, 1, 63, 64, 65, 127, 128, 1000, 2541, 9000])
def test_ccm_variable_length(L):
    c = ccm.ByteCCM(1, 2, 3)
    d = RNG.bytes(L)
    f = c.forward(d)
    assert len(f) == L and c.inverse(f) == d
    if L >= 64:
        assert f != d or len(set(d[:64])) == 1


def test_logistic_and_image_chaos():
    ld = ccm.LogisticDiffusion()
    for L in (0, 1, 7, 4096, 9001):
        d = RNG.bytes(L)
        assert ld.inverse(ld.forward(d)) == d
    assert ccm.matrix_order(5, 7, 64) == 48               # Paper 2 reports period 48
    ic = ccm.ImageChaos()
    for C in (1, 3):
        im = RNG.integers(0, 256, (C, 64, 64), dtype=np.uint8)
        assert np.array_equal(ic.inverse(ic.forward(im)), im)


# ---------------------------------------------------------------- AES-256-GCM
def test_gcm_known_answers():
    assert all(r["encrypt_match"] and r["decrypt_match"] for r in aead.run_kats())


def test_container_and_tampering():
    s = aead.Sealer()
    h = aead.Header(16, aead.FLAG_CCM, 1, 64, 64, b"abcd")
    for L in (0, 1, 2500):
        pt = RNG.bytes(L)
        pkg = s.seal(h, pt)
        assert len(pkg) == L + aead.OVERHEAD and s.open(pkg) == (h, pt)
    res = aead.tamper_suite(s, s.seal(h, RNG.bytes(300)), RNG, 100)
    assert all(v == 1.0 for v in res.values())


def test_nonce_uniqueness_and_persistence(tmp_path):
    f = tmp_path / "n.json"
    a = aead.NonceManager(f)
    first = [a.next() for _ in range(2500)]
    a.save()
    b = aead.NonceManager(f)                               # resumed session continues the counter
    second = [b.next() for _ in range(2500)]
    assert len(set(first + second)) == 5000
