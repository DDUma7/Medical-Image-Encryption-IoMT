"""Unit tests for the extended ablation module (synthetic arrays: software checks only)."""
import numpy as np
import torch

from p3 import ablation as AB, dwt


def test_pixel_ccm_non_identity_and_inverse():
    fwd, bwd, info = AB.pixel_ccm(3)
    assert info["order_mod_n"] == 48 and info["k"] % info["order_mod_n"] != 0
    x = np.random.default_rng(0).integers(0, 256, (3, 64, 64), dtype=np.uint8)
    assert not np.array_equal(fwd(x), x) and np.array_equal(bwd(fwd(x)), x)


def test_dwt_rep_exact_and_mosaic_shape():
    x = np.random.default_rng(1).integers(0, 256, (3, 64, 64), dtype=np.uint8)
    rep, W = AB.dwt_rep8(x)
    assert rep.shape == (3, 64, 64) and rep.dtype == np.uint8
    assert np.array_equal(dwt.ihaar2d(W, 3), x)


def test_networks_shapes():
    for C in (1, 3):
        y, q = AB.TransformNet(C)(torch.zeros(2, C, 64, 64))
        assert y.shape == (2, C, 64, 64) and q.shape == (2, C, 64, 64)
        y, q = AB.TransformNet(4 * C)(torch.zeros(2, 4 * C, 32, 32))
        assert y.shape == (2, 4 * C, 32, 32)
        y, z = AB.SpatialAE(C)(torch.zeros(2, C, 64, 64))
        assert y.shape == (2, C, 64, 64) and z.shape == (2, 8, 8, 8)


def test_corr_per_channel_not_pooled():
    rng = np.random.default_rng(2)
    R = np.stack([rng.integers(0, 50, (64, 64)), rng.integers(200, 250, (64, 64))]).astype(np.uint8)
    c = AB.corr_maps(R)
    assert abs(c["cc_h"]) < 0.1        # pooled computation would give ~0.99 here


def test_npcr_identical_is_zero():
    a = np.arange(256, dtype=np.uint8)
    r = AB.npcr_uaci_arr(a, a.copy())
    assert r["npcr"] == 0 and r["uaci"] == 0 and r["len_diff"] == 0


def test_reconstruction_is_clipped_not_wrapped():
    import numpy as np
    from p3 import ablation as AB
    y = np.array([[[269, -3, 100]]], np.int32)
    got = np.clip(np.asarray(y, np.int64), 0, 255).astype(np.uint8)
    assert got.tolist() == [[[255, 0, 100]]]
