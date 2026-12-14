"""Network shape, parameter-count and gradient tests (Phase 7 gate 7)."""
import torch

import pytest

from p3.models import Discriminator, WaveletAEGAN, n_params

# ---------------------------------------------------------------- networks
@pytest.mark.parametrize("C,enc,dec,disc", [(1, 16792, 16788, 24305), (3, 17944, 17948, 25457)])
def test_parameter_counts_phase6(C, enc, dec, disc):
    g = WaveletAEGAN(C, "A")
    assert n_params(g.encoder) == enc and n_params(g.decoder) == dec
    assert n_params(Discriminator(4 * C)) == disc
    x = torch.zeros(2, 4 * C, 32, 32)
    y, z = g(x)
    assert y.shape == (2, 4 * C, 32, 32) and z.shape == (2, 8, 8, 8)
    assert Discriminator(4 * C)(x).shape == (2, 1, 4, 4)


def test_gradient_flow_through_ste():
    g = WaveletAEGAN(1, "A")
    x = torch.rand(4, 4, 32, 32) * 2 - 1
    y, z = g(x)
    (y - x).abs().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in g.encoder.parameters())
    assert sum(float(p.grad.abs().sum()) for p in g.encoder.parameters()) > 0
