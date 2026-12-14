"""Conventional codec exactness tests (Phase 7 gate 6)."""
import numpy as np
import pytest

from p3 import baselines

RNG = np.random.default_rng(7)


def images(C, n=2):
    fixed = [np.zeros((C, 64, 64), np.uint8), np.full((C, 64, 64), 255, np.uint8),
             (np.indices((C, 64, 64)).sum(0) % 2 * 255).astype(np.uint8)]
    return fixed + [RNG.integers(0, 256, (C, 64, 64), dtype=np.uint8) for _ in range(n)]


# ---------------------------------------------------------------- baselines
@pytest.mark.parametrize("name", list(baselines.CODECS))
def test_baseline_exact(name):
    e, d = baselines.CODECS[name]
    for C in (1, 3):
        for x in images(C, 2):
            assert np.array_equal(d(e(x), C, 64, 64), x), name
