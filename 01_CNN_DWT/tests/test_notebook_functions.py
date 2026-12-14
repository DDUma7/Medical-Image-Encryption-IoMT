"""Software checks for the Paper 1 (CNN-DWT V4) notebook.

The tests execute the definition cells (code cells 1-5) of the original executed notebook
directly from the .ipynb file, so they test the notebook code itself and not a re-implementation.
They use synthetic arrays only (no MedMNIST download, no training) and run on CPU.
"""
import json
from pathlib import Path

import numpy as np
import pytest

NB = Path(__file__).resolve().parents[1] / "notebooks" / "CNN_DWT_Medical_Encryption_v4_Full_Research.ipynb"


@pytest.fixture(scope="module")
def g(tmp_path_factory):
    import os
    cwd = os.getcwd()
    os.chdir(tmp_path_factory.mktemp("p1"))  # cell 1 creates an output folder in the working directory
    try:
        nb = json.loads(NB.read_text())
        code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        ns = {}
        for i in range(5):  # definitions and built-in round-trip assertions only
            src = "\n".join(l for l in code[i].split("\n") if not l.lstrip().startswith(("%", "!")))
            exec(compile(src, f"notebook_code_cell_{i + 1}", "exec"), ns)
        return ns
    finally:
        os.chdir(cwd)


def test_parameter_count_matches_manuscript(g):
    assert sum(p.numel() for p in g["AE"]().parameters()) == 15084


def test_integer_haar_round_trip(g):
    rng = np.random.default_rng(0)
    for _ in range(20):
        x = rng.integers(0, 256, (64, 64), dtype=np.uint8)
        assert np.array_equal(x, g["ihaar"](g["haar"](x)))


def test_exact_recovery_with_untrained_model_and_v2_cipher(g):
    import torch
    torch.manual_seed(0)
    model = g["AE"]().eval()
    rng = np.random.default_rng(1)
    for _ in range(5):
        x = rng.integers(0, 256, (64, 64), dtype=np.uint8)
        payload = g["pack2"](x, g["haar"], model)[0]
        ct = g["cipher"](payload, 123456789, kind="v2")
        rec = g["unpack2"](g["cipher"](ct, 123456789, True, "v2"), g["ihaar"], model)
        assert np.array_equal(x, rec)
