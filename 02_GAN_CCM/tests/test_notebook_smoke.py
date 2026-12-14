"""End-to-end smoke test of the Paper 2 notebook.

Executes the ORIGINAL executed notebook (outputs cleared in memory, file not modified) with
P2_RUN_MODE=smoke. In smoke mode the notebook uses small synthetic images in the MedMNIST file format,
2 epochs and 2 seeds, and writes to a temporary folder; it runs every code path (chaotic-stage
round-trip checks, training, evaluation, statistics, sensitivity, timing, classifier, figures, archive).
It does NOT reproduce the reported results. About 2 minutes on CPU.

Requires: pip install nbclient nbformat ipykernel
"""
import os
from pathlib import Path

import pytest

NB = Path(__file__).resolve().parents[1] / "notebooks" / "GAN_CCM_Paper2_Final_MultiSeed_EXECUTED.ipynb"


@pytest.mark.slow
def test_notebook_runs_in_smoke_mode(tmp_path, monkeypatch):
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    monkeypatch.setenv("P2_RUN_MODE", "smoke")
    monkeypatch.setenv("P2_SMOKE_ROOT", str(tmp_path / "out"))
    nb = nbformat.read(str(NB), as_version=4)
    for c in nb.cells:
        if c.cell_type == "code":
            c.outputs = []
    nbclient.NotebookClient(nb, timeout=1800, kernel_name="python3",
                            resources={"metadata": {"path": str(tmp_path)}}).execute()
    archives = list((tmp_path / "out" / "archives").glob("*.zip"))
    assert archives, "smoke run did not write its archive"
