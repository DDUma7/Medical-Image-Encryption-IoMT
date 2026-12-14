# Reproducibility

## What can and cannot be reproduced from this package

| Item | C1 CNN–DWT | C2 GAN–CCM | C3 Hybrid |
|---|---|---|---|
| Executed notebook | yes | yes (final multi-seed run) | yes (50-epoch run); AB03 correction: procedure included, executed copy missing |
| Source code | in the notebook (verbatim listing in `src/`) | in the notebook (verbatim listing in `src/`) | `src/p3/` (final, tested) |
| Software tests | 3 tests, pass on CPU | 1 end-to-end smoke test of the notebook, passes on CPU | 64 tests, pass on CPU |
| Result files | complete run archive (summary, per-seed, per-image, differential, LR study, histories, figures) | complete run archive (tables, metrics, analysis, sensitivity, timing, classifier, histories, figures, logs) | complete corrected archive |
| Trained weights | in the author's archive, not included pending approval | not supplied (kept on the author's Drive); classifier weights withheld pending approval | not available (kept on the authors' Google Drive) |
| Training histories | `results/histories/` (18 runs) | `results/histories/` (18 runs) | `training_records/` (55 runs) |

Because no weights are distributed, reproducing the reported numbers requires retraining with the notebooks.

## Seeds and determinism

**Contribution 1.**

- Seeds: 42, 123 and 2026 for training; 42 for the validation and test subsets.
- `torch.use_deterministic_algorithms(True)` and `CUBLAS_WORKSPACE_CONFIG=:4096:8` are set.
- Per-image demonstration keys are `default_rng(seed + test_index).integers(1, 2**32)`.

**Contribution 2.**

- Seeds 42, 43 and 44 for generator training; seed 42 for the 200 NPCR pairs; seeds 1001–1003 for weight perturbations; seed 2026 for the downstream classifier.
- Training uses AMP and cuDNN on the GPU, so it is not bit-reproducible; the fixed chaotic stage is deterministic.
- The chaos key is fixed in the notebook configuration (non-secret demonstration key).

**Contribution 3.**

- Seed 42 everywhere, with subset offsets +0/+1/+2 for train/validation/test.
- Training resumes from `latest.pt`, which stores weights, optimizer state and RNG state.
- AES-256-GCM nonces are unique per message and checked for duplicates (`results/security_tests/*/security.json`).

**GPU limits.** GPU training is not guaranteed to be bit-identical across GPU models, driver or CUDA versions, or library versions. A re-run should give closely similar, not necessarily identical, values.

**Exactness.**

- In C1, exactness requires the same rounded floating-point prediction at the sender and the receiver.
- In C3, exactness does not depend on the device: the decoder is a fixed-point integer network. The run's CPU–GPU check found 0 mismatching predictions for 64 random latents per dataset.

## Environments recorded by the runs

| | C1 | C2 | C3 |
|---|---|---|---|
| Platform | Google Colab | Google Colab | Google Colab (high-memory) |
| GPU | Tesla T4 | Tesla T4 | NVIDIA L4, CUDA 13.0, cuDNN 9.29 |
| Python | 3.13.18 | 3.13.18 | 3.13.18 |
| PyTorch | 2.14.1+cu130 | 2.14.1+cu130 | 2.14.1+cu130 |
| medmnist | 3.0.2 | 3.0.2 | 3.0.2 |
| Others | not recorded | numpy 2.4.6, scipy 1.16.3, scikit-learn 1.6.1, pandas 2.2.3 | numpy 2.4.6, scipy 1.16.3, pandas 2.2.3, scikit-image 0.25.2, cryptography 51.0.0, constriction 0.5.0, imagecodecs 2026.11.11 |

The tests in this package were run on CPU with PyTorch 2.15.0 (see `IMPLEMENTATION_VERIFICATION.md`).

## Step by step

### Contribution 3 (hybrid framework)

1. `pip install -r 03_Hybrid_Framework/requirements.txt`, then `pytest -q 03_Hybrid_Framework/tests` (64 tests).
2. Open `03_Hybrid_Framework/notebooks/Paper3_Extended_Ablation_50Epoch_EXECUTED.ipynb` in Colab with a GPU and run all cells.
   - The notebook writes the package, mounts Drive, runs its own unit tests, loads and verifies the datasets, and runs stages 2–7.
   - All outputs go to `MyDrive/Paper3_Extended_Ablation_50Epoch/`.
   - If the session disconnects, run all cells again; completed work is skipped.
3. Run `notebooks/Paper3_AB03_Correction.ipynb` on the same Drive folder. It re-evaluates AB03 from the saved checkpoints with clipping and regenerates the tables and figures.
4. Compare `results/tables/ablation_primary_all.csv` and `results/tables/controlled_removal_and_codecs.csv` with the files in this repository.

### Contribution 1 (CNN–DWT)

1. Open `01_CNN_DWT/notebooks/CNN_DWT_Medical_Encryption_v4_Full_Research.ipynb` in Colab with a GPU.
2. Keep `MODE = "full"` and run all cells, including the final provenance cell.
3. Download `cnn_dwt_v4_full.zip`. Compare its `summary.csv` and `between_seed_std.csv` with the files in `01_CNN_DWT/results/`.

### Contribution 2 (GAN–CCM)

1. `pip install -r 02_GAN_CCM/requirements.txt`, then `P2_RUN_MODE=smoke pytest -m slow 02_GAN_CCM/tests` (about 2 minutes on CPU; checks the code path only).
2. Open `02_GAN_CCM/notebooks/GAN_CCM_Paper2_Final_MultiSeed_EXECUTED.ipynb` in Colab with a GPU and run all cells in the default `final` mode. Outputs go to `MyDrive/GAN_CCM_Paper2/final_multiseed/<EXP_ID>/`.
3. Compare `tables/T_main_results_mean_sd.csv` with `02_GAN_CCM/results/tables/T_main_results_mean_sd.csv`. Expect small differences from GPU non-determinism.
