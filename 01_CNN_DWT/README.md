# Contribution 1 — CNN–DWT-Based Medical Image Encryption with Residual-Assisted Lossless Reconstruction

The authoritative implementation is the executed notebook `notebooks/CNN_DWT_Medical_Encryption_v4_Full_Research.ipynb` (CNN–DWT V4, full mode, run on Google Colab with a T4 GPU). Its outputs are preserved unchanged. The result files come from the run's own output archive (`cnn_dwt_v4_full.zip`, supplied by the author):

| Path | What it is | Tested here? |
|---|---|---|
| `notebooks/CNN_DWT_Medical_Encryption_v4_Full_Research.ipynb` | Original executed notebook | Its definition cells were executed on CPU by the tests; full training was **not** re-run |
| `src/cnn_dwt_v4_notebook_code.py` | Verbatim export of the notebook's code cells, for reading on GitHub. Not a refactored module. | No; it is a listing |
| `configs/config.json` | Run configuration written by the notebook itself (mode `full`, seeds, epochs, sizes, library versions, GPU) | — original run output |
| `configs/run_settings_transcribed_from_notebook.json` | Settings transcribed by hand from the notebook source, kept for reference | — |
| `results/summary.csv` | Means over 3 seeds × 500 test images for every dataset and variant | — original run output |
| `results/per_seed.csv`, `between_seed_std.csv`, `image_std.csv` | Per-seed means, standard deviation of the seed means, and standard deviation over images | — original run outputs |
| `results/per_image.csv.gz` | 45,000 per-image records (3 datasets × 10 variants × 3 seeds × 500 images) | — original run output, gzip-compressed losslessly (14 MB → 5 MB); `pandas.read_csv` reads it directly |
| `results/differential.csv.gz`, `differential_distribution.csv` | One-pixel-change (NPCR/UACI) records and their distribution summary | — original run outputs (the first gzip-compressed losslessly) |
| `results/hp_study.csv` | Learning-rate study (validation MAE per learning rate) | — original run output |
| `results/histories/` | 18 per-epoch training histories (3 datasets × 3 seeds × {wavelet, spatial}) | — original run outputs |
| `results/indices_and_constants/` | Subset indices (`*_indices.npz`) and the per-sub-band constants of the `deterministic_dwt` baseline (`*_constant.npy`) | — original run outputs (indices only; no image data) |
| `figures/` | 36 figures written by the run (training curves, examples, correlation plots per dataset and seed) | — original run outputs |
| `results/notebook_output_log.txt` | All text outputs of the executed notebook (training logs, learning-rate study, evaluation counts) | — |
| `tests/test_notebook_functions.py` | Executes notebook code cells 1–5 and checks the parameter count, Haar round trip and exact recovery | **Yes**, 3 tests pass |

## Framework overview

Each 64 × 64 8-bit image is processed in five steps:

1. **Integer Haar DWT.** A single-level integer Haar lifting transform maps the image to four 32 × 32 integer sub-bands. A spatial 2 × 2 polyphase split is used in the comparison configuration.
2. **CNN encoder.** A small CNN encoder maps the four sub-bands to an 8 × 16 × 16 latent code. The latent is quantized to 8 bits with tanh × 127 and straight-through rounding.
3. **CNN decoder.** A CNN decoder predicts the four sub-bands from the latent. The prediction is rounded to integers.
4. **Integer residual.** The residual, true minus predicted coefficients, is stored next to the latent. Because the receiver regenerates the same rounded prediction, adding the residual and inverting the Haar transform returns the original image exactly.
5. **Experimental cipher.** The serialized payload (latent + residual) is protected with an experimental V2 cipher: a chaotic-map key stream drives a permutation and bidirectional modular diffusion. A V1 cipher is kept as a control (`legacy_diffusion`), and AES-GCM and SHAKE-256 references are included for comparison.

**Architecture.**

| Part | Layers |
|---|---|
| Encoder | Conv(4→16, 3×3) – ReLU – Conv(16→32, 3×3, stride 2) – ReLU – Conv(32→8, 3×3) – tanh |
| Decoder | Conv(8→32) – ReLU – nearest ×2 upsampling – Conv(32→16) – ReLU – Conv(16→4) – tanh |

The model has **15,084** trainable parameters; the tests check this number.

## Datasets and preprocessing

MedMNIST v2 at 64 × 64, single channel, downloaded with `medmnist` 3.0.2 (code cell 6 of the notebook):

| Dataset | Modality | Official train / val / test | Used here |
|---|---|---|---|
| OCTMNIST | Retinal OCT | 97,477 / 10,832 / 1,000 | 10,000 train (per seed), 2,000 validation, 500 test |
| OrganAMNIST | Abdominal CT | 34,561 / 6,491 / 17,778 | same |
| TissueMNIST | Kidney cortex microscopy | 165,466 / 23,640 / 47,280 | same |

**Subsets.**

- Validation and test images are drawn once with seed 42 and shared by all training seeds.
- Training images are drawn with the training seed itself (42, 123 or 2026).
- All subsets are drawn without replacement (`numpy.random.default_rng(seed).choice`).

**Network input scaling.** Sub-band coefficients are divided by 512 at the network input. Predictions are multiplied by 512 and rounded.

## Training, validation and testing configuration

| Setting | Value |
|---|---|
| Seeds | 42, 123, 2026 (`torch.use_deterministic_algorithms(True)`) |
| Optimizer / loss | Adam / mean absolute error on the sub-bands |
| Learning-rate study | 1e-4, 5e-4, 1e-3 for 3 epochs each, selected on validation MAE (1e-3 selected in the logged runs) |
| Batch size | 64 |
| Maximum epochs | 30; early stopping after 5 epochs without validation improvement; best-validation weights kept |
| Evaluated variants | `trained_dwt_cnn` (proposed), `spatial_cnn`, `untrained_dwt_cnn`, `deterministic_dwt`, `dwt_neighbor_predictor`, `dwt_chaos`, `chaos_only`, `legacy_diffusion`, `shake_reference`, `aes_gcm_reference` |
| Metrics | MSE, PSNR, SSIM, entropy, adjacent-pixel CC (H/V/D), NPCR, UACI, payload and zlib bytes, encryption and decryption time, residual MAE and entropy, prediction PSNR and SSIM |

**Software and hardware.** Google Colab with a T4 GPU (notebook metadata). `configs/config.json` records Python 3.13.18, torch 2.14.1+cu130, medmnist 3.0.2 and a Tesla T4. Other package versions were not recorded by the notebook.

## How to run

**Colab.**

1. Open the notebook (see the badge in the main README) and select a GPU runtime.
2. Run all cells. `MODE = "full"` in code cell 1 reproduces the reported run. `"smoke"` and `"pilot"` are short checks.
3. Results are written to `cnn_dwt_v4_full/` in the working directory: `per_image.csv`, `summary.csv`, `per_seed.csv`, `hp_study.csv`, models and figures. The final cell zips that folder.

Download `cnn_dwt_v4_full.zip` before the Colab session ends.

**Locally.**

```bash
pip install -r requirements.txt
jupyter notebook notebooks/CNN_DWT_Medical_Encryption_v4_Full_Research.ipynb
pytest -q tests          # CPU, no dataset download
```

The notebook's data cells use `/root/.medmnist`. On another machine, change `DATA_ROOT` in code cells 6–7 and `root=` in the training cell to a writable folder.

**Encryption and decryption.**

- `pack2` serializes the latent and residual, and `cipher(..., kind="v2")` encrypts the payload.
- `cipher(..., reverse=True)` followed by `unpack2` decrypts and reconstructs.
- `evaluate2` asserts exact recovery for every test image.

The demonstration keys are derived from the seed and the test index and are **not secret**.

**Ablations.** The ten variants above are evaluated in the same loop (code cell 8, steps 9–10). No separate run is needed.

## Expected verified results

The following values come from `results/summary.csv` (means over 3 seeds × 500 test images).

**Proposed configuration (`trained_dwt_cnn`).**

| Dataset | Exact recovery | Prediction PSNR (dB) / SSIM | Payload bytes | zlib bytes | Residual entropy (bits) | Cipher entropy | NPCR (%) | UACI (%) |
|---|---|---|---|---|---|---|---|---|
| OCTMNIST | all 500 × 3 | 34.72 / 0.928 | 10,240 | 4,734.71 | 3.98 | 7.982 | 99.35 | 33.38 |
| OrganAMNIST | all 500 × 3 | 29.59 / 0.910 | 10,240 | 5,324.17 | 4.61 | 7.982 | 99.00 | 33.28 |
| TissueMNIST | all 500 × 3 | 46.35 / 0.990 | 10,240 | 2,873.36 | 1.59 | 7.982 | 99.54 | 33.47 |

**All variants.** The notebook reports 45,000 evaluation records and 45,000 exact reconstructions (`results/notebook_output_log.txt`).

**Seed variation.** Between-seed standard deviations are in `results/between_seed_std.csv` and image-level standard deviations in `results/image_std.csv`.

**Notes on provenance.**

- The last code cell of the supplied notebook copy (between-seed statistics and archive) has no stored execution count or output, but its output files (`between_seed_std.csv`, `differential_distribution.csv`, `config.json`) are in the run archive, so it was run in the session. The notebook copy was probably saved before that cell finished. (INFERENCE)
- The trained model weights (18 small `.pt` files, about 1.2 MB in total) are in the archive but are **not included** until the author approves distributing weights.

## Scientific limitations

- **Experimental cipher.** The V2 cipher has not been cryptographically analysed. Its statistics (entropy, CC, NPCR, UACI) are not proof of security. A one-pixel change affects fewer than 100% of bytes for several variants.
- **Floating-point decoder.** Exact recovery requires the sender and the receiver to produce the same rounded prediction. The decoder runs in floating point, so cross-device agreement is not guaranteed by construction. Contribution 3 removes this limitation with a fixed-point decoder.
- **Payload size.** The 10,240-byte payload is larger than the 4,096-byte raw image. Storage reduction depends on subsequent entropy coding, measured here with zlib.
- **Data scope.** The evaluation uses 64 × 64 8-bit MedMNIST subsets, not full-resolution clinical images.
