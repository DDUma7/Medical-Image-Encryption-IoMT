# Contribution 3 — Hybrid Deep Learning-Based Medical Image Compression and Authenticated Encryption

The hybrid framework integrates:

- a reversible integer Haar DWT;
- **RA-WAEGAN**, the Rate-Aware Wavelet Autoencoder–GAN, which is the learned architecture inside the framework, not the framework's name;
- deterministic fixed-point decoding;
- integer residual correction;
- lossless range coding;
- a byte-level Chaotic Cat Map (CCM);
- AES-256-GCM authenticated encryption.

The final experiments are the **50-epoch extended study**: ten component-wise configurations AB01–AB10, controlled ablations and conventional codecs, on six MedMNIST datasets. AB03 was then re-evaluated with clipping. Earlier preliminary (FAST, 3/4/5-epoch) runs are not included.

## What is in this folder

| Path | Content | Status |
|---|---|---|
| `notebooks/Paper3_Extended_Ablation_50Epoch_EXECUTED.ipynb` | Original executed 50-epoch notebook (Colab, NVIDIA L4), outputs preserved. It writes its own package from an embedded archive. | Authoritative run |
| `notebooks/Paper3_AB03_Correction.ipynb` | AB03 re-evaluation procedure: loads the saved AB03 checkpoints, clips reconstructions to [0, 255] before `uint8`, no retraining. **Unexecuted copy.** | See note below |
| `src/p3/` | Final source package: the package embedded in the executed notebook, plus the one-line AB03 clipping fix in `p3/ablation.py`. No other change. | 64 tests pass (CPU) |
| `tests/` | Unit and integration tests from the package; one test added with the fix | Run here, all pass |
| `results/` | Final result archive **after** the AB03 correction: tables, per-image metrics, controlled ablations, codecs, chaos stages, security tests, visual arrays, dataset manifest | Authoritative values |
| `training_records/` | `config.json`, `training_history.csv` and `train_summary.json` for all 55 trained runs (all 50 epochs) | No weights |
| `configs/` | Run manifest and configuration list written by the notebook | — |
| `logs/` | `run_log.txt`, `unit_tests.txt`, `environment.json` | — |
| `figures/run_figures/` | Figures written by the run (PNG) | — |
| `figures/architecture/` | Method diagrams (overall framework, integer Haar, encoder–decoder, GAN training, rate-aware coding, encryption/decryption workflow, LL-conditioned extension) | — |

> **Note on the AB03 correction notebook.** The corrected results in `results/` were produced by the authors' executed correction run. The result archive identifies it as a "safe correction", and its note states that reconstructions were clipped before `uint8` conversion and that no retraining was performed. The executed copy of that notebook is not in this package. `notebooks/Paper3_AB03_Correction.ipynb` is the correction procedure as distributed, and it implements the same clipping. `src/p3/ablation.py` contains the fix.

## Framework overview

1. **Integer Haar DWT.** A single-level integer Haar lifting transform maps the image to four integer sub-bands (LL, LH, HL, HH). The coefficients are normalized to [−1, 1] for the network.
2. **RA-WAEGAN.** One compact convolutional autoencoder (encoder channels 16-32-32, latent 8 × 8 × 8) predicts the four sub-bands from an 8-bit quantized latent.
   - Its convolutional layers are the CNN feature extractor.
   - During training it is also the generator of a GAN, with a PatchGAN discriminator (LSGAN loss). The discriminator is discarded after training.
   - Training follows a 12 / 17 / 21-epoch schedule: warm-up, then rate-aware training (discretized-logistic rate model), then adversarial training.
   - Parameters: generator 33,580 (C = 1) or 35,892 (C = 3); discriminator 24,305 or 25,457.
3. **Fixed-point decoding.** The decoder is converted to integer arithmetic (12-bit weights, 16-bit activations, 128 calibration images) with a static accumulator bound. Sender and receiver therefore obtain identical predictions.
4. **Integer residual and range coding.** The residual is the true sub-bands minus the prediction. The latent and residual are range coded losslessly (`constriction`).
5. **Byte-level CCM.** A Chaotic Cat Map with parameters (1, 2, 3) permutes the coded bytes.
6. **AES-256-GCM.** The permuted bytes are sealed with AES-256-GCM (`cryptography` library) with a unique 96-bit nonce (4-byte random field + counter, `NonceManager`) and the header as associated data. The container overhead is 42 bytes. The receiver verifies the tag before decoding.

**LL-conditioned extension (HB05, architecture B).** The LL band is coded conventionally (MED predictor + entropy coding), and the network predicts only the detail bands from the latent and the decoded LL band. It was evaluated on OCTMNIST only.

## Datasets and preprocessing

The six MedMNIST v2 datasets at 64 × 64 were loaded with `medmnist` 3.0.2 (`p3/data.py`), which verifies split sizes, shapes and value ranges and records SHA-256 hashes in `results/dataset_manifest.csv`. Subsets are drawn with `subset(n, limit, seed + offset)`, where the offset is 0 for train, 1 for validation and 2 for test.

| Dataset | Modality | Channels | Train / val / test used | Official splits |
|---|---|---|---|---|
| OCTMNIST | Retinal OCT | 1 | 5,000 / 500 / 100 | 97,477 / 10,832 / 1,000 |
| OrganAMNIST | Abdominal CT | 1 | 5,000 / 500 / 100 | 34,561 / 6,491 / 17,778 |
| TissueMNIST | Kidney cortex microscopy | 1 | 5,000 / 500 / 100 | 165,466 / 23,640 / 47,280 |
| BreastMNIST | Breast ultrasound | 1 | 546 / 78 / 100 | 546 / 78 / 156 |
| PneumoniaMNIST | Chest X-ray | 1 | 4,708 / 500 / 100 | 4,708 / 524 / 624 |
| DermaMNIST | Dermatoscopy | 3 (RGB) | 5,000 / 500 / 100 | 7,007 / 1,003 / 2,005 |

Run-internal checkpoint names contain `pilot`. This is the package's name for the subset-training mode (5,000 / 500 limits); it does not indicate a preliminary run.

## Training configuration

| Setting | Value |
|---|---|
| Seed | 42 (single seed) |
| Epochs / batch | 50 / 64 for every trained configuration |
| Integrated framework (AB10, A1–A4, A7, HB05) | Adam, lr_G = lr_D = 1e-4, λ_adv = 0.01, schedule 12 / 17 / 21, model selection on validation bytes (64 images), evaluated every 5 epochs |
| Standalone networks (AB01, AB03, AB04, AB07) | lr 1e-3; GAN lr 2e-4, betas (0.5, 0.999), 10 warm-up epochs, λ_adv = 0.1; width 16; best validation L1 |
| Pixel CCM (AB05) | p, q, k = 5, 7, 12 |
| Byte CCM | (1, 2, 3) |
| Environment | Google Colab, NVIDIA L4, CUDA 13.0, Python 3.13.18, PyTorch 2.14.1+cu130 (`logs/environment.json`) |

The complete manifest is in `configs/extended_ablation_manifest.json`. The configuration of each run is in `training_records/**/config.json`.

## How to run

**Tests (CPU, no dataset download).**

```bash
pip install -r requirements.txt
pytest -q tests            # 64 tests; about 10 s on CPU
```

**Full reproduction (GPU).**

1. Open `notebooks/Paper3_Extended_Ablation_50Epoch_EXECUTED.ipynb` in Colab and select a GPU runtime.
2. Run all cells. The notebook mounts Google Drive and writes everything to `MyDrive/Paper3_Extended_Ablation_50Epoch/`.
   - The run is resumable: training restarts from `latest.pt`, and finished evaluations are skipped.
   - The stages are: (2) non-neural configurations; (3) AB01, AB03, AB07; (4) AB04 and AB06; (5) AB10 and AB09 with size, chaos and authentication records; (6) controlled ablations A1, A2, A4, A7 and HB05 plus eight codecs; (7) tables, figures and ZIP.
3. Run `notebooks/Paper3_AB03_Correction.ipynb` to re-evaluate AB03 with clipping, using the saved checkpoints.

The notebook embeds the package **before** the AB03 fix. The correction notebook embeds the fixed package, which is identical to `src/p3/`.

**Running outside Colab.** If Colab is not detected, the notebook writes to `./drive_local/`.

**Datasets.** The notebook reads its MedMNIST cache from `MyDrive/Paper3_RA_WAEGAN_CCM_AES/datasets`. On a fresh account, `medmnist` downloads the datasets there automatically.

**Encryption and decryption.**

- `p3/codec.py` provides `LearnedCodec.encode` / `decode` (prediction, residual, range coding).
- `p3/ccm.py` provides the byte CCM.
- `p3/aead.py` provides AES-256-GCM with a nonce manager.

The experiment creates a random key in `keys/experiment_aes256.key`. That folder is excluded by `.gitignore` and must never be committed or reused for real data.

**Ablations.** Stage 6 of the notebook runs the controlled ablations. Their results are in `results/tables/controlled_removal_and_codecs.csv` and `results/ablation_results/`.

## Expected verified results

Values are taken from `results/tables/ablation_primary_all.csv` (macro averages over six datasets, 100 test images each). PSNR is shown as ∞ where every image is exact. |CC| is the mean absolute horizontal correlation.

| ID | Configuration | PSNR (dB) | SSIM | \|CC\| (H) | IE (bits) | NPCR (%) | UACI (%) |
|---|---|---|---|---|---|---|---|
| AB01 | CNN only | 42.12 | 0.9925 | 0.9248 | 6.4865 | 0.0580 | 0.0002 |
| AB02 | DWT only | ∞ | 1.0000 | 0.8825 | 5.6231 | 0.0489 | 0.0002 |
| AB03 | CNN + DWT (corrected) | 38.87 | 0.9754 | 0.9246 | 6.5673 | 0.1237 | 0.0005 |
| AB04 | GAN only | 34.43 | 0.9625 | 0.9204 | 6.6808 | 0.0629 | 0.0002 |
| AB05 | CCM only | ∞ | 1.0000 | 0.1640 | 6.5734 | 0.0217 | 0.0001 |
| AB06 | GAN + CCM | 34.43 | 0.9625 | 0.1380 | 6.6808 | 0.0629 | 0.0002 |
| AB07 | Autoencoder only | 27.05 | 0.6764 | 0.7605 | 5.5629 | 0.4456 | 0.0017 |
| AB08 | AES-256-GCM only | ∞ | 1.0000 | 0.0008 | 7.9598 | 99.6032 | 33.4499 |
| AB09 | Integrated framework without AES | ∞ | 1.0000 | 0.0016 | 7.9377 | 49.7616 | 16.7143 |
| AB10 | Complete hybrid framework | ∞ | 1.0000 | 0.0008 | 7.9380 | 99.5963 | 33.4770 |

**Mean package size (bytes)** from `results/tables/controlled_removal_and_codecs.csv`:

| Dataset | Proposed (A3/AB10) | Best conventional codec | Raw + AES-GCM |
|---|---|---|---|
| OCTMNIST | 2,879.20 | 2,203.88 (MED) | 4,138 |
| OrganAMNIST | 3,336.56 | 2,481.69 (JPEG XL) | 4,138 |
| TissueMNIST | 1,972.00 | 1,235.88 (JPEG XL) | 4,138 |
| BreastMNIST | 3,284.56 | 2,512.00 (MED) | 4,138 |
| PneumoniaMNIST | 2,948.88 | 2,226.71 (JPEG XL) | 4,138 |
| DermaMNIST | 6,705.24 | 4,490.70 (JPEG XL) | 12,330 |

**How to read these values.**

- AB01, AB03, AB04, AB06, AB07 and AB09 are representations, not ciphertexts. Their CC, IE, NPCR and UACI describe the representation.
- The near-ideal NPCR and UACI of AB08 and AB10 come from fresh AES-GCM nonces.
- AB07 failed to train on TissueMNIST: the validation L1 loss was constant for 50 epochs. This is reported as a failed configuration.
- For TissueMNIST, the composition summary in `per_image_metrics/tissuemnist/seed42/A3.json` (`breakdown_mean`, from a separate per-image encoding pass) gives 1,971.96 B. The per-image packages give 1,972.00 B.

## Scientific limitations

- **Single seed and small test sets.** One seed and 100 test images per dataset; there is no statistical significance testing. The models had not converged after 50 epochs.
- **Data scope.** The images are 64 × 64 8-bit MedMNIST subsets. Exactness is shown for these arrays, not for clinical DICOM images or metadata.
- **Compression.** Conventional lossless codecs produce smaller packages than the framework at this image size.
- **Adversarial term.** Its effect on package size is negligible and inconsistent (< 0.7%).
- **CCM.** The CCM adds no security beyond AES-256-GCM.
- **Statistics are not security proof.** Confidentiality and integrity rest on AES-256-GCM with a secret, uniformly random key, no nonce reuse and a correct implementation. Key management is out of scope.
- **Deployment.** Timings come from a cloud GPU. IoMT deployment and clinical suitability were not evaluated.
- **AB03 re-evaluation.** It produced small differences in representation statistics (`results/tables/ab03_representation_differences.csv`). Cross-device numerical variation is a possible cause, but it has not been established.
