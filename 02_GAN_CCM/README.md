# Contribution 2 — GAN-based encryption with Logistic-map diffusion and Chaotic Cat Map (GAN–CCM)

This folder holds the **final, multi-seed implementation** of the second contribution: a learned encryption
generator G_E and decryption generator G_D (trained adversarially), followed by a keyed chaotic stage made of
Logistic-map diffusion and a generalized Arnold Cat Map (CCM).

| Item | Value |
|---|---|
| Notebook | `notebooks/GAN_CCM_Paper2_Final_MultiSeed_EXECUTED.ipynb` (original executed notebook, unchanged) |
| Notebook version | `P2-final-multiseed-1.0` |
| Experiment ID | `P2MS-81bdb5814b59` (fingerprint in `configs/fingerprint.txt`) |
| Run date | 2026-12-11 (from `configs/config.json` and `logs/run_log.txt`) |
| Hardware | Google Colab, Tesla T4 |
| Environment | Python 3.13.18, torch 2.14.1+cu130, numpy 2.4.6, scipy 1.16.3, scikit-learn 1.6.1, pandas 2.2.3, medmnist 3.0.2 (`configs/environment_*.json`) |

> **Reconstruction is approximate (lossy).** Only configuration M05 (chaotic stage on the plain image, no
> generators) is exactly invertible. All GAN configurations reconstruct with a PSNR of about 24–31 dB.

## What is in this folder

| Path | What it is | Provenance |
|---|---|---|
| `notebooks/GAN_CCM_Paper2_Final_MultiSeed_EXECUTED.ipynb` | The final executed notebook with its outputs | Original, byte-identical to the file supplied by the author |
| `src/gan_ccm_paper2_notebook_code.py` | Verbatim export of the notebook's 27 code cells, for reading on GitHub | Generated from the notebook; no code changed. Not a refactored module: run the notebook |
| `configs/config.json`, `fingerprint.txt`, `environment_*.json` | Run configuration and environment written by the final run | Original run outputs |
| `results/tables/` | Main results (mean ± SD over seeds), parameter counts, architecture tables, dataset summary, stage-trace and training summaries | Original run outputs |
| `results/metrics/` | Per-dataset/seed summaries, `all_results_per_seed.csv`, per-image and per-pair (NPCR/UACI) metrics | Original run outputs |
| `results/analysis/` | Seed statistics, paired seed differences, per-image Wilcoxon M04 vs M06, NPCR absorption, training histories | Original run outputs |
| `results/sensitivity/` | Weight-perturbation sensitivity and cross-seed decoder results | Original run outputs |
| `results/timing/` | Stage-wise timing | Original run outputs |
| `results/histories/` | Per-epoch training histories (18 runs: 3 datasets × 3 seeds × {adversarial, no-adversarial}) | Original run outputs |
| `results/classifier/classifier_results.csv` | Downstream classification on original vs decrypted images | Original run output (classifier weights not included) |
| `results/images/` | Stage images and test samples (64×64, derived from MedMNIST test images) | Original run outputs |
| `results/superseded_single_seed_v2_3/` | Earlier single-seed (seed 42) results, transcribed, kept by the notebook for documentation | **Superseded — not final results** |
| `figures/` | Figures F01–F10 (PNG) | Original run outputs |
| `logs/run_log.txt`, `verification_runs.csv` | Run log and checkpoint verification table | Original run outputs |
| `tests/test_notebook_smoke.py` | Runs the original notebook end-to-end in its built-in smoke mode | New (testing only) |

**Not included:** the trained G_E/G_D/discriminator checkpoints (not supplied; the run log shows they exist on
the author's Drive — the last log line recomputes M04 PSNR from a checkpoint and matches the stored value
27.8406 dB) and the three downstream classifier checkpoints (`classifier_best.pt`, withheld pending the
author's approval to distribute weights).

## Method summary

**Generators G_E and G_D** (same architecture): Conv 7×7 (32) → Conv s2 (64) → Conv s2 (128) → 2 residual
blocks → two transposed convolutions → Conv 7×7 (C) → Tanh, with BatchNorm + ReLU. Parameters: 778,945 each
for grayscale (C = 1), 785,219 each for RGB (C = 3).

**Discriminator:** PatchGAN, 166,817 (grayscale) / 167,841 (RGB) parameters. It sees uniform noise as "real"
and the quantized G_E output as "fake".

**Quantizer:** u = round(127.5 (clip(y) + 1)) to 8 bits, with a straight-through estimator during training.

**Chaotic stage (3 rounds):** Logistic-map diffusion with ciphertext feedback (μ = 3.99, x0 = 0.3141592653589793,
14 digits, 1,000 transient iterations, S = 97), followed by a generalized Arnold Cat Map (a = 5, b = 7, 12
iterations).

> The chaos key is a **fixed, non-secret experimental key** written in the notebook and in `configs/config.json`
> so the results can be reproduced. It is a demonstration key only and must not be used to protect real data.

**Training (configuration H4):** BCE adversarial loss; reconstruction loss 20 × L1 + 5 × (1 − SSIM);
λ_adv = 0.1 after a warm-up of 40 % of the epochs (20 of 50); 50 epochs; batch 32; Adam lr 2e-4, betas
(0.5, 0.999); AMP; BatchNorm recalibration on 512 images; checkpoint = best validation PSNR (8-bit stored
path). The hyperparameter study that selected H4 (8 configurations × 3 seeds × 50 epochs on BreastMNIST
validation) was run earlier and is **not** repeated by this notebook.

**Configurations evaluated**

| ID | Pipeline |
|---|---|
| M01 | G_E → quantizer (no chaos) |
| M02 | M01 + Logistic diffusion |
| M03 | M01 + Cat Map |
| **M04** | **Proposed: G_E → quantizer → 3 × [diffusion → Cat Map]** |
| M05 | Chaotic stage only on the plain image (exactly invertible) |
| M06 | As M04, generators trained without the adversarial loss |
| M07 | As M01, generators trained without the adversarial loss |

**Additional analyses:** NPCR/UACI on 200 one-pixel-changed pairs; weight-sensitivity and key-sensitivity
(Δx0 = 1e-10); cross-seed decoders; stage trace; stage-wise timing; a frozen SmallCNN downstream classifier
(seed 2026, selected by validation AUC); paired statistics across seeds (t-interval, Holm correction) and
per-image Wilcoxon tests.

## Datasets

MedMNIST v2 at 64 × 64, **full official splits** (downloaded by the notebook through the `medmnist` package):

| Dataset | Channels | Train | Val | Test | Task |
|---|---|---|---|---|---|
| BreastMNIST | 1 | 546 | 78 | 156 | binary |
| PneumoniaMNIST | 1 | 4,708 | 524 | 624 | binary |
| DermaMNIST | 3 | 7,007 | 1,003 | 2,005 | 7-class |

Seeds: 42, 43, 44. See `../docs/DATASETS.md` for download and licence details.

## Main results (test set, mean ± SD over 3 seeds)

Copied from `results/tables/T_main_results_mean_sd.md` (selected columns; see that file for entropy and
correlation columns).

| Dataset | Config | PSNR (dB) | SSIM | NPCR (%) | UACI (%) |
|---|---|---|---|---|---|
| BreastMNIST | M01 | 28.4542 ± 0.7211 | 0.8838 ± 0.0046 | 1.25 ± 0.62 | 0.01 ± 0.00 |
| BreastMNIST | **M04** | **28.4542 ± 0.7211** | **0.8838 ± 0.0046** | **99.57 ± 0.00** | **33.48 ± 0.02** |
| BreastMNIST | M05 | ∞ (exact) | 1.0000 | 99.52 ± 0.00 | 33.48 ± 0.00 |
| BreastMNIST | M06 | 30.5748 ± 0.5582 | 0.9242 ± 0.0068 | 99.55 ± 0.00 | 33.46 ± 0.01 |
| PneumoniaMNIST | **M04** | **27.2218 ± 0.0318** | **0.8142 ± 0.0029** | **93.56 ± 4.82** | **31.42 ± 1.60** |
| PneumoniaMNIST | M05 | ∞ (exact) | 1.0000 | 99.49 ± 0.00 | 33.48 ± 0.00 |
| PneumoniaMNIST | M06 | 27.4437 ± 0.3986 | 0.8170 ± 0.0029 | 88.25 ± 8.25 | 29.66 ± 2.77 |
| DermaMNIST | **M04** | **24.5343 ± 1.3920** | **0.6838 ± 0.0247** | **93.25 ± 7.16** | **31.33 ± 2.43** |
| DermaMNIST | M05 | ∞ (exact) | 1.0000 | 99.55 ± 0.00 | 33.43 ± 0.00 |
| DermaMNIST | M06 | 23.6809 ± 0.3530 | 0.6542 ± 0.0513 | 90.58 ± 5.05 | 30.44 ± 1.68 |

These values match the Paper 2 final manuscript (M04 PSNR 28.45 / 27.22 / 24.53 dB; NPCR 99.57 / 93.56 /
93.25 %).

## How to run

### Final run (reproduces the reported experiment; GPU needed)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DDUma7/Medical-Image-Encryption-IoMT/blob/main/02_GAN_CCM/notebooks/GAN_CCM_Paper2_Final_MultiSeed_EXECUTED.ipynb)

`DDUma7` is a placeholder: replace it once the repository exists.

1. Open the notebook in Colab with a GPU runtime (the reported run used a Tesla T4).
2. Run all cells. In the default `final` mode the notebook mounts Google Drive and writes everything to
   `MyDrive/GAN_CCM_Paper2/final_multiseed/<EXP_ID>/`, with an archive in `MyDrive/GAN_CCM_Paper2/archives/`.
   Outside Colab, set the environment variable `P2_DRIVE_ROOT` to a persistent folder.
3. Training covers 3 datasets × 3 seeds × 2 generator variants at 50 epochs; the reported run took about
   2.5 hours on a T4 (from the timestamps in `logs/run_log.txt`).

GPU non-determinism (cuDNN, AMP) means a re-run may differ slightly from the stored numbers; the stored
results in `results/` are the reported ones.

### Smoke mode (checks the code path; CPU is enough)

```bash
pip install -r requirements.txt
P2_RUN_MODE=smoke pytest -m slow tests/test_notebook_smoke.py      # about 2 minutes on CPU
```

Smoke mode is built into the notebook: it uses small synthetic images in the MedMNIST file format, 2 epochs and
seeds [42, 43], and writes to a temporary folder. It exercises every stage (chaotic-stage round-trip checks,
training, evaluation, statistics, sensitivity, timing, classifier, figures, archive) but **does not reproduce
the reported results**.

## Limitations

- Reconstruction through G_D is lossy (≈24–31 dB PSNR), so the method is not suitable where bit-exact
  recovery of the medical image is required.
- On PneumoniaMNIST and DermaMNIST, M04 NPCR is below 99 % because a one-pixel change in the plain image
  changes the quantized code u in only about 94 % of pairs (`u_changed_pct` column); when u does not change,
  the chaotic stage cannot diffuse the change.
- Only 3 seeds were run, so the paired statistical tests have low power.
- NPCR, UACI, entropy and correlation are statistical indicators; they are not a proof of cryptographic
  security, and the chaotic stage has not undergone formal cryptanalysis.
- The chaos key is fixed and public (demonstration only).
- Images are 64 × 64 MedMNIST images, not full-resolution clinical images.
