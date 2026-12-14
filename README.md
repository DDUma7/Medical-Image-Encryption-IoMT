# Medical-Image-Encryption-IoMT

Implementations for the PhD thesis

**A Hybrid Deep Learning Framework utilizing CNN, GAN and Autoencoder for Medical Image Encryption in IoMT**

| | |
|---|---|
| Research scholar | Durgadevi T |
| Research supervisor | M. Sathya |
| Institution | Department of Computer Science, School of Engineering and Technology, Pondicherry University |

> **Repository status (read first).** This package was prepared from the final executed notebooks and result archives available to the authors.
> All three contributions are included, each with its final executed notebook and its original result files. One item is still outstanding: the **executed** copy of the Contribution 3 AB03 correction notebook (its unexecuted procedure and its full corrected results are included).
> Trained model weights are not distributed until the authors approve it. No licence has been assigned yet, so all rights are reserved by the authors until a licence file is added.

## Research overview

Medical images exchanged in Internet of Medical Things (IoMT) environments must remain confidential, must not be altered without detection, and often must be recovered pixel for pixel. Learned image representations from convolutional neural networks (CNNs), autoencoders and generative adversarial networks (GANs) are compact and adaptive, but a network output is an approximation. The thesis studies how such learned representations can be combined with exactly invertible transforms, chaotic permutation and standardized authenticated encryption so that medical images are protected and still recovered exactly.

### Research objectives

1. To investigate deep learning-based approaches for secure medical image encryption in IoMT environments.
2. To study the integration of spatial and frequency-domain image representations for effective medical image encryption.
3. To investigate the role of adversarial learning and latent representation in medical image encryption.
4. To explore lossless reconstruction and compression mechanisms for preserving the exact information content of medical images.
5. To analyse the effectiveness, security and computational efficiency of the proposed medical image encryption frameworks across heterogeneous medical imaging datasets.

## The three research contributions

| Folder | Contribution | Status in this package |
|---|---|---|
| [`01_CNN_DWT`](01_CNN_DWT/README.md) | CNN–DWT-based medical image encryption with residual-assisted lossless reconstruction | Executed notebook, verbatim code listing, run configuration, complete run results (summary, per-seed, per-image, differential, learning-rate study, histories, figures), tests |
| [`02_GAN_CCM`](02_GAN_CCM/README.md) | GAN-integrated medical image encryption using the Logistic map and the Chaotic Cat Map | Executed final multi-seed notebook, verbatim code listing, run configuration and environment, complete results (tables, metrics, statistics, sensitivity, timing, downstream classification, histories, figures, logs), smoke test |
| [`03_Hybrid_Framework`](03_Hybrid_Framework/README.md) | Hybrid deep learning-based medical image compression and authenticated encryption; its learned architecture is the Rate-Aware Wavelet Autoencoder–GAN (RA-WAEGAN) | Executed 50-epoch notebook, final source package, tests, full corrected results, training records, figures |

**Contribution 1** decomposes a 64 × 64 image with a reversible integer Haar wavelet transform. A small convolutional encoder–decoder with 15,084 parameters predicts the four sub-bands from an 8-bit latent code, and an explicit integer residual makes recovery exact. The latent code and residual are then protected by an experimental chaotic permutation–diffusion cipher.

**Contribution 2** trains an encryption generator and a decryption generator adversarially against a PatchGAN discriminator. The 8-bit quantized output of the encryption generator is then passed through three rounds of Logistic-map diffusion with ciphertext feedback and a generalized Arnold Cat Map. Reconstruction through the decryption generator is approximate (lossy), not exact.

**Contribution 3** is the hybrid framework. A reversible integer Haar DWT feeds RA-WAEGAN. RA-WAEGAN is a single compact convolutional autoencoder that acts as the CNN feature extractor and has a quantized 8-bit latent. It also serves as the generator of a GAN, whose discriminator is used only in training, and it is trained with a rate-aware objective. Its decoder is converted into a deterministic fixed-point integer network. An integer residual restores the image exactly. The latent and residual are range coded losslessly, permuted with a byte-level Chaotic Cat Map (CCM), and sealed with AES-256-GCM.

![Overall architecture of the hybrid framework (Contribution 3)](03_Hybrid_Framework/figures/architecture/Fig01_overall_architecture.png)

## Repository organization

```text
Medical-Image-Encryption-IoMT/
├── README.md, CITATION.cff, .gitignore
├── 01_CNN_DWT/
│   ├── notebooks/   executed V4 notebook (outputs preserved)
│   ├── src/         verbatim code listing exported from the notebook (read-only)
│   ├── configs/     run configuration written by the run (+ transcribed settings)
│   ├── results/     run results: summary, per-seed, per-image (gzip), differential, LR study, histories
│   ├── figures/     figures written by the run
│   ├── tests/       tests that execute the notebook's definition cells
│   └── requirements.txt
├── 02_GAN_CCM/
│   ├── notebooks/   executed final multi-seed notebook (outputs preserved)
│   ├── src/         verbatim code listing exported from the notebook (read-only)
│   ├── configs/     run configuration, fingerprint, environment records
│   ├── results/     tables, metrics, analysis, sensitivity, timing, classifier, histories, stage images
│   ├── figures/     figures F01–F10
│   ├── logs/        run log and checkpoint verification
│   ├── tests/       smoke test that runs the whole notebook on synthetic data
│   └── requirements.txt
├── 03_Hybrid_Framework/
│   ├── notebooks/   executed 50-epoch notebook; AB03 correction procedure
│   ├── src/p3/      final source package (50-epoch package + AB03 clipping fix)
│   ├── tests/       64 unit and integration tests
│   ├── configs/     run manifest and configuration list
│   ├── results/     corrected result archive (tables, per-image metrics, security tests, visual arrays)
│   ├── training_records/  per-run configurations, training histories and summaries (no weights)
│   ├── figures/     run figures and architecture diagrams
│   ├── logs/        run log, unit-test log, environment record
│   └── requirements.txt
└── docs/            DATASETS, REPRODUCIBILITY, EXPERIMENTAL_CONFIGURATIONS, IMPLEMENTATION_VERIFICATION
```

## Datasets

All experiments use public MedMNIST v2 datasets at 64 × 64 resolution, downloaded through the `medmnist` Python package (version 3.0.2). Raw datasets are not redistributed here.

- Contribution 1 uses OCTMNIST, OrganAMNIST and TissueMNIST.
- Contribution 2 uses BreastMNIST, PneumoniaMNIST and DermaMNIST (full official splits).
- Contribution 3 uses OCTMNIST, OrganAMNIST, TissueMNIST, BreastMNIST, PneumoniaMNIST and DermaMNIST.

Contributions 1 and 3 use seeded subsets, not the complete official splits. See [`docs/DATASETS.md`](docs/DATASETS.md).

## Installation

```bash
git clone https://github.com/DDUma7/Medical-Image-Encryption-IoMT.git
cd Medical-Image-Encryption-IoMT
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r 03_Hybrid_Framework/requirements.txt      # or 01_CNN_DWT/ or 02_GAN_CCM/requirements.txt
```

Install the PyTorch build that matches your CUDA version from <https://pytorch.org> before installing the other requirements, if needed.

## Execution

| Task | Command or notebook |
|---|---|
| Run the Contribution 3 tests (CPU, about 10 s) | `cd 03_Hybrid_Framework && pytest -q tests` |
| Run the Contribution 1 tests (CPU, a few seconds) | `cd 01_CNN_DWT && pytest -q tests` |
| Run the Contribution 2 smoke test (CPU, about 2 minutes) | `cd 02_GAN_CCM && pytest -m slow tests` |
| Reproduce Contribution 3 (all stages, GPU) | `03_Hybrid_Framework/notebooks/Paper3_Extended_Ablation_50Epoch_EXECUTED.ipynb` |
| Re-evaluate AB03 with clipping | `03_Hybrid_Framework/notebooks/Paper3_AB03_Correction.ipynb` |
| Reproduce Contribution 1 (GPU) | `01_CNN_DWT/notebooks/CNN_DWT_Medical_Encryption_v4_Full_Research.ipynb` |
| Reproduce Contribution 2 (GPU, about 2.5 h on a T4) | `02_GAN_CCM/notebooks/GAN_CCM_Paper2_Final_MultiSeed_EXECUTED.ipynb` |

### Google Colab

Replace `DDUma7` with the account that hosts the repository. These links do not work until the repository exists and is public.

| Notebook | Open in Colab |
|---|---|
| Contribution 1, CNN–DWT V4 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DDUma7/Medical-Image-Encryption-IoMT/blob/main/01_CNN_DWT/notebooks/CNN_DWT_Medical_Encryption_v4_Full_Research.ipynb) |
| Contribution 2, GAN–CCM final multi-seed | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DDUma7/Medical-Image-Encryption-IoMT/blob/main/02_GAN_CCM/notebooks/GAN_CCM_Paper2_Final_MultiSeed_EXECUTED.ipynb) |
| Contribution 3, 50-epoch study | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DDUma7/Medical-Image-Encryption-IoMT/blob/main/03_Hybrid_Framework/notebooks/Paper3_Extended_Ablation_50Epoch_EXECUTED.ipynb) |
| Contribution 3, AB03 correction | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DDUma7/Medical-Image-Encryption-IoMT/blob/main/03_Hybrid_Framework/notebooks/Paper3_AB03_Correction.ipynb) |

In Colab, choose *Runtime → Change runtime type → GPU*, then *Run all*. The notebooks are self-contained:

- The Contribution 3 notebook writes its own source package from an embedded archive.
- The Contribution 3 notebook mounts Google Drive and writes results to `MyDrive/Paper3_Extended_Ablation_50Epoch/`.
- The Contribution 2 notebook mounts Google Drive and writes results to `MyDrive/GAN_CCM_Paper2/`.
- The Contribution 1 notebook writes to the Colab working directory.

## Summary of verified experimental findings

Every value below is copied from the result files in this repository.

**Contribution 1** (3 datasets × 3 seeds × 500 test images = 45,000 evaluations), from `01_CNN_DWT/results/`:

- All 45,000 test images were recovered exactly.
- The trained DWT–CNN predicted the images with a PSNR of 34.72 dB (OCTMNIST), 29.59 dB (OrganAMNIST) and 46.35 dB (TissueMNIST) before residual correction.
- The serialized payload was 10,240 bytes per image.

**Contribution 2** (3 datasets × 3 seeds, full official test sets), from `02_GAN_CCM/results/tables/T_main_results_mean_sd.csv`:

- The proposed configuration M04 reconstructed images with a PSNR of 28.45 ± 0.72 dB (BreastMNIST), 27.22 ± 0.03 dB (PneumoniaMNIST) and 24.53 ± 1.39 dB (DermaMNIST); reconstruction is lossy.
- M04 reached an NPCR of 99.57% on BreastMNIST, but 93.56% and 93.25% on PneumoniaMNIST and DermaMNIST, because a one-pixel change altered the quantized code in only about 94% of pairs on those datasets.
- The chaotic stage alone (M05) is exactly invertible and reached an NPCR of 99.49–99.55%.

**Contribution 3** (6 datasets × 100 test images), from `03_Hybrid_Framework/results/`:

- AB09 and AB10 recovered all 600 test images exactly.
- The AB10 ciphertext had an information entropy of 7.90–7.97 bits, an NPCR of 99.58–99.61% and a UACI of 33.35–33.54%.
- The protected package was 19.4–52.3% smaller than raw AES-GCM storage.
- Conventional lossless codecs (JPEG XL, MED) produced smaller packages than the proposed framework on every dataset.
- The adversarial term changed package size by less than 0.7%.
- The CCM stage added no differential sensitivity beyond AES-256-GCM.
- AB07 (autoencoder only) failed to train on TissueMNIST.
- AB03 values are the corrected (clipped) re-evaluation.

The ciphertext statistics (entropy, correlation, NPCR, UACI) describe the ciphertext; they are not proofs of security. Confidentiality and integrity in Contribution 3 rest on AES-256-GCM with a secret key and unique nonces.

## Reproducibility

See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md). In brief:

- All runs use fixed seeds. Contribution 1 uses seeds 42, 123 and 2026; Contribution 2 uses 42, 43 and 44; Contribution 3 uses seed 42.
- Subset sizes and image resolutions are fixed (64 × 64), and package versions are recorded.
- Training on a GPU is not bit-for-bit reproducible across devices. Re-runs should match the reported values closely but not necessarily exactly.
- In Contribution 3, exact recovery does not depend on the device, because the decoder runs in fixed-point integer arithmetic.

## Scientific limitations

- **Lossy reconstruction in Contribution 2.** The GAN–CCM pipeline does not recover images exactly; only its chaotic stage is invertible.
- **Reduced data.** The evaluations use 64 × 64 8-bit MedMNIST images (seeded subsets in Contributions 1 and 3), not full-resolution clinical DICOM images or metadata. Exactness is shown for the evaluated arrays only.
- **Single seed in Contribution 3.** Contribution 3 used a single seed and 100 test images per dataset. Its models had not converged after 50 epochs.
- **Cloud evaluation only.** Timings were measured on Google Colab GPUs (T4 for Contributions 1 and 2, L4 for Contribution 3). Deployment on IoMT devices and clinical suitability were not evaluated.
- **Experimental ciphers in Contributions 1 and 2.** The chaotic ciphers are experimental and have not been analysed cryptographically. Contribution 2 uses a fixed, public demonstration key.
- **Key management out of scope.** Contribution 3 uses a standard AEAD, but key management, nonce persistence across devices and replay protection are outside the scope of the study.

## Citation

Citation metadata for this software is in [`CITATION.cff`](CITATION.cff). The associated articles are not yet published, and their references will be added once publication details are available.

## Licence

No licence has been chosen yet. Until a licence file is added, the authors retain all rights.
