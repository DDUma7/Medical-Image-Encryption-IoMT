# Implementation Verification

This page records how each included implementation was identified, what was checked, and what was not checked. It was prepared on 13 December 2026 and updated the same day after the C2 implementation and the C1 run archive were supplied.

## 1. Version identification

| Contribution | Authoritative version | Evidence |
|---|---|---|
| C1 CNN–DWT | `CNN_DWT_Medical_Encryption_v4_Full_Research.ipynb` (V4, `MODE="full"`) with its run archive `cnn_dwt_v4_full.zip` | The summary reproduces the values of the CNN–DWT manuscript: prediction PSNR 34.72 / 29.59 / 46.35 dB, zlib sizes 4,735 / 5,324 / 2,873 B, 15,084 parameters, seeds 42/123/2026, 10,000/2,000/500 images. The archive's `config.json` records `mode: full`, 30 epochs, a Tesla T4. The last notebook cell has no stored output in the notebook copy, but its output files are in the archive. |
| C2 GAN–CCM | `GAN_CCM_Paper2_Final_MultiSeed.ipynb` (version `P2-final-multiseed-1.0`, `RUN_MODE=final`) with its archive `P2MS-81bdb5814b59` | `config.json` records `run_mode: final`, 50 epochs, seeds 42/43/44, configuration H4. All 18 generator runs completed 50 epochs (`logs/run_log.txt`), and every checkpoint reloaded (`logs/verification_runs.csv`). The archive's `previous_results/` holds the superseded single-seed v2.3 results, kept as documentation only. |
| C3 Hybrid | `Paper3_Extended_Ablation_50Epoch` executed notebook, plus the AB03 correction | All 55 trained runs report `epochs_completed = 50` (`training_records/`). The run started from fresh seeded initializations; the earlier FAST checkpoints were only listed and were not continued (notebook cell 5). The result archive is the post-correction archive. |

## 2. Source code of Contribution 3

The package embedded in the executed 50-epoch notebook was compared file by file with the package embedded in the AB03 correction notebook. They differ in exactly two places:

```diff
# p3/ablation.py (AB03 evaluation)
-            rm = evaluate.recon_metrics(im, np.asarray(Y, np.uint8))
+            rm = evaluate.recon_metrics(im, np.clip(np.asarray(Y, np.int64), 0, 255).astype(np.uint8))  # clip, never wrap
# tests/test_ablation.py
+ test_reconstruction_is_clipped_not_wrapped
```

`src/p3/` is the corrected package with no further changes. No architecture, training parameter, encryption operation or metric definition was changed.

## 3. Tests actually run for this package

| Suite | Environment | Result |
|---|---|---|
| `03_Hybrid_Framework/tests` (64 tests: foundation, networks, ablation, baselines, integration) | Linux, CPU, Python 3, PyTorch 2.15.0, medmnist 3.0.2 | **64 passed** |
| `01_CNN_DWT/tests` (3 tests that execute code cells 1–5 of the original notebook) | same | **3 passed** |
| `02_GAN_CCM/tests` (1 test: runs the whole original notebook with `P2_RUN_MODE=smoke` — synthetic data, 2 epochs, 2 seeds) | Linux, CPU, Python 3, PyTorch 2.15.0, nbclient | **1 passed** (about 95 s) |

**Not re-run:**

- the full GPU training of any contribution (the C2 smoke test runs the training code for 2 epochs on synthetic data; it does not reproduce the reported numbers);
- the dataset-download cells (the C2 smoke mode replaces them with synthetic data);
- the AB03 correction notebook.

The original 50-epoch run executed its own unit tests before training; its log is in `03_Hybrid_Framework/logs/unit_tests.txt`.

## 4. Results versus the manuscripts

- **C3.** The macro averages computed from `results/tables/ablation_primary_all.csv` match the consolidated component-wise table of the hybrid-framework manuscript, including the corrected AB03 (38.87 dB, SSIM 0.9754). Package sizes in `controlled_removal_and_codecs.csv` match the codec table. One known difference: the TissueMNIST package mean is 1,972.00 B from per-image records and 1,971.96 B from the separate composition summary. The manuscript reports both, with a note.
- **C1.** `results/summary.csv` is the run's own file. Its values match the manuscript wherever both report the same quantity. Recomputing the means from `per_image.csv.gz` reproduces `summary.csv` (largest relative difference 2e-16), and recomputing the standard deviation of `per_seed.csv` reproduces `between_seed_std.csv` (largest difference 1e-14). All 45,000 per-image records are exact reconstructions.
- **C2.** `results/tables/T_main_results_mean_sd.csv` matches the Paper 2 final manuscript: M04 PSNR 28.45 / 27.22 / 24.53 dB and NPCR 99.57 / 93.56 / 93.25 % on BreastMNIST / PneumoniaMNIST / DermaMNIST, and 778,945 parameters per grayscale generator. The run itself recomputed M04 PSNR from a saved checkpoint (BreastMNIST, seed 42) and obtained the stored value, 27.8406 dB.

## 5. Privacy and security review

- No authentication tokens, API keys, passwords or e-mail addresses were found by pattern search.
- No AES keys or nonce-state files are included.
  - The C3 run writes its key to `keys/`, which is ignored by `.gitignore`.
  - C1 uses non-secret demonstration keys derived from seeds.
  - C2 uses one fixed, non-secret chaos key written in its configuration (demonstration only).
  - `p3/aead.py` contains public NIST AES-GCM known-answer vectors only.
- Paths: the notebooks and the run logs contain the generic Colab mount path `/content/drive/MyDrive/...`, which contains no user name. No personal paths were found.
- Medical data: no raw datasets are included. `03_Hybrid_Framework/results/visual/*.npz` (two MedMNIST test images per configuration) and `02_GAN_CCM/results/images/` (a few test images through each stage) are small derivatives of public, de-identified MedMNIST test sets (see `DATASETS.md`). `01_CNN_DWT/results/indices_and_constants/` holds subset indices and scalar constants only.
- Notebook metadata contains no user or account information (`provenance` is empty).

## 6. File sizes

The largest file is `01_CNN_DWT/results/per_image.csv.gz` (about 5.0 MB) and the whole package is about 58 MB, so Git LFS is not required (GitHub blocks files above 100 MB and warns above 50 MB). The two large C1 CSVs are stored gzip-compressed; decompressing them gives the original files byte for byte. Trained weights (`*.pt`) are excluded. If they are approved for distribution later, publish them as a GitHub Release asset or a Zenodo record rather than committing them.
