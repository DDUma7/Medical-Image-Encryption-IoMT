# Experimental Configurations

## Contribution 1 — CNN–DWT (10 variants, 3 datasets × 3 seeds × 500 test images)

| Variant (`variant` column) | Transform | Predictor | Cipher | Purpose |
|---|---|---|---|---|
| `trained_dwt_cnn` | Integer Haar | Trained CNN (wavelet input) | V2 | **Proposed** |
| `spatial_cnn` | 2 × 2 polyphase | Trained CNN (spatial input) | V2 | Wavelet vs spatial input |
| `untrained_dwt_cnn` | Integer Haar | CNN with seeded random weights | V2 | Effect of training |
| `deterministic_dwt` | Integer Haar | Constant per sub-band (training-set median) | V2 | Non-learned predictor |
| `dwt_neighbor_predictor` | Integer Haar + horizontal differences | none | V2 | Simple causal predictor |
| `dwt_chaos` | Integer Haar | none | V2 | DWT + chaos only |
| `chaos_only` | none (raw pixels) | none | V2 | Cipher only |
| `legacy_diffusion` | Integer Haar | Trained CNN | V1 | Earlier cipher (control) |
| `shake_reference` | none | none | SHAKE-256 XOR | Reference stream |
| `aes_gcm_reference` | none | none | AES-256-GCM | Standard AEAD reference |

## Contribution 2 — GAN–CCM (7 configurations, 3 datasets × 3 seeds, full official test sets)

| ID | Generators | Chaotic stage | Purpose |
|---|---|---|---|
| M01 | G_E/G_D trained with adversarial loss | none (G_E → 8-bit quantizer) | Generator only |
| M02 | same | Logistic diffusion only | Effect of diffusion |
| M03 | same | Cat Map only | Effect of permutation |
| **M04** | same | **3 × [Logistic diffusion → Cat Map]** | **Proposed** |
| M05 | none | 3 × [diffusion → Cat Map] on the plain image | Chaos only, exactly invertible |
| M06 | trained **without** adversarial loss | as M04 | Effect of the adversarial loss |
| M07 | trained without adversarial loss | none | M01 without adversarial loss |

**Shared settings.** 64 × 64 inputs; 50 epochs; batch 32; Adam lr 2e-4, betas (0.5, 0.999); loss 20 × L1 + 5 × (1 − SSIM) + 0.1 × BCE adversarial after 20 warm-up epochs (configuration H4); AMP; BatchNorm recalibration on 512 images; checkpoint at best validation PSNR. Chaos key: μ = 3.99, x0 = 0.3141592653589793, 14 digits, 1,000 transient iterations, S = 97, Cat Map a = 5, b = 7, 12 iterations, 3 rounds (fixed, non-secret demonstration key).

**Analyses.** NPCR/UACI over 200 one-pixel-change pairs; entropy and adjacent-pixel correlation; weight sensitivity (levels 0, 1e-4, 1e-3, 1e-2, 1e-1; perturbation seeds 1001–1003); key sensitivity (Δx0 = 1e-10); cross-seed decoders; stage trace; stage-wise timing (batch 256, 10 repeats); downstream SmallCNN classifier (40 epochs, seed 2026); paired seed statistics (t-interval, Holm) and per-image Wilcoxon M04 vs M06. Source: `02_GAN_CCM/configs/config.json`.

## Contribution 3 — Hybrid framework

### Component-wise configurations (all six datasets, 100 test images each)

| ID | Configuration | Training | Output evaluated |
|---|---|---|---|
| AB01 | CNN only (spatial CNN transform + CNN inverse) | 50 epochs | representation |
| AB02 | DWT only (integer Haar) | none | representation (exact) |
| AB03 | CNN + DWT (AB01 network on Haar sub-bands) | 50 epochs; **re-evaluated with clipping** | representation |
| AB04 | GAN only (AB01 network against a noise discriminator) | 50 epochs (10 warm-up + 40 adversarial) | representation |
| AB05 | CCM only (pixel cat map, p, q, k = 5, 7, 12) | none | representation (exact) |
| AB06 | GAN + CCM | none, same weights as AB04 | representation |
| AB07 | Autoencoder only (spatial convolutional AE, 8 × 8 × 8 8-bit latent) | 50 epochs (failed on TissueMNIST) | representation |
| AB08 | AES-256-GCM only | none | ciphertext |
| AB09 | Integrated framework without AES (CCM-permuted coded plaintext) | same model as AB10 | coded plaintext |
| AB10 | Complete hybrid framework (+ AES-256-GCM) | 50 epochs (12 / 17 / 21) | ciphertext |

### Controlled component removal (inside the exactly recoverable framework)

| ID | Rate term | Adversarial term | Domain | Datasets |
|---|---|---|---|---|
| A1 | no | no | wavelet | all six |
| A2 | yes | no | wavelet | all six |
| A3 | yes | yes | wavelet | all six (the AB10 model) |
| A4 | no | yes | wavelet | all six |
| A7 | yes | yes | spatial | all six |
| HB05 | yes | yes | wavelet, LL-conditioned (architecture B) | OCTMNIST |

### Chaotic-stage variants and codecs

- **Chaotic-stage variants** (`results/ablation_results/*/seed42/chaos_ablation.csv`):
  - CH0: AES-GCM only.
  - CH1: byte CCM + AES-GCM (proposed).
  - CH2: Logistic diffusion + CCM + AES-GCM.
  - Each is measured with fresh nonces and with a diagnostic fixed nonce.
- **Conventional lossless codecs**, each sealed in the same 42-byte AES-GCM container (`results/per_image_metrics/*/baselines/`): zlib (level 9), PNG (level 9), integer DWT + entropy coding, JPEG 2000 (reversible), WebP (lossless), JPEG-LS, JPEG XL (lossless, effort 9), and MED prediction + entropy coding. Raw pixels + AES-GCM are the reference.

## Primary metrics

| Metric | What it measures | Applied to |
|---|---|---|
| PSNR, SSIM | Reconstruction fidelity | Decoded image vs original (∞ / 1 when exact) |
| Horizontal, vertical and diagonal CC | Adjacent-element correlation | Representation or ciphertext |
| Information entropy | Byte/value entropy | Representation or ciphertext |
| NPCR, UACI | Change after a one-pixel modification of the plain image | Representation or ciphertext |

Supporting records: package bytes, exact-image count, encryption and decryption time, parameter counts, authentication and nonce tests.
