# Datasets

All implementations use public **MedMNIST** datasets at **64 × 64** resolution. The 64 × 64 versions are part of the MedMNIST+ release on Zenodo (record 10519652, version 3.0). They are accessed through the official `medmnist` Python package, **version 3.0.2**, as recorded by all three executed notebooks. The datasets are not redistributed in this repository.

- Project page: <https://medmnist.com/>
- Official data distribution: Zenodo (<https://zenodo.org/records/10519652>)
- Code: <https://github.com/MedMNIST/MedMNIST>

**Licence.** The MedMNIST Zenodo record states that the dataset is licensed under Creative Commons Attribution 4.0 (CC BY 4.0). It also asks users to cite the source datasets of each subset. Check the source-dataset terms for each subset before any redistribution. MedMNIST is **not intended for clinical use**.

**Citation for MedMNIST v2.** J. Yang, R. Shi, D. Wei, Z. Liu, L. Zhao, B. Ke, H. Pfister and B. Ni, "MedMNIST v2 — A large-scale lightweight benchmark for 2D and 3D biomedical image classification," *Scientific Data* 10, 41 (2023). Please also cite the source dataset of each subset, as listed on the MedMNIST website.

## Download

```python
import medmnist
from medmnist import OCTMNIST
ds = OCTMNIST(split="train", size=64, root="data/medmnist", download=True)
```

- **Contribution 1** downloads the three datasets in code cells 6–7 of its notebook into `/root/.medmnist`.
- **Contribution 2** downloads BreastMNIST, PneumoniaMNIST and DermaMNIST through `medmnist` in its data-loading cell into `/content/medmnist_data` on Colab or `./medmnist_data` elsewhere.
- **Contribution 3** downloads through `p3/data.py::load_dataset`. That function verifies every split against `medmnist.INFO` (count, shape, dtype, value range) and writes the SHA-256 hash of each split to `03_Hybrid_Framework/results/dataset_manifest.csv`.

## Official splits at 64 × 64

These counts were verified by the Contribution 3 run (`dataset_manifest.csv`).

| Dataset | Modality | Channels | Train | Validation | Test | Used by |
|---|---|---|---|---|---|---|
| OCTMNIST | Retinal optical coherence tomography | 1 | 97,477 | 10,832 | 1,000 | C1, C3 |
| OrganAMNIST | Abdominal CT (axial) | 1 | 34,561 | 6,491 | 17,778 | C1, C3 |
| TissueMNIST | Kidney cortex microscopy | 1 | 165,466 | 23,640 | 47,280 | C1, C3 |
| BreastMNIST | Breast ultrasound | 1 | 546 | 78 | 156 | C2, C3 |
| PneumoniaMNIST | Paediatric chest X-ray | 1 | 4,708 | 524 | 624 | C2, C3 |
| DermaMNIST | Dermatoscopy | 3 (RGB) | 7,007 | 1,003 | 2,005 | C2, C3 |

## Subsets used (not the complete splits)

| Contribution | Train | Validation | Test | Sampling |
|---|---|---|---|---|
| C1 (CNN–DWT) | 10,000 per training seed | 2,000 | 500 | `default_rng(seed).choice(..., replace=False)`. Validation and test use seed 42 and are shared by the three training seeds (42, 123, 2026); training uses the training seed. |
| C2 (GAN–CCM) | full official split | full official split | full official split | No subsetting (`results/tables/dataset_summary.csv`); 200 one-pixel-change pairs for NPCR/UACI are drawn with seed 42. |
| C3 (Hybrid) | ≤ 5,000 | ≤ 500 | 100 | `p3.data.subset(n, limit, 42 + offset)` with offset 0 for train, 1 for validation and 2 for test. BreastMNIST uses all 546 / 78 training and validation images, and PneumoniaMNIST uses all 4,708 training images. |

The exact Contribution 3 subset sizes are in `03_Hybrid_Framework/results/subset_sizes.csv`.

## Data in this repository

- `02_GAN_CCM/results/images/` contains 64 × 64 PNGs of a few MedMNIST test images and their encrypted and decrypted versions at each stage (written by the C2 run).
- `03_Hybrid_Framework/results/visual/<dataset>/<config>.npz` contains a few original and reconstructed test images per configuration. These arrays are used to draw the reconstruction figures. They are small derivatives of the public MedMNIST test sets and contain no patient metadata. 

Both are small derivatives of public, de-identified test sets. Remove them before publishing if redistribution of MedMNIST-derived images is not desired; the figures already show the same images.
