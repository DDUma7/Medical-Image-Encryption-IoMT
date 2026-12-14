"""MedMNIST loading and verification (native 64x64, official splits).

Returns uint8 arrays of shape (N, C, H, W). Verifies split sizes against medmnist.INFO,
image shape, dtype and value range, and records SHA-256 hashes in a manifest.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from .config import CHANNELS, DATASETS

EXPECTED = {  # verified against medmnist 3.0.2 INFO
    "octmnist": (97477, 10832, 1000), "organamnist": (34561, 6491, 17778),
    "tissuemnist": (165466, 23640, 47280), "breastmnist": (546, 78, 156),
    "pneumoniamnist": (4708, 524, 624), "dermamnist": (7007, 1003, 2005),
}


def load_split(flag: str, split: str, size: int = 64, root: str | Path = "~/.medmnist", download: bool = True):
    import medmnist
    root = Path(root).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    cls = getattr(medmnist, medmnist.INFO[flag]["python_class"])
    ds = cls(split=split, size=size, root=str(root), download=download)
    x = np.asarray(ds.imgs)
    if x.ndim == 3:
        x = x[:, None]
    else:
        x = x.transpose(0, 3, 1, 2)
    labels = np.asarray(ds.labels)
    return np.ascontiguousarray(x), labels


def verify(flag, split, x, size=64):
    idx = {"train": 0, "val": 1, "test": 2}[split]
    import medmnist
    info_n = medmnist.INFO[flag]["n_samples"][split]
    checks = {
        "count_matches_INFO": len(x) == info_n,
        "count_matches_expected": len(x) == EXPECTED[flag][idx],
        "dtype_uint8": x.dtype == np.uint8,
        "shape": tuple(x.shape[1:]) == (CHANNELS[flag], size, size),
    }
    if not all(checks.values()):
        raise AssertionError(f"{flag}/{split} failed verification: {checks}")
    return {"dataset": flag, "split": split, "n": len(x), "C": x.shape[1], "H": x.shape[2],
            "W": x.shape[3], "min": int(x.min()), "max": int(x.max()),
            "sha256": hashlib.sha256(x.tobytes()).hexdigest()}


def subset(n_total: int, n: int, seed: int):
    if n <= 0 or n >= n_total:
        return np.arange(n_total)
    return np.sort(np.random.default_rng(seed).choice(n_total, n, replace=False))


def load_dataset(flag, size=64, root="~/.medmnist", mode="pilot", pilot_train=10000, pilot_val=2000,
                 seed=42, download=True):
    """Train/val subsets in pilot mode use seed-dependent reproducible indices;
    the test split is always complete."""
    out, manifest = {}, []
    for split in ("train", "val", "test"):
        x, y = load_split(flag, split, size, root, download)
        manifest.append(verify(flag, split, x, size))
        if mode == "pilot" and split != "test":
            idx = subset(len(x), pilot_train if split == "train" else pilot_val, seed + (0 if split == "train" else 1))
            x, y = x[idx], y[idx]
            manifest[-1]["used"] = len(idx)
        else:
            manifest[-1]["used"] = len(x)
        out[split] = (x, y)
    return out, manifest


def synthetic_dataset(C=1, n_train=256, n_val=64, n_test=32, size=64, seed=0):
    """Smooth-field + texture + noise images for code verification only. Not research data."""
    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(seed)

    def make(n):
        f = gaussian_filter(rng.normal(0, 1, (n, C, size, size)), (0, 0, 3, 3))
        f = (f - f.min(axis=(1, 2, 3), keepdims=True)) / (np.ptp(f, axis=(1, 2, 3), keepdims=True) + 1e-9)
        tex = np.sin(np.linspace(0, 12, size))[None, None, :, None] * rng.uniform(0, 15, (n, 1, 1, 1))
        img = 30 + 180 * f + tex + rng.normal(0, 2.5, f.shape)
        return np.clip(np.round(img), 0, 255).astype(np.uint8)

    return {"train": (make(n_train), None), "val": (make(n_val), None), "test": (make(n_test), None)}
