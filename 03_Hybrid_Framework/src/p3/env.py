"""Environment logging, seeding and project directories (Google Drive aware)."""
from __future__ import annotations

import json
import os
import platform
import random
import sys
from pathlib import Path

import numpy as np


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def project_dirs(root: str | Path):
    root = Path(root)
    sub = ["configs", "checkpoints/architecture_A", "checkpoints/architecture_B", "models",
           "results/per_image_metrics", "results/seed_summary", "results/ablation_results",
           "results/security_tests", "figures", "logs", "keys", "manuscript"]
    for s in sub:
        (root / s).mkdir(parents=True, exist_ok=True)
    return root


def environment_info():
    info = {"python": sys.version.split()[0], "platform": platform.platform(),
            "processor": platform.processor() or platform.machine()}
    from importlib import metadata
    dist = {"skimage": "scikit-image"}
    for mod in ("numpy", "torch", "medmnist", "cryptography", "constriction", "imagecodecs",
                "scipy", "pandas", "matplotlib", "skimage"):
        try:
            info[mod] = metadata.version(dist.get(mod, mod))
        except metadata.PackageNotFoundError:
            info[mod] = None
    try:
        import torch
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["cuda"] = torch.version.cuda
            info["cudnn"] = torch.backends.cudnn.version()
    except ImportError:
        pass
    try:
        info["cpu_count"] = os.cpu_count()
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    info["cpu_model"] = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return info


def save_environment(path):
    Path(path).write_text(json.dumps(environment_info(), indent=2))


def in_colab():
    return "google.colab" in sys.modules
