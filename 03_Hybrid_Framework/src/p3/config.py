"""Experiment configuration (one JSON per run)."""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict, dataclass, field

DATASETS = ["octmnist", "organamnist", "tissuemnist", "breastmnist", "pneumoniamnist", "dermamnist"]
CHANNELS = {"octmnist": 1, "organamnist": 1, "tissuemnist": 1, "breastmnist": 1,
            "pneumoniamnist": 1, "dermamnist": 3}
SEEDS = [42, 43, 44]


@dataclass
class Config:
    # identity
    name: str = "A3"
    arch: str = "A"                  # "A" | "B"
    dataset: str = "octmnist"
    seed: int = 42
    size: int = 64
    mode: str = "pilot"              # "pilot" | "full"
    domain: str = "wavelet"          # "wavelet" | "spatial" (ablation A7)
    # data
    pilot_train: int = 10000
    pilot_val: int = 2000
    val_bytes_subset: int = 512      # validation images coded with the real coder per evaluation
    max_train_per_epoch: int = 0     # 0 = all; otherwise a fresh random subset every epoch
    # network (Phase 6 defaults)
    enc_channels: tuple = (16, 32, 32)
    dec_channels: tuple = (32, 32, 16)
    latent_channels: int = 8
    latent_down: int = 2             # stride-2 layers: 1 -> 16x16, 2 -> 8x8, 3 -> 4x4
    use_latent: bool = True          # False only for Architecture B HB02
    # objective (A1..A4 set these)
    use_rate: bool = True
    use_gan: bool = True
    lambda_pred: float = 1.0
    lambda_adv: float = 0.01
    # schedule (epochs): warm-up (prediction only), rate phase, adversarial phase
    warmup_epochs: int = 20
    rate_epochs: int = 30
    adv_epochs: int = 30
    qat_epochs: int = 0              # optional fixed-point fine-tuning
    batch: int = 64
    lr_g: float = 1e-4
    lr_d: float = 1e-4
    eval_every: int = 5
    # fixed-point decoder
    weight_bits: int = 12
    act_bits: int = 16
    calib_images: int = 512
    # coding / crypto
    ccm: bool = True
    ccm_params: tuple = (1, 2, 3)    # p, q, k for 8x8 byte blocks (order 4, k=3 is non-identity)
    logistic: bool = False
    digest: bool = False             # optional 8-byte SHA-256 of image inside plaintext
    # statistics
    equivalence_margin_pct: float = 1.0   # TOST margin on total bytes, fixed before full runs

    @property
    def channels(self):
        return CHANNELS[self.dataset]

    @property
    def epochs(self):
        return self.warmup_epochs + self.rate_epochs + self.adv_epochs + self.qat_epochs

    def run_id(self):
        h = hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:8]
        return f"{self.arch}_{self.name}_{self.dataset}_s{self.seed}_{self.mode}_{h}"

    def to_dict(self):
        return asdict(self)

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @staticmethod
    def load(path):
        with open(path) as f:
            d = json.load(f)
        for k in ("enc_channels", "dec_channels", "ccm_params"):
            d[k] = tuple(d[k])
        return Config(**d)

    def replace(self, **kw):
        c = copy.deepcopy(self)
        for k, v in kw.items():
            if not hasattr(c, k):
                raise KeyError(k)
            setattr(c, k, v)
        return c


def factorial_configs(base: Config):
    """Matched 2x2 factorial A1..A4. Every arm trains warmup+rate+adv epochs in total;
    what changes is only which loss terms are on in the later phases."""
    return {
        "A1": base.replace(name="A1", use_rate=False, use_gan=False),
        "A2": base.replace(name="A2", use_rate=True, use_gan=False),
        "A3": base.replace(name="A3", use_rate=True, use_gan=True),
        "A4": base.replace(name="A4", use_rate=False, use_gan=True),
    }


def architecture_b_configs(base: Config):
    b = base.replace(arch="B")
    return {
        "HB02": b.replace(name="HB02", use_latent=False, use_rate=True, use_gan=False),
        "HB03": b.replace(name="HB03", use_latent=True, use_rate=False, use_gan=False),
        "HB04": b.replace(name="HB04", use_latent=True, use_rate=True, use_gan=False),
        "HB05": b.replace(name="HB05", use_latent=True, use_rate=True, use_gan=True),
    }


def pilot_schedule(cfg: Config, scale: float = 0.1):
    """Shortened schedule for pilot verification (same proportions)."""
    f = lambda e: max(1, int(round(e * scale)))
    return cfg.replace(warmup_epochs=f(cfg.warmup_epochs), rate_epochs=f(cfg.rate_epochs),
                       adv_epochs=f(cfg.adv_epochs), eval_every=max(1, int(round(cfg.eval_every * scale))))
