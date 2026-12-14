"""Training with matched phase schedules, resume support and selection by real coded bytes.

Schedule (Phase 6 §14): warm-up (prediction loss) -> rate phase -> adversarial phase.
The 2x2 factorial keeps the epoch budget identical; only the loss terms differ:
  A1: pred | pred      | pred          A2: pred | pred+rate | pred+rate
  A3: pred | pred+rate | pred+rate+adv A4: pred | pred      | pred+adv
Correction: checkpoints are selected by mean REAL coded bytes on validation images, and
only among evaluations in the final phase. Selecting across all epochs could return a
pre-adversarial checkpoint for a GAN arm and silently turn A3 into A2.
"""
from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from . import dwt
from .codec import Artifact, LearnedCodec, Packager
from .config import Config
from .env import seed_everything
from .fixedpoint import IntDecoder
from .models import Discriminator, WaveletAEGAN, lsgan_d_loss, lsgan_g_loss, n_params
from .rate import LatentPrior, ResidualPrior, band_types, normalize, residual_ste


def spatial_polyphase_torch(x):
    N, C, H, W = x.shape
    return x.to(torch.int32).reshape(N, C, H // 2, 2, W // 2, 2).permute(0, 1, 3, 5, 2, 4).reshape(N, 4 * C, H // 2, W // 2)


class Batcher:
    """Builds training tensors for A or B from uint8 images on the device."""

    def __init__(self, cfg: Config):
        self.cfg, self.C = cfg, cfg.channels
        if cfg.arch == "A":
            self.types = band_types(self.C, cfg.domain)
        else:
            self.types = band_types(self.C, bands=(1, 2, 3))
            self.enc_types = band_types(self.C, bands=(1, 2, 3)) + [0] * self.C

    def __call__(self, imgs):
        C = self.C
        W = dwt.haar2d_torch(imgs) if self.cfg.domain == "wavelet" else spatial_polyphase_torch(imgs)
        if self.cfg.arch == "A":
            X = normalize(W, self.types)
            return X, X, None, W
        Wb = W.reshape(W.shape[0], C, 4, *W.shape[-2:])
        LL = Wb[:, :, 0]
        D = Wb[:, :, 1:].reshape(W.shape[0], 3 * C, *W.shape[-2:])
        X_enc = normalize(torch.cat([D, LL], 1), self.enc_types)
        ctx = normalize(LL, [0] * C)
        return X_enc, normalize(D, self.types), ctx, D


class Trainer:
    def __init__(self, cfg: Config, data: dict, out_dir, device=None, log=print):
        self.cfg, self.log = cfg, log
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        cfg.save(self.out / "config.json")
        seed_everything(cfg.seed)
        C = cfg.channels
        self.train_x = torch.from_numpy(data["train"][0]).to(self.device)
        self.val_x = data["val"][0]
        self.batcher = Batcher(cfg)
        self.G = WaveletAEGAN(C, cfg.arch, cfg.enc_channels, cfg.dec_channels, cfg.latent_channels,
                              cfg.latent_down, cfg.use_latent).to(self.device)
        n_out = self.G.out_ch
        d_in = n_out + (C if cfg.arch == "B" else 0)
        self.D = Discriminator(d_in).to(self.device)
        self.zprior = LatentPrior(cfg.latent_channels).to(self.device)
        self.rprior = ResidualPrior(n_out).to(self.device)
        self.opt_g = torch.optim.Adam(list(self.G.parameters()) + list(self.zprior.parameters()) +
                                      list(self.rprior.parameters()), lr=cfg.lr_g)
        self.opt_d = torch.optim.Adam(self.D.parameters(), lr=cfg.lr_d, betas=(0.5, 0.999))
        self.epoch, self.history, self.best = 0, [], {"bytes": math.inf, "epoch": None}
        self.params = {"generator": n_params(self.G), "encoder": n_params(self.G.encoder) if self.G.encoder else 0,
                       "decoder": n_params(self.G.decoder), "discriminator": n_params(self.D),
                       "latent_prior": n_params(self.zprior), "residual_prior": n_params(self.rprior)}
        self._resume()

    # ------------------------------------------------------------ schedule
    def phase(self, e):
        c = self.cfg
        if e < c.warmup_epochs:
            return 0
        if e < c.warmup_epochs + c.rate_epochs:
            return 1
        if e < c.warmup_epochs + c.rate_epochs + c.adv_epochs:
            return 2
        return 3                                     # optional QAT epochs

    def flags(self, e):
        p = self.phase(e)
        rate = self.cfg.use_rate and p >= 1
        adv = self.cfg.use_gan and p >= 2
        return rate, adv

    # ------------------------------------------------------------ checkpoints
    def _state(self):
        return {"epoch": self.epoch, "G": self.G.state_dict(), "D": self.D.state_dict(),
                "zprior": self.zprior.state_dict(), "rprior": self.rprior.state_dict(),
                "opt_g": self.opt_g.state_dict(), "opt_d": self.opt_d.state_dict(),
                "history": self.history, "best": self.best,
                "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state()}}

    def _save(self, name):
        tmp = self.out / f"{name}.tmp"
        torch.save(self._state(), tmp)
        tmp.replace(self.out / f"{name}.pt")

    def _resume(self):
        p = self.out / "latest.pt"
        if not p.exists():
            return
        s = torch.load(p, map_location=self.device, weights_only=False)
        self.G.load_state_dict(s["G"])
        self.D.load_state_dict(s["D"])
        self.zprior.load_state_dict(s["zprior"])
        self.rprior.load_state_dict(s["rprior"])
        self.opt_g.load_state_dict(s["opt_g"])
        self.opt_d.load_state_dict(s["opt_d"])
        self.epoch, self.history, self.best = s["epoch"], s["history"], s["best"]
        # map_location moves every tensor to self.device, but the CPU generator state must stay a CPU ByteTensor
        torch.set_rng_state(s["rng"]["torch"].cpu().to(torch.uint8))
        np.random.set_state(s["rng"]["numpy"])
        self.log(f"resumed {self.out.name} at epoch {self.epoch}")

    # ------------------------------------------------------------ one epoch
    def _losses(self, imgs, rate_on, adv_on):
        X_enc, X_tgt, ctx, Wt = self.batcher(imgs)
        X_hat, z = self.G(X_enc, ctx)
        pred = (X_hat - X_tgt).abs().mean()
        C = self.cfg.channels
        n_samples = imgs.shape[0] * C * imgs.shape[2] * imgs.shape[3]
        bits_z = self.zprior.bits(z) if z is not None else torch.zeros((), device=self.device)
        r = residual_ste(Wt, X_hat, self.batcher.types)
        bits_r = self.rprior.bits(r)
        bps = (bits_z + bits_r) / n_samples
        loss = self.cfg.lambda_pred * pred + (bps if rate_on else 0.0)
        return loss, pred, bps, X_tgt, X_hat, ctx

    def train_epoch(self):
        cfg, e = self.cfg, self.epoch
        rate_on, adv_on = self.flags(e)
        self.G.train()
        N = len(self.train_x)
        g = torch.Generator(device="cpu").manual_seed(cfg.seed * 1000 + e)
        order = torch.randperm(N, generator=g)
        if cfg.max_train_per_epoch and cfg.max_train_per_epoch < N:
            order = order[: cfg.max_train_per_epoch]
        sums = {"loss": 0.0, "pred": 0.0, "bps_est": 0.0, "adv": 0.0, "d_loss": 0.0}
        nb = 0
        for i in range(0, len(order), cfg.batch):
            imgs = self.train_x[order[i:i + cfg.batch].to(self.device)]
            loss, pred, bps, X_tgt, X_hat, ctx = self._losses(imgs, rate_on, adv_on)
            adv = torch.zeros(())
            if adv_on:
                real = X_tgt if ctx is None else torch.cat([X_tgt, ctx], 1)
                fake = X_hat if ctx is None else torch.cat([X_hat, ctx], 1)
                # 1) discriminator step on the detached prediction
                d_loss = lsgan_d_loss(self.D(real), self.D(fake.detach()))
                self.opt_d.zero_grad(set_to_none=True)
                d_loss.backward()
                self.opt_d.step()
                sums["d_loss"] += float(d_loss.detach())
                # 2) generator adversarial term through the UPDATED discriminator
                adv = lsgan_g_loss(self.D(fake))
                loss = loss + self.cfg.lambda_adv * adv
            self.opt_g.zero_grad(set_to_none=True)
            loss.backward()
            self.opt_g.step()
            sums["loss"] += float(loss.detach()); sums["pred"] += float(pred.detach())
            sums["bps_est"] += float(bps.detach()); sums["adv"] += float(adv.detach())
            nb += 1
        return {k: v / max(nb, 1) for k, v in sums.items()}

    @torch.no_grad()
    def val_losses(self, n=2048):
        self.G.eval()
        x = torch.from_numpy(self.val_x[:n]).to(self.device)
        out = {"val_pred": 0.0, "val_bps_est": 0.0}
        nb = 0
        for i in range(0, len(x), 256):
            _, pred, bps, *_ = self._losses(x[i:i + 256], True, False)
            out["val_pred"] += float(pred); out["val_bps_est"] += float(bps)
            nb += 1
        return {k: v / nb for k, v in out.items()}

    # ------------------------------------------------------------ freezing and byte measurement
    def freeze(self, n_calib=None):
        cfg, C = self.cfg, self.cfg.channels
        self.G.eval()
        n_calib = n_calib or cfg.calib_images
        idx = torch.randperm(len(self.train_x), generator=torch.Generator().manual_seed(7))[:n_calib]
        calib = []
        with torch.no_grad():
            for i in range(0, len(idx), 128):
                X_enc, _, ctx, _ = self.batcher(self.train_x[idx[i:i + 128].to(self.device)])
                z_in = None
                if self.G.encoder is not None:
                    from .models import quantize_latent
                    _, z_in = quantize_latent(self.G.encoder(X_enc))
                calib.append((None if z_in is None else z_in.cpu(), None if ctx is None else ctx.cpu()))
        dec_cpu = self.G.decoder.to("cpu")
        idec = IntDecoder.from_float(dec_cpu, calib, self.batcher.types, cfg.weight_bits, cfg.act_bits)
        self.G.decoder.to(self.device)
        enc = None
        if self.G.encoder is not None:
            import copy
            enc = copy.deepcopy(self.G.encoder).to("cpu").eval()
        zshape = None
        if self.G.encoder is not None:
            h = 32 // (2 ** cfg.latent_down)
            zshape = (cfg.latent_channels, h, h)
        tables = self.zprior.freq_tables() if self.G.encoder is not None else None
        return Artifact(cfg.arch, C, cfg.domain, zshape, idec, tables, self.batcher.types, enc,
                        {"run_id": cfg.run_id(), "epoch": self.epoch})

    def measure_bytes(self, art, n=None, verify=8):
        n = n or self.cfg.val_bytes_subset
        codec = LearnedCodec(art)
        sizes, exact = [], 0
        for i, img in enumerate(self.val_x[:n]):
            pt, info = codec.encode(img)
            sizes.append(len(pt))
            if i < verify:
                exact += int(np.array_equal(codec.decode(pt), img))
        from .aead import OVERHEAD
        return {"val_coded_bytes": float(np.mean(sizes)) + OVERHEAD, "val_exact_checked": exact,
                "val_exact_of": min(verify, n)}

    # ------------------------------------------------------------ main loop
    def fit(self):
        cfg = self.cfg
        t_start = time.time()
        times = []
        while self.epoch < cfg.epochs:
            t0 = time.time()
            tr = self.train_epoch()
            self.epoch += 1
            row = {"epoch": self.epoch, "phase": self.phase(self.epoch - 1),
                   "rate_on": self.flags(self.epoch - 1)[0], "adv_on": self.flags(self.epoch - 1)[1], **tr,
                   **self.val_losses()}
            final_phase = self.phase(self.epoch - 1) == self.phase(cfg.epochs - 1)
            if self.epoch % cfg.eval_every == 0 or self.epoch == cfg.epochs or \
                    self.phase(self.epoch) != self.phase(self.epoch - 1):
                art = self.freeze()
                m = self.measure_bytes(art)
                row.update(m)
                if m["val_exact_checked"] != m["val_exact_of"]:
                    raise RuntimeError("exactness failure during validation: investigate before continuing")
                if final_phase and m["val_coded_bytes"] < self.best["bytes"]:
                    self.best = {"bytes": m["val_coded_bytes"], "epoch": self.epoch}
                    self._save("best")
                    art.save(self.out / "artifact_best.pt")
            times.append(time.time() - t0)
            row["epoch_s"] = times[-1]
            self.history.append(row)
            self._save("latest")
            self._write_history()
            eta = np.mean(times[-5:]) * (cfg.epochs - self.epoch)
            self.log(f"[{cfg.run_id()}] ep {self.epoch}/{cfg.epochs} ph{row['phase']} "
                     f"pred {tr['pred']:.4f} bps~{tr['bps_est']:.3f} "
                     + (f"val_bytes {row.get('val_coded_bytes', float('nan')):.1f} " if 'val_coded_bytes' in row else "")
                     + f"| {times[-1]:.1f}s, ETA {eta/60:.1f} min")
        (self.out / "train_summary.json").write_text(json.dumps(
            {"params": self.params, "best": self.best, "train_seconds": time.time() - t_start,
             "epochs": cfg.epochs}, indent=2, default=float))
        return self.best

    def _write_history(self):
        keys = sorted({k for r in self.history for k in r})
        with open(self.out / "training_history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows(self.history)

    def load_best(self):
        p = self.out / "best.pt"
        if p.exists():
            s = torch.load(p, map_location=self.device, weights_only=False)
            self.G.load_state_dict(s["G"])
            self.zprior.load_state_dict(s["zprior"])
        return self
