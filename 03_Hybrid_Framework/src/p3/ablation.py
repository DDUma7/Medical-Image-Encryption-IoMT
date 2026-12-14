"""Extended component-wise ablation (AB01-AB10) with the six primary metrics.

Configurations (all on the same 100 seeded test images per dataset):
  AB01 CNN only        spatial full-resolution CNN transform T (C->16->16->C, stride 1, tanh), 8-bit
                       quantized representation, CNN inverse U (C->16->16->C, hardtanh). No DWT, no bottleneck.
  AB02 DWT only        reversible integer Haar DWT; no training. Exact by construction.
  AB03 CNN + DWT       the AB01 network applied to the normalized integer Haar sub-bands (4C x 32 x 32);
                       the inverse output is rounded/clipped to the band ranges and inverted by the integer DWT.
  AB04 GAN only        the AB01 network as encryption/decryption generators, trained with an LSGAN
                       discriminator that compares the 8-bit representation with uniform-noise images.
  AB05 CCM only        pixel-level generalized cat map, (p, q, k) = (5, 7, 12) on 64 x 64 (order 48 mod 64,
                       non-identity, 256 fixed positions). Exact permutation; no key space is claimed.
  AB06 GAN + CCM       the trained AB04 model (same weights) followed by the AB05 permutation of its representation.
  AB07 Autoencoder     spatial convolutional autoencoder with the same layer pattern as the framework
                       (encoder 16-32-32-8, 8 x 8 x 8 8-bit latent, decoder 32-32-32-16), one extra
                       stride/upsampling because the input is 64 x 64 instead of 32 x 32.
  AB08 AES-256-GCM     raw image bytes sealed in the common container.
  AB09 framework - AES the trained integrated model (A3 objective, 50 epochs): CNN/DWT/AE/GAN prediction,
                       integer residual, joint entropy coding, byte CCM; representation = permuted plaintext P'.
  AB10 framework       AB09 sealed with AES-256-GCM; representation = ciphertext body.

Representations are NOT ciphertext unless AES-GCM is applied (AB08, AB10). Statistics:
  * image-shaped representations (AB01, AB03-AB06): adjacent pairs inside each channel map; AB02/AB03
    use the 2 x 2 sub-band mosaic (64 x 64 per image channel); AB02 maps detail coefficients to 8 bits
    by clip(d + 128, 0, 255) for statistics only (the stored coefficients are not clipped);
  * AB07 latent: the 8 channel maps tiled 2 x 4 into a 16 x 32 mosaic;
  * byte streams (AB08-AB10): the stream written into rows of 64 bytes (same convention as before).
  IE is the Shannon entropy (bits per byte) of all representation bytes of one image.
  NPCR/UACI: one pixel of the test image is changed by +1 (254 if it was 255), the representation of the
  modified image is recomputed and compared element-wise; for byte streams over the common prefix, with the
  length difference recorded. AB08/AB10 use a fresh nonce for each encryption (operational use), so their
  NPCR/UACI reflect nonce freshness, not diffusion by the learned model.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import aead, ccm, dwt, evaluate
from .codec import LearnedCodec, Packager
from .env import seed_everything
from .models import Discriminator, Encoder, build_decoder_a, lsgan_d_loss, lsgan_g_loss, n_params
from .rate import band_types, normalize, unnormalize

AB_IDS = ["AB01", "AB02", "AB03", "AB04", "AB05", "AB06", "AB07", "AB08", "AB09", "AB10"]
AB_NAMES = {"AB01": "CNN only", "AB02": "DWT only", "AB03": "CNN + DWT", "AB04": "GAN only", "AB05": "CCM only",
            "AB06": "GAN + CCM", "AB07": "Autoencoder only", "AB08": "AES-256-GCM only",
            "AB09": "CNN + DWT + GAN + AE + CCM (no AES)", "AB10": "Complete framework (+ AES-256-GCM)"}
NEURAL = {"AB01": "cnn_spatial", "AB03": "cnn_wavelet", "AB04": "gan_spatial", "AB06": "gan_spatial",
          "AB07": "ae_spatial", "AB09": "A3", "AB10": "A3"}
PIX_CCM = (5, 7, 12)

HP = {"epochs": 50, "batch": 64, "seed": 42, "lr": 1e-3, "lr_gan_g": 2e-4, "lr_gan_d": 2e-4,
      "gan_betas": (0.5, 0.999), "gan_warmup": 10, "lambda_adv": 0.1, "width": 16}


# ====================================================================== networks
class TransformNet(nn.Module):
    """Full-resolution CNN transform T (encryption-side) and inverse U (decryption-side)."""

    def __init__(self, ch, width=16):
        super().__init__()
        self.T = nn.Sequential(nn.Conv2d(ch, width, 3, 1, 1), nn.ReLU(), nn.Conv2d(width, width, 3, 1, 1), nn.ReLU(),
                               nn.Conv2d(width, ch, 3, 1, 1))
        self.U = nn.Sequential(nn.Conv2d(ch, width, 3, 1, 1), nn.ReLU(), nn.Conv2d(width, width, 3, 1, 1), nn.ReLU(),
                               nn.Conv2d(width, ch, 3, 1, 1))

    def represent(self, x):
        """x in [-1, 1] -> (8-bit representation q in 0..255 with STE, its value in [-1, 1])."""
        r = torch.tanh(self.T(x))
        qc = 127.5 * (r + 1)
        q = qc + (torch.round(qc) - qc).detach()
        return q, q / 127.5 - 1

    def inverse(self, v):
        return F.hardtanh(self.U(v))

    def forward(self, x):
        q, v = self.represent(x)
        return self.inverse(v), q


class SpatialAE(nn.Module):
    def __init__(self, C):
        super().__init__()
        self.encoder = Encoder(C, (16, 32, 32), 8, down=3)
        self.decoder = build_decoder_a(C, 8, (32, 32, 32, 16), up=3)

    def forward(self, x):
        L = self.encoder(x)
        zc = 127.5 * (L + 1)
        z = zc + (torch.round(zc) - zc).detach()
        return self.decoder(z / 127.5 - 1), z


# ====================================================================== domain helpers
def to_unit(img_u8: torch.Tensor):
    return img_u8.float() * (2 / 255) - 1


def from_unit(x: torch.Tensor):
    return torch.clamp(torch.round((x + 1) * 127.5), 0, 255).to(torch.uint8)


def haar_batch_np(imgs):
    return np.stack([dwt.haar2d(im) for im in imgs]).astype(np.int32)


class Domain:
    """Maps uint8 image batches to network inputs/targets and network outputs back to images."""

    def __init__(self, kind, C, device):
        self.kind, self.C, self.device = kind, C, device
        self.types = band_types(C)
        lim = {0: (0, 255), 1: (-255, 255), 2: (-510, 510)}
        self.lo = torch.tensor([lim[t][0] for t in self.types], device=device).view(1, -1, 1, 1)
        self.hi = torch.tensor([lim[t][1] for t in self.types], device=device).view(1, -1, 1, 1)

    def encode_input(self, imgs_u8_np):
        if self.kind == "wavelet":
            W = torch.from_numpy(haar_batch_np(imgs_u8_np)).to(self.device)
            return normalize(W, self.types)
        return to_unit(torch.from_numpy(imgs_u8_np).to(self.device))

    def to_image(self, out):
        if self.kind == "wavelet":
            W = torch.round(unnormalize(out, self.types))
            W = torch.maximum(torch.minimum(W, self.hi), self.lo).to(torch.int64).cpu().numpy()
            return np.stack([dwt.ihaar2d(w, self.C) for w in W])
        return from_unit(out).cpu().numpy()


# ====================================================================== trainer with resume
class AblationTrainer:
    """Trains AB01/AB03 (cnn), AB04 (gan) or AB07 (ae) for HP['epochs'] epochs with per-epoch checkpoints,
    exact resumption (weights, optimizers, RNG) and validation-based model selection.
    Selection: lowest validation L1 (GAN: only epochs in the adversarial phase)."""

    def __init__(self, kind, C, data, out_dir, device=None, hp=None, log=print):
        self.kind, self.C, self.log = kind, C, log
        self.hp = dict(HP, **(hp or {}))
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.out = Path(out_dir); self.out.mkdir(parents=True, exist_ok=True)
        seed_everything(self.hp["seed"])
        dom = "wavelet" if kind == "cnn_wavelet" else "spatial"
        self.dom = Domain(dom, C, self.device)
        ch = 4 * C if dom == "wavelet" else C
        self.net = (SpatialAE(C) if kind == "ae_spatial" else TransformNet(ch, self.hp["width"])).to(self.device)
        self.train_x, self.val_x = data["train"][0], data["val"][0]
        self.Xtr = self.dom.encode_input(self.train_x)            # cached on device
        self.Xva = self.dom.encode_input(self.val_x)
        if kind == "gan_spatial":
            self.D = Discriminator(ch).to(self.device)
            self.opt = torch.optim.Adam(self.net.parameters(), lr=self.hp["lr_gan_g"], betas=self.hp["gan_betas"])
            self.opt_d = torch.optim.Adam(self.D.parameters(), lr=self.hp["lr_gan_d"], betas=self.hp["gan_betas"])
        else:
            self.D, self.opt_d = None, None
            self.opt = torch.optim.Adam(self.net.parameters(), lr=self.hp["lr"])
        self.epoch, self.history, self.best = 0, [], {"val_l1": math.inf, "epoch": None}
        self._resume()

    # ---------------------------------------------------------------- checkpoints
    def _state(self):
        return {"epoch": self.epoch, "net": self.net.state_dict(), "opt": self.opt.state_dict(),
                "D": None if self.D is None else self.D.state_dict(),
                "opt_d": None if self.opt_d is None else self.opt_d.state_dict(),
                "history": self.history, "best": self.best, "hp": self.hp,
                "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(),
                        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}}

    def _save(self, name):
        tmp = self.out / f"{name}.tmp"
        torch.save(self._state(), tmp)
        tmp.replace(self.out / f"{name}.pt")

    def _resume(self):
        p = self.out / "latest.pt"
        if not p.exists():
            return
        s = torch.load(p, map_location=self.device, weights_only=False)
        self.net.load_state_dict(s["net"]); self.opt.load_state_dict(s["opt"])
        if self.D is not None and s["D"] is not None:
            self.D.load_state_dict(s["D"]); self.opt_d.load_state_dict(s["opt_d"])
        self.epoch, self.history, self.best = s["epoch"], s["history"], s["best"]
        torch.set_rng_state(s["rng"]["torch"].cpu().to(torch.uint8))
        np.random.set_state(s["rng"]["numpy"])
        if s["rng"].get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([t.cpu().to(torch.uint8) for t in s["rng"]["cuda"]])
        self.log(f"resumed {self.out.name} at epoch {self.epoch}")

    # ---------------------------------------------------------------- training
    def _forward(self, X):
        return self.net(X)

    def train_epoch(self):
        hp, e = self.hp, self.epoch
        self.net.train()
        N = len(self.Xtr)
        g = torch.Generator(device="cpu").manual_seed(hp["seed"] * 1000 + e)
        order = torch.randperm(N, generator=g).to(self.device)
        adv_on = self.kind == "gan_spatial" and e >= hp["gan_warmup"]
        sums, nb = {"l1": 0.0, "adv": 0.0, "d_loss": 0.0}, 0
        for i in range(0, N, hp["batch"]):
            X = self.Xtr[order[i:i + hp["batch"]]]
            Y, q = self._forward(X)
            l1 = (Y - X).abs().mean()
            loss = l1
            if adv_on:
                rep = q / 127.5 - 1
                noise = torch.randint(0, 256, rep.shape, device=self.device).float() / 127.5 - 1
                d_loss = lsgan_d_loss(self.D(noise), self.D(rep.detach()))
                self.opt_d.zero_grad(set_to_none=True); d_loss.backward(); self.opt_d.step()
                adv = lsgan_g_loss(self.D(rep))
                loss = loss + hp["lambda_adv"] * adv
                sums["adv"] += float(adv.detach()); sums["d_loss"] += float(d_loss.detach())
            self.opt.zero_grad(set_to_none=True); loss.backward(); self.opt.step()
            sums["l1"] += float(l1.detach()); nb += 1
        return {k: v / max(nb, 1) for k, v in sums.items()}, adv_on

    @torch.no_grad()
    def val_l1(self):
        self.net.eval()
        tot, n = 0.0, 0
        for i in range(0, len(self.Xva), 256):
            X = self.Xva[i:i + 256]
            Y, _ = self._forward(X)
            tot += float((Y - X).abs().mean()) * len(X); n += len(X)
        return tot / max(n, 1)

    def fit(self):
        hp, times = self.hp, []
        while self.epoch < hp["epochs"]:
            t0 = time.time()
            tr, adv_on = self.train_epoch()
            self.epoch += 1
            v = self.val_l1()
            eligible = (self.kind != "gan_spatial") or adv_on
            if eligible and v < self.best["val_l1"]:
                self.best = {"val_l1": v, "epoch": self.epoch}
                self._save("best")
            times.append(time.time() - t0)
            self.history.append({"epoch": self.epoch, "adv_on": adv_on, "train_l1": tr["l1"], "train_adv": tr["adv"],
                                 "d_loss": tr["d_loss"], "val_l1": v, "epoch_s": times[-1]})
            self._save("latest")
            import csv
            with open(self.out / "training_history.csv", "w", newline="") as f:
                w = csv.DictWriter(f, list(self.history[0])); w.writeheader(); w.writerows(self.history)
            eta = np.mean(times[-5:]) * (hp["epochs"] - self.epoch)
            self.log(f"[{self.out.name}] ep {self.epoch}/{hp['epochs']} train L1 {tr['l1']:.4f} val L1 {v:.4f}"
                     + (f" adv {tr['adv']:.3f}" if adv_on else "") + f" | {times[-1]:.1f}s, ETA {eta/60:.1f} min")
        (self.out / "train_summary.json").write_text(json.dumps(
            {"kind": self.kind, "params": n_params(self.net), "disc_params": n_params(self.D) if self.D else 0,
             "best": self.best, "epochs_completed": self.epoch, "hp": self.hp,
             "train_seconds": float(sum(h["epoch_s"] for h in self.history))}, indent=2, default=float))
        return self.best

    def load_best(self):
        p = self.out / "best.pt"
        if p.exists():
            self.net.load_state_dict(torch.load(p, map_location=self.device, weights_only=False)["net"])
        self.net.eval()
        return self


# ====================================================================== representations
def pixel_ccm(C, n=64, params=PIX_CCM):
    p, q, k = params
    order = ccm.matrix_order(p, q, n)
    if k % order == 0:
        raise ValueError("cat-map parameters give the identity")
    perm = ccm.cat_permutation(n, p, q, k)
    inv = np.argsort(perm)
    fwd = lambda a: a.reshape(a.shape[0], -1)[:, perm].reshape(a.shape)
    bwd = lambda a: a.reshape(a.shape[0], -1)[:, inv].reshape(a.shape)
    return fwd, bwd, {"p": p, "q": q, "k": k, "order_mod_n": order, "fixed_positions": int((perm == np.arange(n * n)).sum())}


def mosaic(coeff_maps, C):
    """(4C, 32, 32) -> (C, 64, 64) with [[LL, LH], [HL, HH]] per image channel."""
    out = np.zeros((C, 64, 64), coeff_maps.dtype)
    for c in range(C):
        b = coeff_maps[4 * c:4 * c + 4]
        out[c, :32, :32], out[c, :32, 32:], out[c, 32:, :32], out[c, 32:, 32:] = b[0], b[1], b[2], b[3]
    return out


def dwt_rep8(img):
    W = dwt.haar2d(img).astype(np.int32)
    C = img.shape[0]
    R = W.copy()
    for c in range(C):
        R[4 * c + 1:4 * c + 4] = np.clip(R[4 * c + 1:4 * c + 4] + 128, 0, 255)
    return mosaic(R.astype(np.uint8), C), W


def latent_mosaic(z):
    """(8, 8, 8) uint8 latent -> (1, 16, 32) tiles (2 rows x 4 columns)."""
    rows = [np.concatenate(list(z[r * 4:(r + 1) * 4]), axis=1) for r in range(2)]
    return np.concatenate(rows, axis=0)[None]


# ====================================================================== statistics
def corr_maps(R):
    """Adjacent-pair correlation inside each channel map of a (C, H, W) array, averaged over channels."""
    R = R.astype(np.float64)
    def c(a, b):
        a, b = a.ravel(), b.ravel()
        if a.std() == 0 or b.std() == 0:
            return float("nan")
        return float(np.corrcoef(a, b)[0, 1])
    def avg(f):                      # per channel map, then averaged (pooling across channels with
        v = [f(R[k]) for k in range(R.shape[0])]   # different means would inflate the coefficient)
        v = [t for t in v if not np.isnan(t)]
        return float(np.mean(v)) if v else float("nan")
    return {"cc_h": avg(lambda M: c(M[:, :-1], M[:, 1:])), "cc_v": avg(lambda M: c(M[:-1, :], M[1:, :])),
            "cc_d": avg(lambda M: c(M[:-1, :-1], M[1:, 1:]))}


def corr_stream(b):
    a = evaluate.adjacency(np.asarray(b, np.uint8), 64)
    return {"cc_h": a.get("corr_h", float("nan")), "cc_v": a.get("corr_v", float("nan")),
            "cc_d": a.get("corr_d", float("nan"))}


def ie(b):
    return evaluate.shannon_entropy(np.asarray(b, np.uint8).ravel())


def npcr_uaci_arr(a, b):
    a, b = np.asarray(a, np.uint8).ravel(), np.asarray(b, np.uint8).ravel()
    n, d = evaluate.npcr_uaci(a, b)[:2], abs(a.size - b.size)
    return {"npcr": n[0], "uaci": n[1], "len_diff": d, "compared_bytes": min(a.size, b.size)}


# ====================================================================== evaluator
class AblationEvaluator:
    """Computes the six primary metrics (+ supporting records) for one configuration on one dataset."""

    def __init__(self, dataset, C, test_x, device, sealer=None, rng_seed=2026):
        self.ds, self.C, self.x = dataset, C, test_x
        self.device = device
        self.sealer = sealer
        self.rng_seed = rng_seed
        self.fwd_ccm, self.bwd_ccm, self.ccm_info = pixel_ccm(C)
        self.x_mod = np.stack([evaluate.perturb_one_pixel(im, np.random.default_rng(rng_seed + i))
                               for i, im in enumerate(test_x)])

    # each method returns per-image dicts of (representation_for_stats, kind, reconstruction, rep_bytes)
    def _rows(self, cid, reps, reps_mod, recons, stat_kind, extra=None, t_enc=None, t_dec=None):
        rows = []
        for i, (im, R, Rm, Y) in enumerate(zip(self.x, reps, reps_mod, recons)):
            r = {"dataset": self.ds, "config": cid, "method": AB_NAMES[cid], "index": i}
            rm = evaluate.recon_metrics(im, np.clip(np.asarray(Y, np.int64), 0, 255).astype(np.uint8))  # clip, never wrap
            r.update(psnr=rm["psnr"], ssim=rm.get("ssim", float("nan")), exact=rm["exact"], mse=rm["mse"],
                     max_abs_err=rm["max_abs_err"])
            r.update(corr_maps(R) if stat_kind == "map" else corr_stream(R))
            r["ie"] = ie(R)
            r.update(npcr_uaci_arr(R, Rm))
            r["rep_bytes"] = int(np.asarray(R).size)
            if extra:
                r.update(extra[i] if isinstance(extra, list) else extra)
            if t_enc is not None:
                r["enc_ms_per_img"], r["dec_ms_per_img"] = 1e3 * t_enc, 1e3 * t_dec
            rows.append(r)
        return rows

    # --------------------------------------------------------- non-neural
    def ab02(self):
        t0 = time.perf_counter(); out = [dwt_rep8(im) for im in self.x]; te = (time.perf_counter() - t0) / len(self.x)
        reps = [o[0] for o in out]; reps_m = [dwt_rep8(im)[0] for im in self.x_mod]
        t0 = time.perf_counter(); recs = [dwt.ihaar2d(o[1], self.C) for o in out]; td = (time.perf_counter() - t0) / len(self.x)
        return self._rows("AB02", reps, reps_m, recs, "map", t_enc=te, t_dec=td)

    def ab05(self):
        t0 = time.perf_counter(); reps = [self.fwd_ccm(im) for im in self.x]; te = (time.perf_counter() - t0) / len(self.x)
        reps_m = [self.fwd_ccm(im) for im in self.x_mod]
        t0 = time.perf_counter(); recs = [self.bwd_ccm(r) for r in reps]; td = (time.perf_counter() - t0) / len(self.x)
        return self._rows("AB05", reps, reps_m, recs, "map", extra=self.ccm_info, t_enc=te, t_dec=td)

    def ab08(self, packager):
        def enc(im):
            return packager.pack("raw", im.tobytes(), *im.shape)
        t0 = time.perf_counter(); pk = [enc(im) for im in self.x]; te = (time.perf_counter() - t0) / len(self.x)
        pkm = [enc(im) for im in self.x_mod]
        t0 = time.perf_counter()
        recs = [np.frombuffer(packager.unpack(p)[1], np.uint8).reshape(im.shape) for p, im in zip(pk, self.x)]
        td = (time.perf_counter() - t0) / len(self.x)
        extra = [{"package_bytes": len(p)} for p in pk]
        return self._rows("AB08", [evaluate.body(p) for p in pk], [evaluate.body(p) for p in pkm], recs, "stream",
                          extra=extra, t_enc=te, t_dec=td)

    # --------------------------------------------------------- learned image-shaped
    @torch.no_grad()
    def _transform(self, trainer, imgs):
        X = trainer.dom.encode_input(imgs)
        out, reps = [], []
        for i in range(0, len(X), 128):
            q, v = trainer.net.represent(X[i:i + 128])
            reps.append(q.round().to(torch.uint8).cpu().numpy())
        return np.concatenate(reps)

    @torch.no_grad()
    def _inverse(self, trainer, reps_u8):
        v = torch.from_numpy(reps_u8).to(trainer.device).float() / 127.5 - 1
        outs = [trainer.net.inverse(v[i:i + 128]) for i in range(0, len(v), 128)]
        return trainer.dom.to_image(torch.cat(outs))

    def learned_map(self, cid, trainer, ccm_after=False):
        sync = (lambda: torch.cuda.synchronize()) if trainer.device.type == "cuda" else (lambda: None)
        sync(); t0 = time.perf_counter(); reps = self._transform(trainer, self.x); sync()
        te = (time.perf_counter() - t0) / len(self.x)
        reps_m = self._transform(trainer, self.x_mod)
        if ccm_after:
            t1 = time.perf_counter(); reps = np.stack([self.fwd_ccm(r) for r in reps]); te += (time.perf_counter() - t1) / len(self.x)
            reps_m = np.stack([self.fwd_ccm(r) for r in reps_m])
        sync(); t0 = time.perf_counter()
        inv_in = np.stack([self.bwd_ccm(r) for r in reps]) if ccm_after else reps
        recs = self._inverse(trainer, inv_in); sync()
        td = (time.perf_counter() - t0) / len(self.x)
        stat = [mosaic(r, self.C) for r in reps] if trainer.dom.kind == "wavelet" else list(reps)
        stat_m = [mosaic(r, self.C) for r in reps_m] if trainer.dom.kind == "wavelet" else list(reps_m)
        extra = {"params": n_params(trainer.net), "epochs_completed": trainer.epoch, "best_epoch": trainer.best["epoch"]}
        return self._rows(cid, stat, stat_m, recs, "map", extra=extra, t_enc=te, t_dec=td), reps, recs

    @torch.no_grad()
    def ab07(self, trainer):
        net = trainer.net
        def lat(imgs):
            X = trainer.dom.encode_input(imgs)
            return np.concatenate([torch.round(127.5 * (net.encoder(X[i:i + 128]) + 1)).to(torch.uint8).cpu().numpy()
                                   for i in range(0, len(X), 128)])
        sync = (lambda: torch.cuda.synchronize()) if trainer.device.type == "cuda" else (lambda: None)
        sync(); t0 = time.perf_counter(); Z = lat(self.x); sync(); te = (time.perf_counter() - t0) / len(self.x)
        Zm = lat(self.x_mod)
        sync(); t0 = time.perf_counter()
        v = torch.from_numpy(Z).to(trainer.device).float() / 127.5 - 1
        recs = from_unit(torch.cat([net.decoder(v[i:i + 128]) for i in range(0, len(v), 128)])).cpu().numpy()
        sync(); td = (time.perf_counter() - t0) / len(self.x)
        extra = {"params": n_params(net), "epochs_completed": trainer.epoch, "best_epoch": trainer.best["epoch"]}
        rows = self._rows("AB07", [latent_mosaic(z) for z in Z], [latent_mosaic(z) for z in Zm], recs, "map",
                          extra=extra, t_enc=te, t_dec=td)
        return rows, Z, recs

    # --------------------------------------------------------- integrated framework
    def ab09_ab10(self, art, packager_ccm, epochs_completed=None):
        codec = LearnedCodec(art, device="cpu")
        bccm = ccm.ByteCCM(1, 2, 3)
        t0 = time.perf_counter(); pts = codec.encode_batch(self.x); t_code = (time.perf_counter() - t0) / len(self.x)
        pts_m = codec.encode_batch(self.x_mod)
        t0 = time.perf_counter(); P = [bccm.forward(p) for p in pts]; t_ccm = (time.perf_counter() - t0) / len(self.x)
        Pm = [bccm.forward(p) for p in pts_m]
        t0 = time.perf_counter(); rec9 = codec.decode_batch([bccm.inverse(p) for p in P]); td9 = (time.perf_counter() - t0) / len(self.x)
        mid = art.model_id()
        t0 = time.perf_counter(); pk = [packager_ccm.pack("arch_a", p, *im.shape, mid) for p, im in zip(pts, self.x)]
        t_seal = (time.perf_counter() - t0) / len(self.x)
        pkm = [packager_ccm.pack("arch_a", p, *im.shape, mid) for p, im in zip(pts_m, self.x_mod)]
        t0 = time.perf_counter(); rec10 = codec.decode_batch([packager_ccm.unpack(p, mid)[1] for p in pk])
        td10 = (time.perf_counter() - t0) / len(self.x)
        common = {"epochs_completed": epochs_completed}
        e9 = [{**common, "plaintext_bytes": len(p)} for p in pts]
        e10 = [{**common, "plaintext_bytes": len(p), "package_bytes": len(k)} for p, k in zip(pts, pk)]
        rows9 = self._rows("AB09", [np.frombuffer(p, np.uint8) for p in P], [np.frombuffer(p, np.uint8) for p in Pm],
                           rec9, "stream", extra=e9, t_enc=t_code + t_ccm, t_dec=td9)
        rows10 = self._rows("AB10", [evaluate.body(k) for k in pk], [evaluate.body(k) for k in pkm], rec10, "stream",
                            extra=e10, t_enc=t_code + t_seal, t_dec=td10)
        return rows9, rows10, P, pk


def summarize(df):
    """Dataset x config table of the six primary metrics (mean over images; PSNR inf if every image exact)."""
    import pandas as pd
    rows = []
    for (ds, cid), g in df.groupby(["dataset", "config"], sort=False):
        fin = g["psnr"].replace(np.inf, np.nan)
        psnr = float("inf") if g["exact"].all() else float(fin.mean())
        rows.append({"dataset": ds, "config": cid, "method": AB_NAMES[cid], "n_images": len(g),
                     "PSNR (dB)": psnr, "SSIM": float(g["ssim"].mean()), "Horizontal CC": float(g["cc_h"].mean()),
                     "Vertical CC": float(g["cc_v"].mean()), "Diagonal CC": float(g["cc_d"].mean()),
                     "Information Entropy": float(g["ie"].mean()), "NPCR (%)": float(g["npcr"].mean()),
                     "UACI (%)": float(g["uaci"].mean()), "exact_images": int(g["exact"].sum()),
                     "rep_bytes_mean": float(g["rep_bytes"].mean()),
                     "package_bytes_mean": float(g["package_bytes"].mean()) if "package_bytes" in g and g["package_bytes"].notna().any() else float("nan"),
                     "enc_ms_per_img": float(g["enc_ms_per_img"].mean()) if "enc_ms_per_img" in g else float("nan"),
                     "dec_ms_per_img": float(g["dec_ms_per_img"].mean()) if "dec_ms_per_img" in g else float("nan"),
                     "params": float(g["params"].iloc[0]) if "params" in g and g["params"].notna().any() else float("nan"),
                     "epochs_completed": float(g["epochs_completed"].iloc[0]) if "epochs_completed" in g and g["epochs_completed"].notna().any() else float("nan")})
    return pd.DataFrame(rows)
