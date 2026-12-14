"""Evaluation: reconstruction, payload accounting, cryptographic diagnostics and timing.

Metrics are taken at named interfaces:
  I0 original image | I2 plaintext before chaos/AES | I3 package (header||nonce||ct||tag) | I4 reconstruction
Ciphertext statistics use the ciphertext body (bytes after the nonce, tag excluded) as a
1-D byte sequence; the H/V/D adjacency uses that sequence written into rows of 64 bytes
(Paper 1's convention), stated explicitly, never reshaped into an "image" otherwise.

Variable-length differential protocol: NPCR/UACI are computed over the common prefix of
two ciphertext bodies, and the length difference is reported beside them.
Fresh-nonce NPCR measures nonce freshness, not plaintext sensitivity; fixed-nonce numbers
use an isolated experimental key and are diagnostics only (SP 800-38D forbids reuse).
"""
from __future__ import annotations

import hashlib
import time
import tracemalloc

import numpy as np

from . import aead

try:
    from skimage.metrics import structural_similarity
except ImportError:
    structural_similarity = None


# ------------------------------------------------------------------ reconstruction
def recon_metrics(x: np.ndarray, y: np.ndarray) -> dict:
    x64, y64 = x.astype(np.float64), y.astype(np.float64)
    err = x64 - y64
    mse = float((err ** 2).mean())
    out = {"exact": bool(np.array_equal(x, y)), "mse": mse, "mae": float(np.abs(err).mean()),
           "max_abs_err": int(np.abs(err).max()),
           "psnr": float("inf") if mse == 0 else float(10 * np.log10(255 ** 2 / mse)),
           "sha256_equal": hashlib.sha256(x.tobytes()).digest() == hashlib.sha256(y.astype(np.uint8).tobytes()).digest()}
    if structural_similarity is not None:
        if x.shape[0] == 1:
            out["ssim"] = float(structural_similarity(x[0], y[0].astype(np.uint8), data_range=255))
        else:
            out["ssim"] = float(structural_similarity(x.transpose(1, 2, 0), y.transpose(1, 2, 0).astype(np.uint8),
                                                      data_range=255, channel_axis=2))
    return out


# ------------------------------------------------------------------ per-image codec evaluation
def evaluate_codec(label, codec, packager, imgs, codec_name, model_id=b"\0\0\0\0", learned=False,
                   decode=True, deploy_bytes=0):
    rows = []
    for i, img in enumerate(imgs):
        C, H, W = img.shape
        te, td = {}, {}
        t0 = time.perf_counter()
        pt, info = codec.encode(img, timings=te)
        pkg = packager.pack(codec_name, pt, C, H, W, model_id, timings=te)
        t_enc = time.perf_counter() - t0
        row = {"config": label, "index": i, "raw_bytes": img.size, "package_bytes": len(pkg),
               "plaintext_bytes": len(pt), "framing_bytes": aead.OVERHEAD,
               "ccm_overhead_bytes": 0, "enc_s": t_enc}
        row.update({k: v for k, v in info.items() if k != "plaintext_bytes"})
        row.update({f"enc_{k}_s": v for k, v in te.items()})
        if decode:
            t0 = time.perf_counter()
            hdr, pt2 = packager.unpack(pkg, model_id if learned else None, timings=td)
            rec = codec.decode(pt2, H, W, timings=td) if learned else codec.decode(pt2, C, H, W, timings=td)
            row["dec_s"] = time.perf_counter() - t0
            row.update({f"dec_{k}_s": v for k, v in td.items()})
            row.update(recon_metrics(img, rec))
        n_px = H * W
        row["bpp"] = 8 * len(pkg) / n_px
        row["bpcs"] = 8 * len(pkg) / img.size
        row["compression_ratio"] = img.size / len(pkg)
        row["storage_reduction_pct"] = 100 * (1 - len(pkg) / img.size)
        row["deploy_bytes"] = deploy_bytes
        rows.append(row)
    return rows


def amortized(rows_bytes, model_bytes):
    """Amortized bytes per image over n images and break-even count against a baseline."""
    n = len(rows_bytes)
    return (model_bytes + float(np.sum(rows_bytes))) / max(n, 1)


def break_even(model_bytes, mean_learned, mean_baseline):
    saving = mean_baseline - mean_learned
    return int(np.ceil(model_bytes / saving)) if saving > 0 else None


# ------------------------------------------------------------------ ciphertext statistics
def body(pkg: bytes) -> np.ndarray:
    return np.frombuffer(pkg[aead.HEADER_LEN + aead.NONCE_LEN:len(pkg) - aead.TAG_LEN], np.uint8)


def shannon_entropy(b: np.ndarray) -> float:
    if b.size == 0:
        return float("nan")
    c = np.bincount(b, minlength=256).astype(np.float64)
    p = c[c > 0] / b.size
    return float(-(p * np.log2(p)).sum())


_EXPECTED_H = {}


def expected_random_entropy(n: int, reps: int = 200) -> float:
    """Plug-in entropy of n uniform random bytes (it is below 8 for finite n)."""
    if n not in _EXPECTED_H:
        rng = np.random.default_rng(12345)
        _EXPECTED_H[n] = float(np.mean([shannon_entropy(rng.integers(0, 256, n, dtype=np.uint8)) for _ in range(reps)]))
    return _EXPECTED_H[n]


def _corr(a, b):
    a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    if a.size < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def adjacency(b: np.ndarray, row=64) -> dict:
    out = {"corr_lag1": _corr(b[:-1], b[1:])}
    m = b.size // row
    if m >= 2:
        g = b[: m * row].reshape(m, row)
        out.update(corr_h=_corr(g[:, :-1], g[:, 1:]), corr_v=_corr(g[:-1], g[1:]),
                   corr_d=_corr(g[:-1, :-1], g[1:, 1:]))
    return out


def npcr_uaci(a: np.ndarray, b: np.ndarray):
    n = min(a.size, b.size)
    if n == 0:
        return float("nan"), float("nan"), abs(a.size - b.size)
    x, y = a[:n].astype(np.int16), b[:n].astype(np.int16)
    return 100.0 * float((x != y).mean()), 100.0 * float(np.abs(x - y).mean() / 255), abs(a.size - b.size)


def perturb_one_pixel(img, rng):
    y = img.copy()
    c, i, j = (int(rng.integers(0, s)) for s in img.shape)
    v = int(y[c, i, j])
    y[c, i, j] = v + 1 if v < 255 else 254
    return y


def crypto_diagnostics(codec, imgs, codec_name, model_id, packager_factory, rng, learned=True, n=50):
    """packager_factory(sealer) -> Packager. Uses an isolated experimental key for fixed-nonce rows."""
    rows = []
    deploy = packager_factory(aead.Sealer())
    exper = packager_factory(aead.Sealer())
    fixed_nonce = b"\x00" * 12
    for i, img in enumerate(imgs[:n]):
        C, H, W = img.shape
        pt, _ = codec.encode(img)
        y = perturb_one_pixel(img, rng)
        pt_y, _ = codec.encode(y)
        p1 = deploy.pack(codec_name, pt, C, H, W, model_id)
        p2 = deploy.pack(codec_name, pt_y, C, H, W, model_id)
        p_same = deploy.pack(codec_name, pt, C, H, W, model_id)
        f1 = exper.pack(codec_name, pt, C, H, W, model_id, nonce=fixed_nonce)
        f2 = exper.pack(codec_name, pt_y, C, H, W, model_id, nonce=fixed_nonce)
        b1 = body(p1)
        r = {"config": codec_name, "index": i, "ct_bytes": b1.size,
             "entropy": shannon_entropy(b1), "entropy_expected_random": expected_random_entropy(b1.size)}
        r.update(adjacency(b1))
        r["npcr_fresh"], r["uaci_fresh"], r["len_diff_fresh"] = npcr_uaci(b1, body(p2))
        r["npcr_identical_pt_fresh"], _, _ = npcr_uaci(b1, body(p_same))
        r["npcr_fixed_nonce"], r["uaci_fixed_nonce"], r["len_diff_fixed"] = npcr_uaci(body(f1), body(f2))
        a1, a2 = np.frombuffer(pt, np.uint8), np.frombuffer(pt_y, np.uint8)
        r["npcr_plaintext"], r["uaci_plaintext"], r["len_diff_plaintext"] = npcr_uaci(a1, a2)
        r["plaintext_changed"] = pt != pt_y
        # key sensitivity: one flipped key bit
        k2 = bytearray(exper.sealer.key)
        k2[int(rng.integers(0, 32))] ^= 1 << int(rng.integers(0, 8))
        flipped = packager_factory(aead.Sealer(bytes(k2)))
        g = flipped.pack(codec_name, pt, C, H, W, model_id, nonce=fixed_nonce)
        r["npcr_key_flip"], r["uaci_key_flip"], _ = npcr_uaci(body(f1), body(g))
        try:
            flipped.unpack(f1)
            r["wrong_key_rejected"] = False
        except aead.AuthenticationError:
            r["wrong_key_rejected"] = True
        rows.append(r)
    return rows


def histogram(b: np.ndarray):
    return np.bincount(b, minlength=256)


# ------------------------------------------------------------------ timing and memory
def time_codec(codec, packager, imgs, codec_name, model_id=b"\0\0\0\0", learned=False, warmup=20, reps=100):
    """Batch-1 latency (Phase 7 §9): warm-ups, then `reps` measured repetitions cycling over imgs."""
    for i in range(warmup):
        img = imgs[i % len(imgs)]
        pt, _ = codec.encode(img)
        packager.pack(codec_name, pt, *img.shape, model_id)
    enc_t, dec_t = [], []
    tracemalloc.start()
    for i in range(reps):
        img = imgs[i % len(imgs)]
        C, H, W = img.shape
        t0 = time.perf_counter()
        pt, _ = codec.encode(img)
        pkg = packager.pack(codec_name, pt, C, H, W, model_id)
        t1 = time.perf_counter()
        _, pt2 = packager.unpack(pkg, model_id if learned else None)
        _ = codec.decode(pt2, H, W) if learned else codec.decode(pt2, C, H, W)
        t2 = time.perf_counter()
        enc_t.append(t1 - t0)
        dec_t.append(t2 - t1)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    def s(v):
        v = np.asarray(v) * 1e3
        return {"mean_ms": float(v.mean()), "sd_ms": float(v.std(ddof=1)), "median_ms": float(np.median(v)),
                "p95_ms": float(np.percentile(v, 95))}

    return {"config": codec_name, "encrypt": s(enc_t), "decrypt": s(dec_t),
            "throughput_img_per_s": float(reps / (np.sum(enc_t) + np.sum(dec_t))),
            "peak_python_alloc_MB": peak / 2 ** 20}


def cross_device_check(art, imgs, device="cuda"):
    """Integer decoder on CPU vs another device: count images whose W_hat differ."""
    import torch
    from .codec import LearnedCodec
    if device == "cuda" and not torch.cuda.is_available():
        return {"device": device, "status": "not available"}
    cpu, other = LearnedCodec(art, device="cpu"), LearnedCodec(art, device=device)
    mism = 0
    rng = np.random.default_rng(0)
    for img in imgs:
        Z = None
        if art.latent_shape is not None:
            Z = rng.integers(0, 256, art.latent_shape)
        LL = None if art.arch == "A" else img.reshape(img.shape[0], 32, 2, 32, 2).mean((2, 4)).astype(np.int64)
        mism += int(not np.array_equal(cpu._predict(Z, LL), other._predict(Z, LL)))
    return {"device": device, "images": len(imgs), "mismatching_predictions": mism}
