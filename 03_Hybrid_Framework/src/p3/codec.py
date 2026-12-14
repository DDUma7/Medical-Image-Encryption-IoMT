"""Integrated codecs: Architecture A, Architecture B, the spatial control, the Paper 1
representation, the Paper 2 chaos-only stage and the conventional baselines, all sealed
with the same AES-256-GCM container.

Encryption (Architecture A)
  I -> integer Haar W (4C x 32 x 32) -> X = normalize(W) -> E (float, sender only)
    -> Z = round(127.5 (tanh + 1)) -> integer decoder -> W_hat -> R = W - W_hat
    -> range-code [latent | residual] with frozen integer tables
    -> plaintext = scale indices (4C B) || coded stream [|| 8 B digest]
    -> [Logistic diffusion] -> [byte CCM] -> AES-256-GCM(header as AAD)
Decryption: authenticate -> inverse CCM -> inverse diffusion -> decode Z -> integer
  decoder -> W_hat -> decode R -> W = W_hat + R -> inverse Haar -> I.
Exactness holds for any decoder weights, because R is computed from the same integer
W_hat that the receiver recomputes (see fixedpoint.py for why W_hat is bit-identical).

Architecture B
  W = (LL, details). LL is coded losslessly first (MED codec, causal). The decoder predicts
  the 3C detail bands from LL (always available at the receiver) and optionally a latent.
  Plaintext = varint(len LL) || LL bytes || scale indices (3C B) || [latent | residual] stream.
"""
from __future__ import annotations

import hashlib
import io
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from . import aead, baselines, ccm, dwt, entropy
from .fixedpoint import IntDecoder
from .rate import RESIDUAL_M, band_types, normalize

SCALES = entropy.default_scale_grid()


class ResidualBanks:
    def __init__(self, scales=SCALES):
        self.scales = np.asarray(scales)
        self.banks = {t: entropy.ScaleBank(m, self.scales) for t, m in RESIDUAL_M.items()}

    def digest(self):
        return entropy.table_digest(*[self.banks[t].tables for t in sorted(self.banks)])


_BANKS = None


def residual_banks():
    global _BANKS
    if _BANKS is None:
        _BANKS = ResidualBanks()
    return _BANKS


@dataclass
class Artifact:
    """Everything the receiver needs (shared out of band): integer decoder + entropy tables."""
    arch: str
    C: int
    domain: str
    latent_shape: tuple | None           # (Cz, h, w)
    int_decoder: IntDecoder
    latent_tables: np.ndarray | None     # (Cz, 256) int64
    types: list
    encoder: torch.nn.Module | None = None   # sender only
    meta: dict = field(default_factory=dict)

    def digest(self) -> bytes:
        h = hashlib.sha256()
        h.update(f"{self.arch}|{self.C}|{self.domain}|{self.latent_shape}".encode())
        h.update(self.int_decoder.digest())
        if self.latent_tables is not None:
            h.update(self.latent_tables.tobytes())
        h.update(residual_banks().digest())
        return h.digest()

    def model_id(self) -> bytes:
        return aead.model_id(self.digest())

    def deploy_bytes(self) -> int:
        """Size of the receiver artifact as stored: int16 weights/int32 biases + uint16 tables."""
        n = 0
        for q in self.int_decoder.q.values():
            n += q["w"].size * 2 + q["b"].size * 4 + 12
        if self.latent_tables is not None:
            n += self.latent_tables.size * 2
        return n

    def save(self, path):
        torch.save({"arch": self.arch, "C": self.C, "domain": self.domain, "latent_shape": self.latent_shape,
                    "int_decoder": self.int_decoder.state(), "latent_tables": self.latent_tables,
                    "types": self.types, "meta": self.meta,
                    "encoder": None if self.encoder is None else self.encoder.state_dict()}, path)

    @staticmethod
    def load(path, encoder_module=None):
        s = torch.load(path, weights_only=False)
        enc = None
        if encoder_module is not None and s["encoder"] is not None:
            encoder_module.load_state_dict(s["encoder"])
            enc = encoder_module.eval()
        return Artifact(s["arch"], s["C"], s["domain"], s["latent_shape"], IntDecoder.from_state(s["int_decoder"]),
                        s["latent_tables"], s["types"], enc, s["meta"])


# ------------------------------------------------------------------ transforms
def forward_transform(img, domain):
    return dwt.haar2d(img) if domain == "wavelet" else dwt.spatial_polyphase(img)


def inverse_transform(W, C, domain):
    return dwt.ihaar2d(W, C) if domain == "wavelet" else dwt.ispatial_polyphase(W, C)


# ------------------------------------------------------------------ learned codecs
class LearnedCodec:
    def __init__(self, art: Artifact, digest=False, device="cpu"):
        self.art, self.digest, self.device = art, digest, device
        self.banks = residual_banks()

    # ---- helpers
    def _encode_latent(self, Wn):
        with torch.no_grad():
            L = self.art.encoder(Wn)
        return torch.round(127.5 * (L + 1)).to(torch.int64).cpu().numpy()[0]   # (Cz,h,w) in [0,255]

    def _predict(self, Z=None, LL=None):
        z = None if Z is None else torch.from_numpy(2 * Z[None].astype(np.int64) - 255)
        c = None if LL is None else torch.from_numpy(2 * LL[None].astype(np.int64) - 255)
        out = self.art.int_decoder.run_torch(z, c, self.device)
        return self.art.int_decoder.predict_bands(out).cpu().numpy()[0]

    def _resid_chunks(self, R, types):
        side, chunks = bytearray(), []
        for k, ty in enumerate(types):
            bank = self.banks.banks[ty]
            idx = bank.best_index(R[k])
            side.append(idx)
            chunks.append((R[k], bank.tables[idx], -bank.m))
        return bytes(side), chunks

    def _resid_specs(self, side, types, hw):
        return [(hw, self.banks.banks[ty].tables[side[k]], -self.banks.banks[ty].m) for k, ty in enumerate(types)]

    # ---- encode / decode
    def encode(self, img: np.ndarray, timings: dict | None = None):
        a, C = self.art, self.art.C
        tm = {}
        t0 = time.perf_counter()
        W = forward_transform(img, a.domain)
        tm["transform"] = time.perf_counter() - t0
        info = {}
        if a.arch == "A":
            t0 = time.perf_counter()
            Wn = normalize(torch.from_numpy(W[None]), a.types).to(self.device)
            Z = self._encode_latent(Wn)
            tm["encoder"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            W_hat = self._predict(Z)
            tm["prediction"] = time.perf_counter() - t0
            R = W.astype(np.int64) - W_hat
            t0 = time.perf_counter()
            side, rchunks = self._resid_chunks(R, a.types)
            zchunks = [(Z[c], a.latent_tables[c], 0) for c in range(Z.shape[0])]
            zbytes = entropy.Coder.encode(zchunks)                     # measured separately
            stream = entropy.Coder.encode(zchunks + rchunks)
            tm["entropy"] = time.perf_counter() - t0
            pt = side + stream
            info.update(latent_bytes=len(zbytes), residual_bytes=len(stream) - len(zbytes),
                        side_bytes=len(side), ll_bytes=0)
        else:
            Wb = W.reshape(C, 4, *W.shape[-2:])
            LL = Wb[:, 0].astype(np.int64)
            D = Wb[:, 1:].reshape(3 * C, *W.shape[-2:]).astype(np.int64)
            t0 = time.perf_counter()
            ll_bytes = baselines.med_enc(LL.astype(np.uint8))
            tm["ll_coding"] = time.perf_counter() - t0
            Z = None
            t0 = time.perf_counter()
            if a.encoder is not None:
                Xenc = normalize(torch.from_numpy(np.concatenate([D, LL], 0)[None]),
                                 band_types(C, bands=(1, 2, 3)) + [0] * C).to(self.device)
                Z = self._encode_latent(Xenc)
            tm["encoder"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            W_hat = self._predict(Z, LL)
            tm["prediction"] = time.perf_counter() - t0
            R = D - W_hat
            t0 = time.perf_counter()
            side, rchunks = self._resid_chunks(R, a.types)
            zchunks = [] if Z is None else [(Z[c], a.latent_tables[c], 0) for c in range(Z.shape[0])]
            zb = entropy.Coder.encode(zchunks) if zchunks else b""
            stream = entropy.Coder.encode(zchunks + rchunks)
            tm["entropy"] = time.perf_counter() - t0
            pt = entropy.uvarint(len(ll_bytes)) + ll_bytes + side + stream
            info.update(latent_bytes=len(zb), residual_bytes=len(stream) - len(zb), side_bytes=len(side),
                        ll_bytes=len(ll_bytes) + len(entropy.uvarint(len(ll_bytes))))
        if self.digest:
            pt += hashlib.sha256(img.tobytes()).digest()[:8]
        info["plaintext_bytes"] = len(pt)
        info["residual_absmax"] = int(np.abs(R).max())
        if timings is not None:
            timings.update(tm)
        return pt, info

    def decode(self, pt: bytes, H=64, W=64, timings: dict | None = None):
        a, C = self.art, self.art.C
        tm = {}
        if self.digest:
            pt, dg = pt[:-8], pt[-8:]
        h, w = H // 2, W // 2
        if a.arch == "A":
            K = 4 * C
            side, stream = pt[:K], pt[K:]
            Cz, zh, zw = a.latent_shape
            t0 = time.perf_counter()
            # The coded stream holds the latent first; the residual tables are known from the side
            # bytes, so the whole stream can be decoded with one pass in order.
            specs = [(zh * zw, a.latent_tables[c], 0) for c in range(Cz)] + self._resid_specs(side, a.types, h * w)
            parts = entropy.Coder.decode(stream, specs)
            tm["entropy"] = time.perf_counter() - t0
            Z = np.stack(parts[:Cz]).reshape(Cz, zh, zw)
            t0 = time.perf_counter()
            W_hat = self._predict(Z)
            tm["prediction"] = time.perf_counter() - t0
            R = np.stack(parts[Cz:]).reshape(K, h, w)
            Wr = W_hat + R
        else:
            n, pos = entropy.read_uvarint(pt, 0)
            t0 = time.perf_counter()
            LL = baselines.med_dec(pt[pos:pos + n], C, h, w).astype(np.int64)
            tm["ll_coding"] = time.perf_counter() - t0
            pos += n
            K = 3 * C
            side, stream = pt[pos:pos + K], pt[pos + K:]
            t0 = time.perf_counter()
            specs = []
            Cz = 0
            if a.latent_shape is not None:
                Cz, zh, zw = a.latent_shape
                specs += [(zh * zw, a.latent_tables[c], 0) for c in range(Cz)]
            specs += self._resid_specs(side, a.types, h * w)
            parts = entropy.Coder.decode(stream, specs)
            tm["entropy"] = time.perf_counter() - t0
            Z = np.stack(parts[:Cz]).reshape(Cz, zh, zw) if Cz else None
            t0 = time.perf_counter()
            D_hat = self._predict(Z, LL)
            tm["prediction"] = time.perf_counter() - t0
            D = D_hat + np.stack(parts[Cz:]).reshape(K, h, w)
            Wr = np.concatenate([LL[:, None], D.reshape(C, 3, h, w)], 1).reshape(4 * C, h, w)
        t0 = time.perf_counter()
        img = inverse_transform(Wr, C, a.domain)
        tm["inverse_transform"] = time.perf_counter() - t0
        if img.min() < 0 or img.max() > 255:
            raise ValueError("reconstruction outside uint8 range: decoder/table mismatch")
        img = img.astype(np.uint8)
        if self.digest and hashlib.sha256(img.tobytes()).digest()[:8] != dg:
            raise ValueError("reconstruction digest mismatch: decoder not bit-identical")
        if timings is not None:
            timings.update(tm)
        return img


    # ---- batched paths (same bytes as encode/decode; used for large test splits)
    def encode_batch(self, imgs: np.ndarray, batch=256):
        a, C = self.art, self.art.C
        out = []
        for s in range(0, len(imgs), batch):
            x = imgs[s:s + batch]
            Ws = np.stack([forward_transform(im, a.domain) for im in x])
            if a.arch == "A":
                with torch.no_grad():
                    L = a.encoder(normalize(torch.from_numpy(Ws), a.types).to(self.device))
                Z = torch.round(127.5 * (L + 1)).to(torch.int64).cpu().numpy()
                out_int = a.int_decoder.run_torch(torch.from_numpy(2 * Z - 255), None, self.device)
                W_hat = a.int_decoder.predict_bands(out_int).cpu().numpy()
                R = Ws.astype(np.int64) - W_hat
                for i in range(len(x)):
                    side, rchunks = self._resid_chunks(R[i], a.types)
                    zchunks = [(Z[i, c], a.latent_tables[c], 0) for c in range(Z.shape[1])]
                    pt = side + entropy.Coder.encode(zchunks + rchunks)
                    if self.digest:
                        pt += hashlib.sha256(x[i].tobytes()).digest()[:8]
                    out.append(pt)
            else:
                Wb = Ws.reshape(len(x), C, 4, *Ws.shape[-2:])
                LL = Wb[:, :, 0].astype(np.int64)
                D = Wb[:, :, 1:].reshape(len(x), 3 * C, *Ws.shape[-2:]).astype(np.int64)
                Z = None
                if a.encoder is not None:
                    Xenc = normalize(torch.from_numpy(np.concatenate([D, LL], 1)),
                                     band_types(C, bands=(1, 2, 3)) + [0] * C).to(self.device)
                    with torch.no_grad():
                        Z = torch.round(127.5 * (a.encoder(Xenc) + 1)).to(torch.int64).cpu().numpy()
                out_int = a.int_decoder.run_torch(None if Z is None else torch.from_numpy(2 * Z - 255),
                                                  torch.from_numpy(2 * LL - 255), self.device)
                R = D - a.int_decoder.predict_bands(out_int).cpu().numpy()
                for i in range(len(x)):
                    llb = baselines.med_enc(LL[i].astype(np.uint8))
                    side, rchunks = self._resid_chunks(R[i], a.types)
                    zchunks = [] if Z is None else [(Z[i, c], a.latent_tables[c], 0) for c in range(Z.shape[1])]
                    pt = entropy.uvarint(len(llb)) + llb + side + entropy.Coder.encode(zchunks + rchunks)
                    if self.digest:
                        pt += hashlib.sha256(x[i].tobytes()).digest()[:8]
                    out.append(pt)
        return out

    def decode_batch(self, pts, H=64, W=64, batch=256):
        a, C = self.art, self.art.C
        h, w = H // 2, W // 2
        imgs = []
        for s in range(0, len(pts), batch):
            chunk = pts[s:s + batch]
            Zs, Rs, LLs = [], [], []
            for pt in chunk:
                if self.digest:
                    pt = pt[:-8]
                if a.arch == "A":
                    K = 4 * C
                    side, stream = pt[:K], pt[K:]
                    Cz, zh, zw = a.latent_shape
                    parts = entropy.Coder.decode(stream, [(zh * zw, a.latent_tables[c], 0) for c in range(Cz)]
                                                 + self._resid_specs(side, a.types, h * w))
                    Zs.append(np.stack(parts[:Cz]).reshape(Cz, zh, zw))
                    Rs.append(np.stack(parts[Cz:]).reshape(K, h, w))
                else:
                    n, pos = entropy.read_uvarint(pt, 0)
                    LLs.append(baselines.med_dec(pt[pos:pos + n], C, h, w).astype(np.int64))
                    pos += n
                    K = 3 * C
                    side, stream = pt[pos:pos + K], pt[pos + K:]
                    specs, Cz = [], 0
                    if a.latent_shape is not None:
                        Cz, zh, zw = a.latent_shape
                        specs += [(zh * zw, a.latent_tables[c], 0) for c in range(Cz)]
                    parts = entropy.Coder.decode(stream, specs + self._resid_specs(side, a.types, h * w))
                    if Cz:
                        Zs.append(np.stack(parts[:Cz]).reshape(Cz, zh, zw))
                    Rs.append(np.stack(parts[Cz:]).reshape(K, h, w))
            z = torch.from_numpy(2 * np.stack(Zs) - 255) if Zs else None
            c = torch.from_numpy(2 * np.stack(LLs) - 255) if LLs else None
            P = a.int_decoder.predict_bands(a.int_decoder.run_torch(z, c, self.device)).cpu().numpy()
            for i in range(len(chunk)):
                if a.arch == "A":
                    Wr = P[i] + Rs[i]
                else:
                    D = (P[i] + Rs[i]).reshape(C, 3, h, w)
                    Wr = np.concatenate([LLs[i][:, None], D], 1).reshape(4 * C, h, w)
                img = inverse_transform(Wr, C, a.domain)
                if img.min() < 0 or img.max() > 255:
                    raise ValueError("reconstruction outside uint8 range")
                imgs.append(img.astype(np.uint8))
        return imgs


# ------------------------------------------------------------------ Paper-1-style representation (PR03)
class Paper1StyleCodec(LearnedCodec):
    """Paper 1 serialization re-implemented in this framework: raw int8-range latent bytes +
    int16 residual, zlib level 6 (as in Paper 1), then the same AES container. The network is the
    Paper 3 integer decoder trained with prediction loss only (A1) at Paper 1's latent size.
    It reproduces Paper 1's PAYLOAD FORMAT, not its original weights or cipher."""

    def encode(self, img, timings=None):
        import zlib
        a = self.art
        W = forward_transform(img, a.domain)
        Wn = normalize(torch.from_numpy(W[None]), a.types).to(self.device)
        Z = self._encode_latent(Wn)
        R = W.astype(np.int64) - self._predict(Z)
        raw = Z.astype(np.uint8).tobytes() + R.astype("<i2").tobytes()
        pt = zlib.compress(raw, 6)
        return pt, {"plaintext_bytes": len(pt), "latent_bytes": Z.size, "residual_bytes": R.size * 2,
                    "side_bytes": 0, "ll_bytes": 0, "residual_absmax": int(np.abs(R).max())}

    def decode(self, pt, H=64, W=64, timings=None):
        import zlib
        a = self.art
        raw = zlib.decompress(pt)
        Cz, zh, zw = a.latent_shape
        nz = Cz * zh * zw
        Z = np.frombuffer(raw[:nz], np.uint8).reshape(Cz, zh, zw).astype(np.int64)
        R = np.frombuffer(raw[nz:], "<i2").astype(np.int64).reshape(4 * a.C, H // 2, W // 2)
        return inverse_transform(self._predict(Z) + R, a.C, a.domain).astype(np.uint8)


# ------------------------------------------------------------------ packaging
class Packager:
    """plaintext -> [Logistic diffusion] -> [byte CCM] -> AES-256-GCM container, and back."""

    def __init__(self, sealer: aead.Sealer, use_ccm=True, ccm_params=(1, 2, 3), use_logistic=False):
        self.sealer = sealer
        self.ccm = ccm.ByteCCM(*ccm_params) if use_ccm else None
        self.logistic = ccm.LogisticDiffusion() if use_logistic else None
        self.flags = (aead.FLAG_CCM if use_ccm else 0) | (aead.FLAG_LOGISTIC if use_logistic else 0)

    def pack(self, codec_name, pt, C, H, W, model_id=b"\0\0\0\0", nonce=None, timings=None):
        t0 = time.perf_counter()
        x = pt
        if self.logistic:
            x = self.logistic.forward(x)
        if self.ccm:
            x = self.ccm.forward(x)
        t1 = time.perf_counter()
        pkg = self.sealer.seal(aead.Header(aead.CODEC_IDS[codec_name], self.flags, C, H, W, model_id), x, nonce)
        t2 = time.perf_counter()
        if timings is not None:
            timings["chaos"] = t1 - t0
            timings["aes"] = t2 - t1
        return pkg

    def unpack(self, pkg, expected_model_id=None, timings=None):
        t0 = time.perf_counter()
        hdr, x = self.sealer.open(pkg)            # raises AuthenticationError before any decoding
        t1 = time.perf_counter()
        if expected_model_id is not None and hdr.model_id != expected_model_id:
            raise ValueError("model/entropy-table mismatch: package was made with another artifact")
        if hdr.flags & aead.FLAG_CCM:
            x = self.ccm.inverse(x)
        if hdr.flags & aead.FLAG_LOGISTIC:
            x = self.logistic.inverse(x)
        if timings is not None:
            timings["aes"] = t1 - t0
            timings["chaos"] = time.perf_counter() - t1
        return hdr, x


class BaselineCodec:
    def __init__(self, name):
        self.name = name
        self.enc, self.dec = baselines.CODECS[name]

    def encode(self, img, timings=None):
        t0 = time.perf_counter()
        b = self.enc(img)
        if timings is not None:
            timings["entropy"] = time.perf_counter() - t0
        return b, {"plaintext_bytes": len(b)}

    def decode(self, pt, C, H, W, timings=None):
        t0 = time.perf_counter()
        x = self.dec(pt, C, H, W)
        if timings is not None:
            timings["entropy"] = time.perf_counter() - t0
        return np.asarray(x, np.uint8)


class Paper2ChaosCodec:
    """PR04: Paper 2's chaos-only stage (3 rounds Logistic diffusion + CCM a=5, b=7, 12 iterations)
    applied to the image, then the AES container. Exact; no compression."""

    def __init__(self):
        self.ch = ccm.ImageChaos()

    def encode(self, img, timings=None):
        return self.ch.forward(img).tobytes(), {"plaintext_bytes": img.size}

    def decode(self, pt, C, H, W, timings=None):
        return self.ch.inverse(np.frombuffer(pt, np.uint8).reshape(C, H, W).copy())
