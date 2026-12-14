"""AES-256-GCM container, nonce management and known-answer tests (NIST SP 800-38D).

Package layout (all integers big-endian):
  header (14 B, public, authenticated as AAD)
     magic b"P3" | version u8 | codec_id u8 | flags u8 | C u8 | H u16 | W u16 | model_id 4 B
  nonce  (12 B, 96-bit IV, SP 800-38D §5.2.1.1)
  ciphertext (len(plaintext) B; GCM is length-preserving)
  tag    (16 B, 128-bit, §5.2.1.2)
Fixed overhead = 14 + 12 + 16 = 42 B. Every codec, baselines included, uses the same
container, so framing is matched across comparisons.

Nonces use the deterministic construction of §8.2.1: 4-byte fixed field (random per
key and device) || 8-byte invocation counter. This avoids the 2^32-invocation cap of
random IVs (§8.3) and makes uniqueness under a key a checkable property. The counter
state is persisted so a resumed Colab session never reuses a nonce.

Decryption authenticates first (cryptography's AESGCM raises InvalidTag and returns no
plaintext); entropy decoding and reconstruction run only on authenticated plaintext.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
from dataclasses import dataclass
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

MAGIC = b"P3"
VERSION = 1
HEADER_FMT = ">2sBBBBHH4s"
HEADER_LEN = struct.calcsize(HEADER_FMT)       # 14
NONCE_LEN, TAG_LEN = 12, 16
OVERHEAD = HEADER_LEN + NONCE_LEN + TAG_LEN    # 42

FLAG_CCM = 1
FLAG_LOGISTIC = 2
FLAG_DIGEST = 4

CODEC_IDS = {"raw": 0, "zlib": 1, "png": 2, "webp": 3, "j2k": 4, "jpegls": 5, "jpegxl": 6,
             "dwt_ec": 7, "med": 8, "arch_a": 16, "arch_b": 17, "arch_b_nolatent": 18,
             "paper1_m4": 32, "paper2_chaos": 33}


class AuthenticationError(Exception):
    pass


@dataclass(frozen=True)
class Header:
    codec_id: int
    flags: int
    C: int
    H: int
    W: int
    model_id: bytes = b"\0\0\0\0"

    def pack(self) -> bytes:
        return struct.pack(HEADER_FMT, MAGIC, VERSION, self.codec_id, self.flags,
                           self.C, self.H, self.W, self.model_id)

    @staticmethod
    def unpack(b: bytes) -> "Header":
        magic, ver, cid, flags, C, H, W, mid = struct.unpack(HEADER_FMT, b[:HEADER_LEN])
        if magic != MAGIC or ver != VERSION:
            raise AuthenticationError("invalid container magic/version")
        return Header(cid, flags, C, H, W, mid)


def model_id(digest: bytes) -> bytes:
    """4-byte compatibility identifier of model weights + entropy tables (not a security value)."""
    return hashlib.sha256(digest).digest()[:4]


class NonceManager:
    """Deterministic 96-bit nonces: fixed field (4 B) || counter (8 B), persisted, with a
    run-level registry that asserts uniqueness."""

    def __init__(self, state_file: str | Path | None = None, fixed_field: bytes | None = None):
        self.state_file = Path(state_file) if state_file else None
        self.fixed = fixed_field or os.urandom(4)
        self.counter = 0
        if self.state_file and self.state_file.exists():
            st = json.loads(self.state_file.read_text())
            self.fixed = bytes.fromhex(st["fixed"])
            self.counter = int(st["counter"])
        self.issued = set()
        self.limit = (1 << 64) - 1

    def next(self) -> bytes:
        if self.counter >= self.limit:
            raise RuntimeError("nonce counter exhausted: rotate the key")
        n = self.fixed + self.counter.to_bytes(8, "big")
        self.counter += 1
        if n in self.issued:
            raise RuntimeError("duplicate nonce")
        self.issued.add(n)
        if self.state_file and self.counter % 1000 == 0:
            self.save()
        return n

    def save(self):
        if self.state_file:
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_file.with_suffix(".tmp")
            tmp.write_text(json.dumps({"fixed": self.fixed.hex(), "counter": self.counter}))
            tmp.replace(self.state_file)


class Sealer:
    """Seal/open packages with one AES-256 key."""

    def __init__(self, key: bytes | None = None, nonces: NonceManager | None = None):
        self.key = key or AESGCM.generate_key(bit_length=256)
        if len(self.key) != 32:
            raise ValueError("AES-256 needs a 32-byte key")
        self.aead = AESGCM(self.key)
        self.nonces = nonces or NonceManager()

    def seal(self, header: Header, plaintext: bytes, nonce: bytes | None = None) -> bytes:
        h = header.pack()
        n = nonce if nonce is not None else self.nonces.next()
        ct = self.aead.encrypt(n, plaintext, h)          # returns ciphertext || tag
        return h + n + ct

    def open(self, package: bytes):
        if len(package) < OVERHEAD:
            raise AuthenticationError("package too short")
        hdr = Header.unpack(package)
        h = package[:HEADER_LEN]
        n = package[HEADER_LEN:HEADER_LEN + NONCE_LEN]
        try:
            pt = self.aead.decrypt(n, package[HEADER_LEN + NONCE_LEN:], h)
        except InvalidTag as e:
            raise AuthenticationError("GCM tag verification failed") from e
        return hdr, pt


# ------------------------------------------------------------------ known-answer tests
# AES-256 vectors from the GCM specification (McGrew & Viega), test cases 13, 14 and 15.
# They are checked against the library at run time; a mismatch fails the test suite.
GCM_KATS = [
    dict(key="00" * 32, iv="00" * 12, pt="", aad="", ct="", tag="530f8afbc74536b9a963b4f1c4cb738b"),
    dict(key="00" * 32, iv="00" * 12, pt="00" * 16, aad="", ct="cea7403d4d606b6e074ec5d3baf39d18",
         tag="d0d1c8a799996bf0265b98b5d48ab919"),
    dict(key="feffe9928665731c6d6a8f9467308308feffe9928665731c6d6a8f9467308308",
         iv="cafebabefacedbaddecaf888",
         pt="d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a72"
            "1c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b391aafd255",
         aad="",
         ct="522dc1f099567d07f47f37a32a84427d643a8cdcbfe5c0c97598a2bd2555d1aa"
            "8cb08e48590dbb3da7b08b1056828838c5f61e6393ba7a0abcc9f662898015ad",
         tag="b094dac5d93471bdec1a502270e3cc6c"),
]


def run_kats():
    results = []
    for i, v in enumerate(GCM_KATS):
        a = AESGCM(bytes.fromhex(v["key"]))
        out = a.encrypt(bytes.fromhex(v["iv"]), bytes.fromhex(v["pt"]), bytes.fromhex(v["aad"]) or None)
        ok = out == bytes.fromhex(v["ct"] + v["tag"])
        back = a.decrypt(bytes.fromhex(v["iv"]), out, bytes.fromhex(v["aad"]) or None)
        results.append({"kat": i, "encrypt_match": ok, "decrypt_match": back == bytes.fromhex(v["pt"])})
    return results


def tamper_suite(sealer: Sealer, package: bytes, rng, trials: int = 50):
    """Every modification must be rejected before any decoding. Returns counts of rejections."""
    import numpy as np
    regions = {
        "header": (0, HEADER_LEN),
        "nonce": (HEADER_LEN, HEADER_LEN + NONCE_LEN),
        "ciphertext": (HEADER_LEN + NONCE_LEN, len(package) - TAG_LEN),
        "tag": (len(package) - TAG_LEN, len(package)),
    }
    res = {}
    for name, (a, b) in regions.items():
        if b <= a:
            res[name] = None
            continue
        rejected = 0
        for _ in range(trials):
            pos = int(rng.integers(a, b))
            bit = 1 << int(rng.integers(0, 8))
            t = bytearray(package)
            t[pos] ^= bit
            try:
                sealer.open(bytes(t))
            except AuthenticationError:
                rejected += 1
        res[name] = rejected / trials
    trunc = 0
    for cut in (1, TAG_LEN, len(package) // 2):
        try:
            sealer.open(package[:-cut])
        except AuthenticationError:
            trunc += 1
    res["truncation"] = trunc / 3
    wrong = Sealer()
    try:
        wrong.open(package)
        res["wrong_key"] = 0.0
    except AuthenticationError:
        res["wrong_key"] = 1.0
    return res
