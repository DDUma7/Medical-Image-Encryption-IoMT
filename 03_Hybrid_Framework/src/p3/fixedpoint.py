"""Deterministic fixed-point decoder (the only network that must be bit-identical at both ends).

Why: residual coding is exact only if sender and receiver compute the same integer
prediction W_hat. Floating-point inference does not guarantee this across devices or
library versions; a 1-ulp change flips some rounded coefficients. Your
`rounding_and_gcm_output.txt` measured flips in up to 4% of images at 1-16 ulp.

Number format
  Every activation tensor t is an integer tensor with an implied scale:
      real(t) = t_int * scale_t,  scale_t = 2^-f_t      (hidden tensors)
      real(z) = z_int / 255, z_int = 2Z - 255           (latent input)
      real(ctx) = c_int / 255, c_int = 2LL - 255         (Architecture B context)
  Conv with input scale s_in: w' = w * s_in is quantized as w_int = round(w' 2^fw),
  b_int = round(b 2^fw), so acc = sum w_int x_int + b_int has scale 2^-fw.
  Output: y_int = floor((acc + 2^(sh-1)) / 2^sh), sh = fw - f_out (round half up), then
  ReLU / saturation to [-(2^(B-1)-1), 2^(B-1)-1]; the final hardtanh clamps to [-2^fo, 2^fo].

Exactness of the arithmetic
  All quantities are integers. A static bound per layer,
      |acc| <= max|x_int| * max_o sum_{c,u,v} |w_int[o,c,u,v]| + max|b_int|,
  is checked to be < 2^52 when the model is frozen. Every partial sum is then an integer
  of magnitude < 2^53, which float64 represents exactly, so a float64 convolution returns
  the exact integer result in ANY summation order, on CPU or GPU. Division by 2^sh and
  floor are exact in float64 as well. A pure numpy int64 reference engine cross-checks it.

Prediction from the output tensor o (scale 2^-fo), round half up, then band clipping:
  LL-type: W_hat = floor(((o + 2^fo) * 255 + 2^fo) / 2^(fo+1))      (= round(127.5 (x+1)))
  LH/HL:   W_hat = floor((255 o + 2^(fo-1)) / 2^fo)
  HH:      W_hat = floor((510 o + 2^(fo-1)) / 2^fo)
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
import torch
import torch.nn.functional as F

from .rate import BAND_LIMITS

EXACT_LIMIT = 2.0 ** 52


class IntDecoder:
    def __init__(self, ops, qconvs, fracs, act_bits, types):
        self.ops = ops
        self.q = qconvs           # name -> dict(w int64 array, b int64, fw, fin, fout, sh, act)
        self.fracs = fracs        # tensor name -> f (None for 1/255 inputs)
        self.act_bits = act_bits
        self.types = list(types)
        self.fo = fracs["out"]

    # ------------------------------------------------------------ freezing
    @staticmethod
    def from_float(decoder, calib_inputs, types, weight_bits=12, act_bits=16):
        """decoder: GraphDecoder; calib_inputs: list of (z, ctx) float tensors (values as fed in
        training). Chooses power-of-two scales from calibration maxima."""
        amax = {}
        with torch.no_grad():
            for z, ctx in calib_inputs:
                tr = {}
                decoder(z, ctx, trace=tr)
                for k, v in tr.items():
                    amax[k] = max(amax.get(k, 0.0), float(v.abs().max()))
        qmax = (1 << (act_bits - 1)) - 1
        wq = (1 << (weight_bits - 1)) - 1
        fracs = {"z": None, "ctx": None}
        qconvs = {}

        def f_for(m):
            return int(math.floor(math.log2(qmax / max(m, 1e-12))))

        for op in decoder.ops:
            if op[0] == "conv":
                _, name, src, dst, act = op
                conv = decoder.convs[name]
                s_in = (1.0 / 255.0) if fracs[src] is None else 2.0 ** (-fracs[src])
                w = conv.weight.detach().double().cpu().numpy() * s_in
                b = conv.bias.detach().double().cpu().numpy()
                fw = int(math.floor(math.log2(wq / max(np.abs(w).max(), 1e-12))))
                w_int = np.round(w * 2.0 ** fw).astype(np.int64)
                b_int = np.round(b * 2.0 ** fw).astype(np.int64)
                fout = min(f_for(amax[dst]) if act != "hardtanh" else act_bits - 2, fw)
                if act == "hardtanh":
                    fout = min(act_bits - 2, fw)      # [-1,1] needs 1 integer bit + sign
                fracs[dst] = fout
                qconvs[name] = dict(w=w_int, b=b_int, fw=fw, fout=fout, sh=fw - fout, act=act, src=src, dst=dst)
            elif op[0] == "up":
                fracs[op[2]] = fracs[op[1]]
            elif op[0] == "cat":
                fracs[op[2]] = min(fracs[s] for s in op[1])
        dec = IntDecoder(decoder.ops, qconvs, fracs, act_bits, types)
        dec.check_bounds()
        return dec

    def check_bounds(self):
        qmax = (1 << (self.act_bits - 1)) - 1
        report = {}
        for name, q in self.q.items():
            xmax = 255 if self.fracs[q["src"]] is None else qmax
            bound = xmax * np.abs(q["w"]).sum(axis=(1, 2, 3)).max() + np.abs(q["b"]).max()
            report[name] = float(bound)
            if bound >= EXACT_LIMIT:
                raise OverflowError(f"layer {name}: accumulator bound {bound:.3g} >= 2^52")
        self.bound_report = report
        return report

    # ------------------------------------------------------------ execution
    def _requant(self, acc, sh, act, xp):
        qmax = (1 << (self.act_bits - 1)) - 1
        if sh > 0:
            y = xp.floor((acc + 2.0 ** (sh - 1)) / 2.0 ** sh) if xp is torch else (acc + (1 << (sh - 1))) >> sh
        elif sh < 0:
            y = acc * (2 ** (-sh))
        else:
            y = acc
        if act == "relu":
            lo, hi = 0, qmax
        elif act == "hardtanh":
            lo, hi = -(1 << self.fo), (1 << self.fo)
        else:
            lo, hi = -qmax, qmax
        return xp.clamp(y, lo, hi) if xp is torch else np.clip(y, lo, hi)

    def run_torch(self, z_int=None, c_int=None, device="cpu"):
        """z_int: (N, Cz, h, w) integer tensor 2Z-255; c_int: (N, C, 32, 32) integer 2LL-255."""
        t = {"z": None if z_int is None else z_int.to(device, torch.float64),
             "ctx": None if c_int is None else c_int.to(device, torch.float64)}
        for op in self.ops:
            if op[0] == "conv":
                q = self.q[op[1]]
                w = torch.from_numpy(q["w"].astype(np.float64)).to(device)
                b = torch.from_numpy(q["b"].astype(np.float64)).to(device)
                acc = F.conv2d(t[q["src"]], w, b, padding=1)
                t[q["dst"]] = self._requant(acc, q["sh"], q["act"], torch)
            elif op[0] == "up":
                t[op[2]] = t[op[1]].repeat_interleave(2, -2).repeat_interleave(2, -1)
            elif op[0] == "cat":
                f = self.fracs[op[2]]
                parts = []
                for s in op[1]:
                    d = self.fracs[s] - f
                    parts.append(t[s] if d == 0 else torch.floor((t[s] + 2.0 ** (d - 1)) / 2.0 ** d))
                t[op[2]] = torch.cat(parts, 1)
        return t["out"].to(torch.int64)

    def run_numpy(self, z_int=None, c_int=None):
        """Pure int64 reference engine (im2col)."""
        t = {"z": None if z_int is None else np.asarray(z_int, np.int64),
             "ctx": None if c_int is None else np.asarray(c_int, np.int64)}
        for op in self.ops:
            if op[0] == "conv":
                q = self.q[op[1]]
                x = t[q["src"]]
                N, Ci, H, W = x.shape
                xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
                cols = np.stack([xp[:, :, u:u + H, v:v + W] for u in range(3) for v in range(3)], 2)
                cols = cols.reshape(N, Ci * 9, H * W)                          # (N, Ci*9, HW)
                wmat = q["w"].reshape(q["w"].shape[0], Ci, 9).reshape(q["w"].shape[0], Ci * 9)
                acc = np.einsum("ok,nkp->nop", wmat, cols).reshape(N, -1, H, W) + q["b"][None, :, None, None]
                t[q["dst"]] = self._requant(acc, q["sh"], q["act"], np)
            elif op[0] == "up":
                t[op[2]] = t[op[1]].repeat(2, -2).repeat(2, -1)
            elif op[0] == "cat":
                f = self.fracs[op[2]]
                parts = []
                for s in op[1]:
                    d = self.fracs[s] - f
                    parts.append(t[s] if d == 0 else (t[s] + (1 << (d - 1))) >> d)
                t[op[2]] = np.concatenate(parts, 1)
        return t["out"]

    # ------------------------------------------------------------ prediction
    def predict_bands(self, out):
        """Integer output (N, K, h, w) -> clipped integer band predictions W_hat (int64)."""
        fo = self.fo
        is_t = isinstance(out, torch.Tensor)
        o = out.to(torch.int64) if is_t else np.asarray(out, np.int64)
        lib = torch if is_t else np
        types = self.types
        res = []
        for k, ty in enumerate(types):
            ok = o[:, k]
            if ty == 0:
                v = ((ok + (1 << fo)) * 255 + (1 << fo)) >> (fo + 1)
            elif ty == 1:
                v = (255 * ok + (1 << (fo - 1))) >> fo
            else:
                v = (510 * ok + (1 << (fo - 1))) >> fo
            lo, hi = BAND_LIMITS[ty]
            res.append(lib.clamp(v, lo, hi) if is_t else np.clip(v, lo, hi))
        return lib.stack(res, 1) if is_t else np.stack(res, 1)

    def digest(self) -> bytes:
        h = hashlib.sha256()
        for name in sorted(self.q):
            q = self.q[name]
            h.update(name.encode())
            h.update(q["w"].tobytes())
            h.update(q["b"].tobytes())
            h.update(np.array([q["fw"], q["fout"], q["sh"]], np.int64).tobytes())
        h.update(repr(self.ops).encode())
        h.update(np.array(self.types, np.int64).tobytes())
        return h.digest()

    def state(self):
        return {"ops": self.ops, "q": self.q, "fracs": self.fracs, "act_bits": self.act_bits, "types": self.types}

    @staticmethod
    def from_state(s):
        d = IntDecoder(s["ops"], s["q"], s["fracs"], s["act_bits"], s["types"])
        d.check_bounds()
        return d
