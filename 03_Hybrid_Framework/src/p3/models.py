"""Unified CNN autoencoder / GAN generator and the training-only discriminator.

One network plays three roles (no duplicated generators):
  CNN          : every block is a 3x3 convolution
  Autoencoder  : encoder E -> 8-bit latent Z -> decoder D
  GAN generator: G = D o Q o E; its prediction X_hat is judged by the discriminator

Decoders are written as a small op list so that the float engine (training) and the
fixed-point engine (deployment, p3.fixedpoint) execute the identical graph:
  ("conv", name, src, dst, act)   act in {"relu", "hardtanh", "none"}
  ("up", src, dst)                nearest-neighbour x2
  ("cat", (src_a, src_b), dst)    channel concatenation
Inputs: "z" (latent, value (2Z-255)/255) and "ctx" (LL context, value (2LL-255)/255).

Correction to Phase 6: the decoder output activation is hardtanh (clamp to [-1, 1])
instead of tanh, so the deployed integer decoder needs no transcendental function.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


class Encoder(nn.Module):
    def __init__(self, in_ch, channels=(16, 32, 32), latent_channels=8, down=2):
        super().__init__()
        ch = list(channels)
        while len(ch) < down + 1:
            ch.append(ch[-1])
        strides = [1] + [2] * down + [1] * (len(ch) - 1 - down)
        layers, c = [], in_ch
        for co, s in zip(ch, strides):
            layers += [nn.Conv2d(c, co, 3, s, 1), nn.ReLU()]
            c = co
        layers += [nn.Conv2d(c, latent_channels, 3, 1, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return torch.tanh(self.net(x))


def quantize_latent(L):
    """Z = round(127.5 (L + 1)) in {0..255}; value fed to decoder (2Z-255)/255 = Z/127.5 - 1.
    Straight-through: forward uses the rounded value, gradient of identity."""
    zc = 127.5 * (L + 1.0)
    z = zc + (torch.round(zc) - zc).detach()
    return z, z / 127.5 - 1.0


class GraphDecoder(nn.Module):
    """Executes an op list; holds the convolutions in a ModuleDict."""

    def __init__(self, ops, convs: dict):
        super().__init__()
        self.ops = ops
        self.convs = nn.ModuleDict(convs)

    def forward(self, z=None, ctx=None, trace: dict | None = None):
        t = {"z": z, "ctx": ctx}
        for op in self.ops:
            if op[0] == "conv":
                _, name, src, dst, act = op
                y = self.convs[name](t[src])
                y = F.relu(y) if act == "relu" else (F.hardtanh(y) if act == "hardtanh" else y)
                t[dst] = y
            elif op[0] == "up":
                t[op[2]] = F.interpolate(t[op[1]], scale_factor=2, mode="nearest")
            elif op[0] == "cat":
                t[op[2]] = torch.cat([t[s] for s in op[1]], 1)
            if trace is not None:
                trace[op[-2] if op[0] == "conv" else op[2]] = t[op[-2] if op[0] == "conv" else op[2]]
        return t["out"]


def build_decoder_a(out_ch, latent_channels=8, channels=(32, 32, 16), up=2):
    """Phase 6 decoder: D1 conv, [up, conv] x up, final conv to 4C bands."""
    ch = list(channels)
    while len(ch) < up + 1:
        ch.append(ch[-1])
    ops, convs, src, c = [], {}, "z", latent_channels
    for i, co in enumerate(ch):
        name = f"d{i+1}"
        convs[name] = nn.Conv2d(c, co, 3, 1, 1)
        ops.append(("conv", name, src, f"h{i+1}", "relu"))
        src, c = f"h{i+1}", co
        if i < up:
            ops.append(("up", src, f"u{i+1}"))
            src = f"u{i+1}"
    convs["out"] = nn.Conv2d(c, out_ch, 3, 1, 1)
    ops.append(("conv", "out", src, "out", "hardtanh"))
    return GraphDecoder(ops, convs)


def build_decoder_b(ctx_ch, out_ch, latent_channels=8, channels=(32, 32, 16), up=2,
                    use_latent=True, ctx_width=16):
    """Architecture B: LL context branch at 32x32 (+ optional latent branch), fused, -> 3C details."""
    convs, ops = {}, []
    convs["c1"] = nn.Conv2d(ctx_ch, ctx_width, 3, 1, 1)
    convs["c2"] = nn.Conv2d(ctx_width, ctx_width, 3, 1, 1)
    ops += [("conv", "c1", "ctx", "g1", "relu"), ("conv", "c2", "g1", "g2", "relu")]
    if use_latent:
        ch = list(channels)
        while len(ch) < up + 1:
            ch.append(ch[-1])
        src, c = "z", latent_channels
        for i, co in enumerate(ch):
            name = f"d{i+1}"
            convs[name] = nn.Conv2d(c, co, 3, 1, 1)
            ops.append(("conv", name, src, f"h{i+1}", "relu"))
            src, c = f"h{i+1}", co
            if i < up:
                ops.append(("up", src, f"u{i+1}"))
                src = f"u{i+1}"
        ops.append(("cat", ("g2", src), "m"))
        cm = ctx_width + c
    else:
        convs["c3"] = nn.Conv2d(ctx_width, 32, 3, 1, 1)
        ops.append(("conv", "c3", "g2", "m", "relu"))
        cm = 32
    convs["f1"] = nn.Conv2d(cm, 16, 3, 1, 1)
    convs["out"] = nn.Conv2d(16, out_ch, 3, 1, 1)
    ops += [("conv", "f1", "m", "f", "relu"), ("conv", "out", "f", "out", "hardtanh")]
    return GraphDecoder(ops, convs)


class WaveletAEGAN(nn.Module):
    """Generator for Architecture A (all 4C bands) or B (3C details given LL)."""

    def __init__(self, C, arch="A", enc_channels=(16, 32, 32), dec_channels=(32, 32, 16),
                 latent_channels=8, latent_down=2, use_latent=True):
        super().__init__()
        self.C, self.arch, self.use_latent = C, arch, use_latent
        self.latent_channels, self.latent_down = latent_channels, latent_down
        if arch == "A":
            self.out_ch = 4 * C
            self.encoder = Encoder(4 * C, enc_channels, latent_channels, latent_down)
            self.decoder = build_decoder_a(4 * C, latent_channels, dec_channels, latent_down)
        else:
            self.out_ch = 3 * C
            self.encoder = Encoder(4 * C, enc_channels, latent_channels, latent_down) if use_latent else None
            self.decoder = build_decoder_b(C, 3 * C, latent_channels, dec_channels, latent_down, use_latent)

    def forward(self, x_enc, ctx=None):
        """x_enc: encoder input (A: 4C normalized bands; B: 4C = details + LL). Returns
        (prediction X_hat, latent integer values z in [0,255] or None)."""
        z_int = z_in = None
        if self.encoder is not None:
            z_int, z_in = quantize_latent(self.encoder(x_enc))
        return self.decoder(z_in, ctx), z_int


class Discriminator(nn.Module):
    """Phase 6: 3x3 stride-2 convs (16, 32, 64) with LeakyReLU 0.2, then a 3x3 stride-1 conv to
    one channel: a 4x4 patch map for 32x32 inputs. Training only."""

    def __init__(self, in_ch, widths=(16, 32, 64)):
        super().__init__()
        layers, c = [], in_ch
        for w in widths:
            layers += [nn.Conv2d(c, w, 3, 2, 1), nn.LeakyReLU(0.2)]
            c = w
        layers += [nn.Conv2d(c, 1, 3, 1, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def lsgan_d_loss(d_real, d_fake):
    return 0.5 * ((d_real - 1) ** 2).mean() + 0.5 * (d_fake ** 2).mean()


def lsgan_g_loss(d_fake):
    return 0.5 * ((d_fake - 1) ** 2).mean()
