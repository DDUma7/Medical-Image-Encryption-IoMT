"""Aggregate per-image results into seed summaries, comparison tables, statistics and figures.
Every number is read from result files written by p3.experiments."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import stats


def load_all(root):
    root = Path(root) / "results" / "per_image_metrics"
    frames = []
    for f in root.rglob("*.csv"):
        df = pd.read_csv(f)
        if "config" not in df:
            continue
        if "seed" not in df:
            df["seed"] = -1                                # deterministic baselines
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def seed_summary(df):
    g = df.groupby(["dataset", "config", "seed"])
    s = g.agg(n=("package_bytes", "size"), mean_bytes=("package_bytes", "mean"),
              sd_bytes=("package_bytes", "std"), bpp=("bpp", "mean"), exact_rate=("exact", "mean"),
              max_abs_err=("max_abs_err", "max")).reset_index()
    s["exact_rate"] *= 100
    return s


def comparison_table(df):
    s = seed_summary(df)
    t = s.groupby(["dataset", "config"]).agg(mean_bytes=("mean_bytes", "mean"),
                                             seed_sd=("mean_bytes", "std"), bpp=("bpp", "mean"),
                                             exact_rate=("exact_rate", "min"), seeds=("seed", "nunique")).reset_index()
    raw = t[t.config == "raw"].set_index("dataset")["mean_bytes"]
    t["vs_raw_pct"] = 100 * (1 - t["mean_bytes"] / t["dataset"].map(raw))
    best_conv = t[t.config.isin(["zlib", "png", "webp", "j2k", "jpegls", "jpegxl", "dwt_ec", "med"])] \
        .groupby("dataset")["mean_bytes"].min()
    t["vs_best_conventional_pct"] = 100 * (t["mean_bytes"] / t["dataset"].map(best_conv) - 1)
    return t.sort_values(["dataset", "mean_bytes"])


def paired_comparison(df, dataset, a, b, margin_pct=1.0):
    """a - b on package bytes: seed-level t, hierarchical bootstrap, per-seed Wilcoxon, TOST."""
    d = df[df.dataset == dataset]
    A = d[d.config == a].set_index(["seed", "index"])["package_bytes"]
    B_ = d[d.config == b]
    if (B_["seed"] == -1).all():                               # baseline: same for every seed
        B_ = pd.concat([B_.assign(seed=s) for s in A.index.get_level_values(0).unique()])
    B = B_.set_index(["seed", "index"])["package_bytes"]
    j = pd.concat([A.rename("a"), B.rename("b")], axis=1, join="inner")
    seeds = sorted(j.index.get_level_values(0).unique())
    diff_by_seed = {s: (j.loc[s, "a"] - j.loc[s, "b"]).values for s in seeds}
    sm_a = [j.loc[s, "a"].mean() for s in seeds]
    sm_b = [j.loc[s, "b"].mean() for s in seeds]
    out = {"dataset": dataset, "a": a, "b": b, "seeds": len(seeds), "n_images": int(len(j) / max(len(seeds), 1)),
           "mean_a": float(np.mean(sm_a)), "mean_b": float(np.mean(sm_b))}
    out["pct_diff"] = 100 * (out["mean_a"] / out["mean_b"] - 1)
    if len(seeds) > 1:
        out.update({f"seed_{k}": v for k, v in stats.paired_t_seed_level(sm_a, sm_b).items()})
    e, lo, hi = stats.hierarchical_bootstrap_ci(diff_by_seed, n_boot=2000)
    out.update(boot_mean=e, boot_lo=lo, boot_hi=hi)
    out["wilcoxon_p_per_seed"] = json.dumps({int(s): stats.wilcoxon_paired(j.loc[s, "a"], j.loc[s, "b"])["p"] for s in seeds})
    alld = np.concatenate(list(diff_by_seed.values()))
    out.update({f"tost_{k}": v for k, v in stats.tost_paired(alld, margin_pct / 100 * out["mean_b"]).items()})
    return out


PRIMARY = [("A2", "A1"), ("A3", "A2"), ("A4", "A1"), ("A3", "A4"), ("A3", "A7"), ("HB04", "A2"),
           ("HB04", "HB02"), ("HB05", "HB04"), ("A3", "webp"), ("A3", "jpegxl"), ("HB04", "jpegxl"),
           ("A3", "PR03")]


def all_comparisons(df, margin_pct=1.0, pairs=PRIMARY):
    rows = []
    for ds in sorted(df.dataset.unique()):
        cfgs = set(df[df.dataset == ds].config)
        for a, b in pairs:
            if a in cfgs and b in cfgs:
                rows.append(paired_comparison(df, ds, a, b, margin_pct))
    out = pd.DataFrame(rows)
    if "seed_p" in out:
        valid = out["seed_p"].dropna()
        adj = stats.holm({i: p for i, p in valid.items()})
        out["seed_p_holm"] = out.index.map(adj)
    return out


def factorial_table(df):
    s = seed_summary(df)
    rows = []
    for ds in s.dataset.unique():
        m = s[(s.dataset == ds) & s.config.isin(["A1", "A2", "A3", "A4"])].groupby("config")["mean_bytes"].mean()
        if set(m.index) == {"A1", "A2", "A3", "A4"}:
            rows.append({"dataset": ds, **stats.factorial_2x2(m.to_dict())})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ figures
def fig_payload(t, path):
    import matplotlib.pyplot as plt
    dss = list(t.dataset.unique())
    fig, axes = plt.subplots(1, len(dss), figsize=(4.2 * len(dss), 4), squeeze=False)
    for ax, ds in zip(axes[0], dss):
        d = t[t.dataset == ds].sort_values("mean_bytes")
        colors = ["#3b6ea8" if c in ("raw", "zlib", "png", "webp", "j2k", "jpegls", "jpegxl", "dwt_ec", "med", "paper2_chaos")
                  else "#c0504d" for c in d.config]
        ax.barh(d.config, d.mean_bytes, xerr=d.seed_sd.fillna(0), color=colors)
        ax.set_title(ds)
        ax.set_xlabel("Mean package bytes per image (incl. 42 B framing)")
        ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    fig.savefig(Path(path).with_suffix(".pdf"))
    plt.close(fig)


def fig_factorial(s, path):
    import matplotlib.pyplot as plt
    dss = sorted(s.dataset.unique())
    fig, axes = plt.subplots(1, len(dss), figsize=(3.6 * len(dss), 3.4), squeeze=False)
    for ax, ds in zip(axes[0], dss):
        d = s[(s.dataset == ds)]
        for gan, ls in ((False, "-"), (True, "--")):
            cs = ["A1", "A2"] if not gan else ["A4", "A3"]
            m = [d[d.config == c].mean_bytes.mean() for c in cs]
            e = [d[d.config == c].mean_bytes.std() for c in cs]
            ax.errorbar([0, 1], m, yerr=e, ls=ls, marker="o", capsize=3, label="GAN on" if gan else "GAN off")
        ax.set_xticks([0, 1], ["rate off", "rate on"])
        ax.set_title(ds)
        ax.set_ylabel("Mean package bytes")
    axes[0][0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    fig.savefig(Path(path).with_suffix(".pdf"))
    plt.close(fig)


def fig_history(history_csv, path, title=""):
    import matplotlib.pyplot as plt
    h = pd.read_csv(history_csv)
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))
    ax[0].plot(h.epoch, h.pred, label="train"); ax[0].plot(h.epoch, h.val_pred, label="val")
    ax[0].set_title("Prediction L1 (normalized)"); ax[0].legend()
    ax[1].plot(h.epoch, h.bps_est, label="train"); ax[1].plot(h.epoch, h.val_bps_est, label="val")
    ax[1].set_title("Estimated bits per sample")
    if "val_coded_bytes" in h:
        v = h.dropna(subset=["val_coded_bytes"])
        ax[2].plot(v.epoch, v.val_coded_bytes, "o-")
    ax[2].set_title("Validation coded bytes (real coder)")
    for a in ax:
        a.set_xlabel("epoch")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def fig_pipeline(art, img, path):
    """Internal stages of Architecture A for one image (all from the real codec)."""
    import matplotlib.pyplot as plt
    import torch
    from .codec import LearnedCodec, forward_transform
    from .rate import normalize
    codec = LearnedCodec(art)
    W = forward_transform(img, art.domain)
    Z = codec._encode_latent(normalize(torch.from_numpy(W[None]), art.types))
    W_hat = codec._predict(Z)
    R = W - W_hat
    pt, _ = codec.encode(img)
    fig, ax = plt.subplots(2, 6, figsize=(16, 5.6))
    ax[0, 0].imshow(img[0], cmap="gray", vmin=0, vmax=255); ax[0, 0].set_title("I0 original (ch 0)")
    for k, nm in enumerate(["LL", "LH", "HL", "HH"]):
        lim = 255 if k == 0 else max(8, np.percentile(np.abs(W[k]), 99))
        ax[0, k + 1].imshow(W[k], cmap="gray" if k == 0 else "RdBu_r", vmin=0 if k == 0 else -lim, vmax=lim)
        ax[0, k + 1].set_title(f"W {nm}")
    ax[0, 5].imshow(Z[0], cmap="viridis"); ax[0, 5].set_title(f"latent Z ch0 {Z.shape}")
    for k, nm in enumerate(["LL", "LH", "HL", "HH"]):
        lim = max(4, np.percentile(np.abs(R[k]), 99))
        ax[1, k].imshow(R[k], cmap="RdBu_r", vmin=-lim, vmax=lim); ax[1, k].set_title(f"residual {nm}")
    b = np.frombuffer(pt, np.uint8)
    ax[1, 4].hist(b, bins=256, range=(0, 256)); ax[1, 4].set_title(f"plaintext bytes ({len(b)})")
    rec = codec.decode(pt)
    ax[1, 5].imshow(np.abs(rec.astype(int) - img.astype(int))[0], cmap="gray", vmin=0, vmax=1)
    ax[1, 5].set_title(f"|I4 - I0| max = {np.abs(rec.astype(int) - img.astype(int)).max()}")
    for a in ax.ravel():
        if a is not ax[1, 4]:
            a.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
