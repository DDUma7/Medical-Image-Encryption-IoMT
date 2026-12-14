"""Stage runner for the extended 50-epoch ablation: skip-if-done, continuous export, figures.

Directory layout under ROOT (a NEW Drive folder; earlier results are never overwritten):
  checkpoints/ablation/<kind>_<dataset>_s42/   latest.pt (every epoch), best.pt, training_history.csv
  checkpoints/architecture_A|B/<run_id>/       integrated framework runs (p3.train.Trainer)
  results/ablation_ab/<dataset>/<ABxx>.csv     per-image primary metrics + supporting records
  results/visual/<dataset>/<ABxx>.npz          representation / reconstruction of the first test images
  results/tables/                              CSV + XLSX tables      figures/  PNG + PDF + SVG figures
"""
from __future__ import annotations

import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import ablation as AB
from . import dwt, evaluate
from .codec import Packager
from .config import CHANNELS, Config
from .experiments import Runner, learned_configs

DS_NAMES = {"octmnist": "OCTMNIST", "organamnist": "OrganAMNIST", "tissuemnist": "TissueMNIST",
            "breastmnist": "BreastMNIST", "pneumoniamnist": "PneumoniaMNIST", "dermamnist": "DermaMNIST"}
PRIMARY = ["PSNR (dB)", "SSIM", "Horizontal CC", "Vertical CC", "Diagonal CC", "Information Entropy", "NPCR (%)", "UACI (%)"]
N_VIS = 2


def framework_config(dataset, seed=42, epochs=50, train=5000, val=500):
    """A3 objective with the 12-epoch FAST schedule (3/4/5) scaled proportionally to 50 epochs (12/17/21)."""
    w = round(epochs * 3 / 12); r = round(epochs * 4 / 12); a = epochs - w - r
    return Config(dataset=dataset, seed=seed, mode="pilot", lambda_adv=0.01, pilot_train=train, pilot_val=val,
                  warmup_epochs=w, rate_epochs=r, adv_epochs=a, eval_every=5, val_bytes_subset=64, calib_images=128)


class Study:
    def __init__(self, root, device=None, log=print, hp=None):
        self.root = Path(root)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.log = log
        self.hp = dict(AB.HP, **(hp or {}))
        self.runner = Runner(self.root, device=self.device, log=log)
        self.pk_raw = Packager(self.runner.sealer, use_ccm=False)
        self.pk_ccm = Packager(self.runner.sealer, use_ccm=True, ccm_params=(1, 2, 3))
        self.trainers = {}

    # ------------------------------------------------------------------ paths
    def out_csv(self, ds, cid):
        p = self.root / "results" / "ablation_ab" / ds
        p.mkdir(parents=True, exist_ok=True)
        return p / f"{cid}.csv"

    def vis_path(self, ds, cid):
        p = self.root / "results" / "visual" / ds
        p.mkdir(parents=True, exist_ok=True)
        return p / f"{cid}.npz"

    def done(self, ds, cid):
        return self.out_csv(ds, cid).exists()

    def _save(self, ds, cid, rows, vis=None):
        pd.DataFrame(rows).to_csv(self.out_csv(ds, cid), index=False)
        if vis is not None:
            np.savez_compressed(self.vis_path(ds, cid), **vis)
        self.log(f"saved {ds}/{cid}: {len(rows)} images")
        self.export_tables(quiet=True)

    def evaluator(self, ds, data):
        return AB.AblationEvaluator(ds, CHANNELS[ds], data["test"][0], self.device)

    # ------------------------------------------------------------------ Stage 2: non-neural
    def stage_non_neural(self, ds, data):
        ev = self.evaluator(ds, data)
        x = ev.x[:N_VIS]
        if not self.done(ds, "AB02"):
            self._save(ds, "AB02", ev.ab02(), {"img": x, "rep": np.stack([AB.dwt_rep8(i)[0] for i in x]),
                                                "rec": np.stack([dwt.ihaar2d(dwt.haar2d(i), ev.C) for i in x])})
        if not self.done(ds, "AB05"):
            self._save(ds, "AB05", ev.ab05(), {"img": x, "rep": np.stack([ev.fwd_ccm(i) for i in x]), "rec": x})
        if not self.done(ds, "AB08"):
            rows = ev.ab08(self.pk_raw)
            pk = [self.pk_raw.pack("raw", i.tobytes(), *i.shape) for i in x]
            self._save(ds, "AB08", rows, {"img": x, "stream0": evaluate.body(pk[0]), "rec": x})
            self.runner.nonces.save()

    # ------------------------------------------------------------------ Stage 3/4: learned standalone
    def trainer(self, kind, ds, data):
        key = (kind, ds)
        if key not in self.trainers:
            out = self.root / "checkpoints" / "ablation" / f"{kind}_{ds}_s{self.hp['seed']}"
            tr = AB.AblationTrainer(kind, CHANNELS[ds], data, out, self.device, self.hp, self.log)
            if not (out / "train_summary.json").exists() or tr.epoch < self.hp["epochs"]:
                tr.fit()
            tr.load_best()
            self.trainers[key] = tr
        return self.trainers[key]

    def stage_learned(self, ds, data, which=("AB01", "AB03", "AB07", "AB04", "AB06")):
        ev = None
        for cid in which:
            if self.done(ds, cid):
                continue
            ev = ev or self.evaluator(ds, data)
            tr = self.trainer(AB.NEURAL[cid], ds, data)
            if cid == "AB07":
                rows, Z, recs = ev.ab07(tr)
                vis = {"img": ev.x[:N_VIS], "rep": Z[:N_VIS], "rec": recs[:N_VIS]}
            else:
                rows, reps, recs = ev.learned_map(cid, tr, ccm_after=(cid == "AB06"))
                r = reps[:N_VIS]
                if cid == "AB06":
                    r = np.stack([ev.fwd_ccm(a) for a in r])
                vis = {"img": ev.x[:N_VIS], "rep": r, "rec": recs[:N_VIS]}
            self._save(ds, cid, rows, vis)

    # ------------------------------------------------------------------ Stage 5: integrated framework
    def framework(self, ds, data, name="A3", epochs=None):
        base = framework_config(ds, self.hp["seed"], epochs or self.hp["epochs"])
        cfg = learned_configs(base, (name,))[name]
        art, tr = self.runner.train(cfg, data)
        return cfg, art, tr

    def stage_framework(self, ds, data):
        cfg, art, tr = self.framework(ds, data)
        if not (self.done(ds, "AB09") and self.done(ds, "AB10")):
            ev = self.evaluator(ds, data)
            r9, r10, P, pk = ev.ab09_ab10(art, self.pk_ccm, tr.epoch)
            self._save(ds, "AB09", r9, {"img": ev.x[:N_VIS], "stream0": np.frombuffer(P[0], np.uint8), "rec": ev.x[:N_VIS]})
            self._save(ds, "AB10", r10, {"img": ev.x[:N_VIS], "stream0": evaluate.body(pk[0]), "rec": ev.x[:N_VIS]})
            self.runner.nonces.save()
        # supporting records (sizes, chaos stages, authentication) with the existing, unchanged evaluators
        self.runner.eval_learned("A3", cfg, art, data, self.pk_ccm)
        self.runner.chaos_ablation(cfg, art, data, n=100)
        self.runner.security_tests(cfg, art, data)
        self.runner.nonces.save()

    # ------------------------------------------------------------------ Stage 6: controlled component removal
    def stage_controlled(self, ds, data, names=("A1", "A2", "A4", "A7")):
        for name in names:
            cfg, art, tr = self.framework(ds, data, name)
            self.runner.eval_learned(name, cfg, art, data, self.pk_ccm)
            self.runner.nonces.save()

    def stage_arch_b(self, ds, data):
        cfg, art, tr = self.framework(ds, data, "HB05")
        self.runner.eval_learned("HB05", cfg, art, data, self.pk_ccm)
        self.runner.nonces.save()

    def stage_baselines(self, ds, data):
        self.runner.eval_baselines(ds, data)
        self.runner.nonces.save()

    # ------------------------------------------------------------------ export
    def all_rows(self):
        fs = sorted((self.root / "results" / "ablation_ab").glob("*/*.csv"))
        return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()

    def export_tables(self, quiet=False):
        df = self.all_rows()
        if df.empty:
            return None
        df["psnr"] = df["psnr"].astype(float)
        S = AB.summarize(df)
        order = {c: i for i, c in enumerate(AB.AB_IDS)}
        S = S.sort_values(["dataset", "config"], key=lambda s: s.map(order) if s.name == "config" else s.map(
            {d: i for i, d in enumerate(DS_NAMES)})).reset_index(drop=True)
        tdir = self.root / "results" / "tables"; tdir.mkdir(parents=True, exist_ok=True)
        S.to_csv(tdir / "ablation_primary_all.csv", index=False)
        with pd.ExcelWriter(tdir / "ablation_primary_tables.xlsx") as xw:
            for ds, g in S.groupby("dataset", sort=False):
                t = g[["config", "method"] + PRIMARY + ["n_images", "exact_images", "epochs_completed"]]
                t.to_csv(tdir / f"ablation_primary_{ds}.csv", index=False)
                t.to_excel(xw, sheet_name=DS_NAMES[ds][:31], index=False)
            sup = S[["dataset", "config", "method", "rep_bytes_mean", "package_bytes_mean", "enc_ms_per_img",
                     "dec_ms_per_img", "params", "epochs_completed"]]
            sup.to_excel(xw, sheet_name="Supporting records", index=False)
            sup.to_csv(tdir / "ablation_supporting_records.csv", index=False)
            for m in PRIMARY:
                p = S.pivot(index="config", columns="dataset", values=m)
                p = p[[d for d in DS_NAMES if d in p.columns]]
                p.to_excel(xw, sheet_name=m.replace("(", "").replace(")", "").replace("%", "pct")[:31])
        if not quiet:
            self.log(f"tables written to {tdir}")
        return S

    def training_histories(self):
        rows = []
        for f in (self.root / "checkpoints").rglob("training_history.csv"):
            h = pd.read_csv(f)
            h["run"] = f.parent.name
            rows.append(h)
        if not rows:
            return pd.DataFrame()
        H = pd.concat(rows, ignore_index=True)
        tdir = self.root / "results" / "tables"; tdir.mkdir(parents=True, exist_ok=True)
        H.to_csv(tdir / "training_histories_all.csv", index=False)
        return H

    def runtime_report(self):
        H = self.training_histories()
        if H.empty or "epoch_s" not in H:
            return pd.DataFrame()
        r = H.groupby("run").agg(epochs=("epoch", "max"), mean_epoch_s=("epoch_s", "mean"), total_s=("epoch_s", "sum")).reset_index()
        r.to_csv(self.root / "results" / "tables" / "runtime_measured.csv", index=False)
        return r

    def zip_results(self, name="Paper3_Extended_Ablation_results.zip"):
        out = self.root / name
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for sub in ("results", "figures", "logs", "configs"):
                d = self.root / sub
                if d.exists():
                    for f in d.rglob("*"):
                        if f.is_file():
                            z.write(f, f.relative_to(self.root))
            for f in (self.root / "checkpoints").rglob("*"):
                if f.name in ("training_history.csv", "train_summary.json", "config.json"):
                    z.write(f, f.relative_to(self.root))
        return out


# ====================================================================== figures
def figures(study: Study):
    import matplotlib
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False})
    fdir = study.root / "figures"; fdir.mkdir(exist_ok=True)
    S = study.export_tables(quiet=True)
    if S is None:
        return []
    out = []

    def save(fig, name):
        for e in ("png", "pdf", "svg"):
            fig.savefig(fdir / f"{name}.{e}", dpi=300, bbox_inches="tight")
        plt.close(fig); out.append(name)

    dss = [d for d in DS_NAMES if d in set(S.dataset)]
    cids = [c for c in AB.AB_IDS if c in set(S.config)]
    cols = plt.cm.tab10(np.linspace(0, 1, 10))
    # consolidated bar charts of the six primary metrics (finite values; inf PSNR drawn as a capped bar with label)
    fig, axs = plt.subplots(4, 2, figsize=(7.0, 8.6))
    for ax, m in zip(axs.ravel(), PRIMARY):
        w = 0.8 / max(len(dss), 1)
        for j, ds in enumerate(dss):
            g = S[S.dataset == ds].set_index("config").reindex(cids)
            v = g[m].astype(float).values
            if m == "PSNR (dB)":
                cap = np.nanmax(np.where(np.isfinite(v), v, np.nan)) if np.isfinite(v).any() else 50
                v = np.where(np.isinf(v), cap * 1.15 if np.isfinite(cap) else 60, v)
            ax.bar(np.arange(len(cids)) + (j - (len(dss) - 1) / 2) * w, v, w, color=cols[j], label=DS_NAMES[ds])
        ax.set_xticks(range(len(cids))); ax.set_xticklabels(cids, rotation=45, ha="right")
        ax.set_title(m + (" (exact = top bar, ∞)" if m == "PSNR (dB)" else ""), loc="left")
    axs[0, 0].legend(ncol=3, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.42))
    fig.tight_layout(); save(fig, "AB_primary_metrics_all_datasets")
    # per-dataset visual grids
    for ds in dss:
        vis = {c: np.load(study.vis_path(ds, c)) for c in cids if study.vis_path(ds, c).exists()}
        if not vis:
            continue
        fig, axs = plt.subplots(3, len(vis), figsize=(1.0 * len(vis) + 0.6, 3.3))
        axs = np.atleast_2d(axs)
        for k, (c, v) in enumerate(vis.items()):
            img = v["img"][0]
            def show(ax, a, cmap="gray", vmin=0, vmax=255):
                a = np.asarray(a)
                if a.ndim == 3 and a.shape[0] == 3: ax.imshow(a.transpose(1, 2, 0).astype(np.uint8))
                else: ax.imshow(a.reshape(-1, a.shape[-1]) if a.ndim == 3 else a, cmap=cmap, vmin=vmin, vmax=vmax)
                ax.set_xticks([]); ax.set_yticks([])
            if "rep" in v:
                rep = v["rep"][0]
                if c == "AB07":
                    rep = AB.latent_mosaic(rep)[0]
                elif c == "AB03":
                    rep = AB.mosaic(rep, img.shape[0])
                show(axs[0, k], rep[0] if rep.ndim == 3 and rep.shape[0] not in (3,) else rep)
            else:
                s = v["stream0"]; wdt = 64; h = int(np.ceil(s.size / wdt)); pad = np.zeros(h * wdt, np.uint8); pad[:s.size] = s
                show(axs[0, k], pad.reshape(h, wdt))
            rec = v["rec"][0]
            show(axs[1, k], rec)
            err = np.abs(img.astype(int) - np.asarray(rec).astype(int)).max(0)
            axs[2, k].imshow(err, cmap="magma", vmin=0, vmax=max(1, err.max())); axs[2, k].set_xticks([]); axs[2, k].set_yticks([])
            axs[0, k].set_title(c, fontsize=7.5)
            axs[2, k].set_xlabel(f"max {int(err.max())}", fontsize=6.5)
        axs[0, 0].set_ylabel("representation", fontsize=7); axs[1, 0].set_ylabel("reconstruction", fontsize=7)
        axs[2, 0].set_ylabel("|error|", fontsize=7)
        fig.suptitle(f"{DS_NAMES[ds]}: AB08–AB10 rows show byte streams in rows of 64 bytes (not image-shaped ciphertext)",
                     fontsize=7, y=1.0)
        fig.tight_layout(); save(fig, f"AB_visual_{ds}")
        # histograms and adjacent-pair scatter (horizontal) of representations
        fig, axs = plt.subplots(2, len(vis), figsize=(1.0 * len(vis) + 0.6, 2.4))
        axs = np.atleast_2d(axs)
        for k, (c, v) in enumerate(vis.items()):
            if "rep" in v:
                rep = v["rep"][0]
                if c == "AB07": rep = AB.latent_mosaic(rep)
                elif c == "AB03": rep = AB.mosaic(rep, v["img"][0].shape[0])
                rep = np.asarray(rep); flat = rep.ravel(); M = rep.reshape(-1, rep.shape[-1])
                a, b = M[:, :-1].ravel(), M[:, 1:].ravel()
            else:
                flat = v["stream0"]; m = flat.size // 64; M = flat[:m * 64].reshape(m, 64); a, b = M[:, :-1].ravel(), M[:, 1:].ravel()
            axs[0, k].hist(flat, bins=64, range=(0, 256), color="#4B5563"); axs[0, k].set_title(c, fontsize=7.5)
            axs[1, k].scatter(a, b, s=0.2, color="#2C7A7B"); axs[1, k].set_xlim(0, 255); axs[1, k].set_ylim(0, 255)
            for ax in axs[:, k]: ax.tick_params(labelsize=5)
        axs[0, 0].set_ylabel("histogram", fontsize=7); axs[1, 0].set_ylabel("horizontal pairs", fontsize=7)
        fig.tight_layout(); save(fig, f"AB_hist_corr_{ds}")
    # training convergence (standalone learned configurations)
    H = study.training_histories()
    if not H.empty and "val_l1" in H:
        fig, axs = plt.subplots(1, 4, figsize=(7.0, 1.9), sharey=False)
        for ax, kind in zip(axs, ["cnn_spatial", "cnn_wavelet", "gan_spatial", "ae_spatial"]):
            for j, ds in enumerate(dss):
                h = H[H.run == f"{kind}_{ds}_s{study.hp['seed']}"]
                if len(h):
                    ax.plot(h.epoch, h.val_l1, color=cols[j], lw=1, label=DS_NAMES[ds])
            ax.set_title({"cnn_spatial": "AB01 CNN", "cnn_wavelet": "AB03 CNN+DWT", "gan_spatial": "AB04 GAN",
                          "ae_spatial": "AB07 AE"}[kind], loc="left"); ax.set_xlabel("epoch")
        axs[0].set_ylabel("validation L1"); axs[0].legend(frameon=False, fontsize=6)
        fig.tight_layout(); save(fig, "AB_training_convergence")
    # supporting: representation / package size and time
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.3))
    for j, ds in enumerate(dss):
        g = S[S.dataset == ds].set_index("config").reindex(cids)
        axs[0].plot(range(len(cids)), g["rep_bytes_mean"] / (CHANNELS[ds] * 4096) * 100, "o-", color=cols[j], ms=3, lw=1, label=DS_NAMES[ds])
        axs[1].plot(range(len(cids)), g["enc_ms_per_img"] + g["dec_ms_per_img"], "o-", color=cols[j], ms=3, lw=1)
    for ax in axs: ax.set_xticks(range(len(cids))); ax.set_xticklabels(cids, rotation=45, ha="right")
    axs[0].set_ylabel("stored bytes, % of raw"); axs[1].set_ylabel("enc. + dec. ms / image"); axs[1].set_yscale("log")
    axs[0].legend(frameon=False, fontsize=6, ncol=2)
    fig.tight_layout(); save(fig, "AB_supporting_size_time")
    return out
