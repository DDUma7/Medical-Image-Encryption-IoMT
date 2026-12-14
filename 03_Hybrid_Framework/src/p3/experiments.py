"""Experiment orchestration: training, freezing, test evaluation, ablations, crypto tests.

Every result file is written once and skipped on re-run, so a disconnected Colab session
resumes where it stopped. Outputs are per (dataset, seed, config) CSV/JSON files under
results/, aggregated by p3.report.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import aead, evaluate
from .codec import (Artifact, BaselineCodec, LearnedCodec, Packager, Paper1StyleCodec, Paper2ChaosCodec,
                    residual_banks)
from .config import Config, architecture_b_configs, factorial_configs, pilot_schedule
from .train import Trainer

BASELINES = ["raw", "zlib", "png", "webp", "j2k", "jpegls", "jpegxl", "dwt_ec", "med"]


def learned_configs(base: Config, which=("A1", "A2", "A3", "A4", "A7", "LAT4", "LAT16", "PR03",
                                         "HB02", "HB03", "HB04", "HB05")):
    cfgs = dict(factorial_configs(base))
    cfgs["A7"] = cfgs["A3"].replace(name="A7", domain="spatial")                      # spatial control
    cfgs["LAT4"] = cfgs["A3"].replace(name="LAT4", latent_down=3)                     # 8 x 4 x 4 latent
    cfgs["LAT16"] = cfgs["A3"].replace(name="LAT16", latent_down=1, enc_channels=(16, 32),
                                       dec_channels=(32, 16))                         # 8 x 16 x 16 latent
    cfgs["PR03"] = cfgs["A1"].replace(name="PR03", latent_down=1, enc_channels=(16, 32),
                                      dec_channels=(32, 16))                          # Paper 1 payload format
    cfgs.update(architecture_b_configs(base))
    return {k: v for k, v in cfgs.items() if k in which}


class Runner:
    def __init__(self, root, device=None, log=print, test_limit=0, n_crypto=50, timing_reps=100):
        self.root = Path(root)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.log = log
        self.test_limit = test_limit           # 0 = full official test split
        self.n_crypto, self.timing_reps = n_crypto, timing_reps
        self.nonces = aead.NonceManager(self.root / "keys" / "nonce_state.json")
        key_file = self.root / "keys" / "experiment_aes256.key"
        if key_file.exists():
            key = key_file.read_bytes()
        else:
            key_file.parent.mkdir(parents=True, exist_ok=True)
            key = aead.AESGCM.generate_key(bit_length=256)
            key_file.write_bytes(key)
        self.sealer = aead.Sealer(key, self.nonces)

    # ------------------------------------------------------------ paths
    def rdir(self, *parts):
        p = self.root.joinpath("results", *parts)
        p.mkdir(parents=True, exist_ok=True)
        return p

    def _test(self, data):
        x = data["test"][0]
        return x[: self.test_limit] if self.test_limit else x

    # ------------------------------------------------------------ training
    def train(self, cfg: Config, data):
        arch_dir = "architecture_A" if cfg.arch == "A" else "architecture_B"
        out = self.root / "checkpoints" / arch_dir / cfg.run_id()
        done = out / "train_summary.json"
        tr = Trainer(cfg, data, out, self.device, self.log)
        if not done.exists():
            tr.fit()
        art_path = out / "artifact_best.pt"
        if art_path.exists():
            tr.load_best()
        art = tr.freeze()                    # re-freeze from best weights (deterministic calibration)
        art.save(self.root / "models" / f"{cfg.run_id()}.pt")
        return art, tr

    # ------------------------------------------------------------ evaluation
    def eval_learned(self, name, cfg, art, data, packager, codec_cls=LearnedCodec):
        out = self.rdir("per_image_metrics", cfg.dataset, f"seed{cfg.seed}") / f"{name}.csv"
        if out.exists():
            return pd.read_csv(out)
        x = self._test(data)
        codec = codec_cls(art, device="cpu")
        cid = "arch_a" if cfg.arch == "A" else ("arch_b" if cfg.use_latent else "arch_b_nolatent")
        if codec_cls is Paper1StyleCodec:
            cid = "paper1_m4"
        t0 = time.time()
        pts = codec.encode_batch(x) if codec_cls is LearnedCodec else [codec.encode(im)[0] for im in x]
        t_enc = time.time() - t0
        pkgs = [packager.pack(cid, pt, *im.shape, art.model_id()) for pt, im in zip(pts, x)]
        t0 = time.time()
        pts2 = [packager.unpack(p, art.model_id())[1] for p in pkgs]
        recs = codec.decode_batch(pts2) if codec_cls is LearnedCodec else [codec.decode(p) for p in pts2]
        t_dec = time.time() - t0
        rows = []
        for i, (im, rec, pkg, pt) in enumerate(zip(x, recs, pkgs, pts)):
            r = {"dataset": cfg.dataset, "seed": cfg.seed, "config": name, "index": i, "raw_bytes": im.size,
                 "plaintext_bytes": len(pt), "package_bytes": len(pkg), "framing_bytes": aead.OVERHEAD,
                 "bpp": 8 * len(pkg) / (im.shape[1] * im.shape[2]), "bpcs": 8 * len(pkg) / im.size}
            r.update(evaluate.recon_metrics(im, rec))
            rows.append(r)
        df = pd.DataFrame(rows)
        # component breakdown on a subset with the per-image path
        sub = LearnedCodec(art) if codec_cls is LearnedCodec else codec
        br = [sub.encode(im)[1] for im in x[:200]]
        meta = {"batched_encode_s_per_img": t_enc / len(x), "batched_decode_s_per_img": t_dec / len(x),
                "deploy_bytes": art.deploy_bytes(), "model_id": art.model_id().hex(),
                "breakdown_mean": pd.DataFrame(br).mean(numeric_only=True).to_dict(),
                "bound_report": art.int_decoder.bound_report}
        df.to_csv(out, index=False)
        out.with_suffix(".json").write_text(json.dumps(meta, indent=2, default=float))
        if not df["exact"].all():
            self.log(f"!! {name} {cfg.dataset} seed {cfg.seed}: {int((~df['exact']).sum())} NON-EXACT images")
        return df

    def eval_baselines(self, dataset, data, names=BASELINES):
        rows_all = []
        x = self._test(data)
        pk = Packager(self.sealer, use_ccm=False)
        for name in names + ["paper2_chaos"]:
            out = self.rdir("per_image_metrics", dataset, "baselines") / f"{name}.csv"
            if out.exists():
                rows_all.append(pd.read_csv(out))
                continue
            try:
                codec = Paper2ChaosCodec() if name == "paper2_chaos" else BaselineCodec(name)
                rows = evaluate.evaluate_codec(name, codec, pk, x, name, decode=True)
            except Exception as ex:
                self.log(f"baseline {name} unavailable: {ex}")
                continue
            df = pd.DataFrame(rows)
            df.insert(0, "dataset", dataset)
            df.to_csv(out, index=False)
            rows_all.append(df)
            if "exact" in df and not df["exact"].all():
                self.log(f"!! baseline {name}: non-exact images")
        return pd.concat(rows_all) if rows_all else pd.DataFrame()

    def chaos_ablation(self, cfg, art, data, n=200):
        """CH0 payload->AES; CH1 payload->CCM->AES; CH2 payload->Logistic->CCM->AES (same model)."""
        out = self.rdir("ablation_results", cfg.dataset, f"seed{cfg.seed}") / "chaos_ablation.csv"
        if out.exists():
            return pd.read_csv(out)
        codec = LearnedCodec(art)
        x = self._test(data)[:n]
        rows = []
        for tag, ccm_on, log_on in (("CH0", False, False), ("CH1", True, False), ("CH2", True, True)):
            pk = Packager(self.sealer, ccm_on, cfg.ccm_params, log_on)
            tim = evaluate.time_codec(codec, pk, x, "arch_a", art.model_id(), learned=True,
                                      warmup=5, reps=min(self.timing_reps, len(x)))
            crypto = pd.DataFrame(evaluate.crypto_diagnostics(
                codec, x, "arch_a", art.model_id(), lambda s, c=ccm_on, l=log_on: Packager(s, c, cfg.ccm_params, l),
                np.random.default_rng(cfg.seed), n=min(self.n_crypto, len(x))))
            ex = evaluate.evaluate_codec(tag, codec, pk, x, "arch_a", art.model_id(), learned=True)
            r = {"variant": tag, "mean_package_bytes": float(np.mean([e["package_bytes"] for e in ex])),
                 "all_exact": all(e["exact"] for e in ex), "encrypt_ms": tim["encrypt"]["mean_ms"],
                 "decrypt_ms": tim["decrypt"]["mean_ms"], "mean_chaos_enc_ms": 1e3 * np.mean([e.get("enc_chaos_s", 0) for e in ex])}
            r.update(crypto.mean(numeric_only=True).add_prefix("crypto_").to_dict())
            rows.append(r)
        df = pd.DataFrame(rows)
        df.to_csv(out, index=False)
        return df

    def security_tests(self, cfg, art, data):
        out = self.rdir("security_tests", cfg.dataset, f"seed{cfg.seed}") / "security.json"
        if out.exists():
            return json.loads(out.read_text())
        codec = LearnedCodec(art)
        pk = Packager(self.sealer, True, cfg.ccm_params)
        img = self._test(data)[0]
        pt, _ = codec.encode(img)
        pkg = pk.pack("arch_a", pt, *img.shape, art.model_id())
        rng = np.random.default_rng(cfg.seed)
        res = {"kats": aead.run_kats(), "tamper": aead.tamper_suite(self.sealer, pkg, rng, 100)}
        try:
            pk.unpack(pkg, expected_model_id=b"\xff\xff\xff\xff")
            res["model_mismatch_rejected"] = False
        except ValueError:
            res["model_mismatch_rejected"] = True
        res["nonces_issued_this_session"] = len(self.nonces.issued)
        res["nonce_duplicates"] = 0                              # NonceManager raises on any duplicate
        res["cross_device"] = evaluate.cross_device_check(art, self._test(data)[:64])
        self.nonces.save()
        out.write_text(json.dumps(res, indent=2, default=str))
        return res

    # ------------------------------------------------------------ validation-only hyperparameter sweep
    def sweep(self, cfg: Config, data, param: str, values):
        """Train cfg with each value of `param`; return best VALIDATION coded bytes per value.
        The test split is never touched, so the choice can be frozen before final runs."""
        rows = []
        for v in values:
            c = cfg.replace(**{param: v, "name": f"{cfg.name}_{param}{v}"})
            _, tr = self.train(c, data)
            rows.append({"param": param, "value": v, "val_coded_bytes": tr.best["bytes"],
                         "best_epoch": tr.best["epoch"]})
        df = pd.DataFrame(rows)
        df.to_csv(self.rdir("ablation_results", cfg.dataset, f"seed{cfg.seed}") / f"sweep_{cfg.name}_{param}.csv",
                  index=False)
        return df

    # ------------------------------------------------------------ one dataset, one seed
    def run(self, cfg_base: Config, data, which=None, chaos_ablation=True):
        which = which or list(learned_configs(cfg_base))
        cfgs = learned_configs(cfg_base, which)
        results = {}
        pk = Packager(self.sealer, cfg_base.ccm, cfg_base.ccm_params, cfg_base.logistic)
        for name, cfg in cfgs.items():
            self.log(f"=== {cfg.dataset} seed {cfg.seed}: {name}")
            art, tr = self.train(cfg, data)
            codec_cls = Paper1StyleCodec if name == "PR03" else LearnedCodec
            results[name] = self.eval_learned(name, cfg, art, data, pk, codec_cls)
            if name == "A3":
                if chaos_ablation:
                    self.chaos_ablation(cfg, art, data)
                self.security_tests(cfg, art, data)
            self.nonces.save()
        return results
