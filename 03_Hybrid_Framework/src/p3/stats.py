"""Statistics for paired, multi-seed comparisons (Phase 7 §10, made concrete).

Primary unit for learned-vs-learned claims: the seed-level mean (S = 3 seeds).
Image-level paired tests describe one trained model on the same test images; they are
not independent replications and are reported as such.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def paired_bootstrap_ci(diff, n_boot=10000, alpha=0.05, seed=0):
    d = np.asarray(diff, np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, (n_boot, d.size))
    m = d[idx].mean(1)
    return float(d.mean()), float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2))


def hierarchical_bootstrap_ci(diff_by_seed: dict, n_boot=5000, alpha=0.05, seed=0):
    """diff_by_seed: seed -> per-image paired differences. Resample seeds, then images."""
    rng = np.random.default_rng(seed)
    keys = list(diff_by_seed)
    arrs = [np.asarray(diff_by_seed[k], np.float64) for k in keys]
    est = float(np.mean([a.mean() for a in arrs]))
    boots = np.empty(n_boot)
    for b in range(n_boot):
        ks = rng.integers(0, len(arrs), len(arrs))
        boots[b] = np.mean([arrs[k][rng.integers(0, arrs[k].size, arrs[k].size)].mean() for k in ks])
    return est, float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def wilcoxon_paired(a, b):
    a, b = np.asarray(a), np.asarray(b)
    d = a - b
    if np.allclose(d, 0):
        return {"statistic": 0.0, "p": 1.0}
    r = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    return {"statistic": float(r.statistic), "p": float(r.pvalue)}


def paired_t_seed_level(a_seed_means, b_seed_means):
    a, b = np.asarray(a_seed_means, float), np.asarray(b_seed_means, float)
    d = a - b
    n = d.size
    sd = d.std(ddof=1) if n > 1 else float("nan")
    t = d.mean() / (sd / np.sqrt(n)) if n > 1 and sd > 0 else float("nan")
    p = 2 * stats.t.sf(abs(t), n - 1) if np.isfinite(t) else float("nan")
    half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n) if n > 1 else float("nan")
    return {"mean_diff": float(d.mean()), "ci_low": float(d.mean() - half), "ci_high": float(d.mean() + half),
            "t": float(t), "p": float(p), "dz": float(d.mean() / sd) if n > 1 and sd > 0 else float("nan"), "n": n}


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        running = max(running, adj)
        out[k] = running
    return out


def tost_paired(diff, margin):
    """Two one-sided t-tests for equivalence of a paired mean difference within +/- margin."""
    d = np.asarray(diff, np.float64)
    n = d.size
    se = d.std(ddof=1) / np.sqrt(n) if n > 1 else 0.0
    if se == 0:                                    # every paired difference identical
        inside = abs(d.mean()) < margin
        return {"mean_diff": float(d.mean()), "margin": float(margin), "p_tost": 0.0 if inside else 1.0,
                "equivalent_at_0.05": bool(inside)}
    t_low = (d.mean() + margin) / se
    t_high = (d.mean() - margin) / se
    p_low = stats.t.sf(t_low, n - 1)
    p_high = stats.t.cdf(t_high, n - 1)
    return {"mean_diff": float(d.mean()), "margin": float(margin), "p_tost": float(max(p_low, p_high)),
            "equivalent_at_0.05": bool(max(p_low, p_high) < 0.05)}


def factorial_2x2(mean_bytes: dict) -> dict:
    """mean_bytes keys A1..A4 (seed-level means or their averages). Negative = fewer bytes."""
    m = mean_bytes
    return {"rate_without_gan": m["A2"] - m["A1"], "gan_with_rate": m["A3"] - m["A2"],
            "gan_without_rate": m["A4"] - m["A1"], "rate_with_gan": m["A3"] - m["A4"],
            "interaction": (m["A3"] - m["A2"]) - (m["A4"] - m["A1"])}


def describe(x):
    x = np.asarray(x, np.float64)
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)) if x.size > 1 else 0.0,
            "median": float(np.median(x)), "q1": float(np.quantile(x, .25)), "q3": float(np.quantile(x, .75)),
            "p05": float(np.quantile(x, .05)), "p95": float(np.quantile(x, .95)), "n": int(x.size)}
