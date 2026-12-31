"""
Design-based inference under simple random and cluster sampling (course lectures 3 and 4).

A fixed finite population U of n units in T clusters; randomness comes only
from which units are sampled. Notation of the lectures: population size n,
sample size N; T clusters of sizes n_t, H of them sampled.

Simple random sampling of N units, mean of y, S^2 = sum (y - mu)^2 / (n - 1):

    without replacement (SRSWOR)   V = (1 - N/n) S^2 / N,
    with replacement (SRSWR)       V = sigma^2 / N,  sigma^2 = sum (y - mu)^2 / n.

Cluster sampling (SRSWOR of H clusters, every unit of a sampled cluster):

* the sample mean Y_bar = sum_t Y_t / sum_t n_t (Y_t the cluster total) is a
  ratio of two random variables: biased when cluster sizes vary and are
  correlated with cluster means, consistent as H grows (lecture 4's toy
  example, three clusters {1, 1}, {3, 4}, {10, 20, 30}, two sampled: E = 9.35
  against mu = 9.86);
* the Horvitz-Thompson mean (T / H) sum_t Y_t / n is unbiased when n is known
  (Horvitz & Thompson 1952), at the price of a larger variance when totals vary
  with size.

With equal sizes n~, the design effect is exact:

    V_cluster / V_SRSWOR(N = H n~) = [1 + (n~ - 1) rho] (T n~ - 1) / (n~ (T - 1)),

rho = W / sigma^2 the finite-population intracluster correlation, W the average
within-cluster covariance. Adding a cluster lowers the variance more than
adding a unit per cluster whenever rho > 0; with a cost c_c per cluster and
c_u per unit, the variance at fixed budget is smallest for
n~* = sqrt((c_c / c_u)(1 - rho) / rho) (Kish 1965).

Inference for the ratio mean (lecture 4: "cluster sampling and regression",
"bootstrap and asymptotic refinement", "cluster bootstrap"):

* naive: unit-level SRSWOR standard error, ignoring the clusters;
* cluster (linearization): z_t = Y_t - Y_bar n_t,
  V = (1 - H/T) sum z_t^2 / ((H - 1) H n_bar^2), with normal or t(H - 1)
  critical values;
* pairs cluster bootstrap: resample clusters, percentile interval (consistent,
  no refinement) or bootstrap-t on the studentized mean (refinement, Hall 1992);
* wild cluster bootstrap-t: under H0: mu = mu0, y* = mu0 + w_t (y - mu0) with
  Rademacher weights (Webb weights when H < 12); the interval is the set of mu0
  not rejected, computed on a grid.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from causal_lab.estimators.cluster_small_sample import WEBB
from causal_lab.utils.i18n import LocalizedError

Z95 = float(stats.norm.ppf(0.975))
METHODS = ("naive", "cluster_normal", "cluster_t", "pairs_percentile", "pairs_t", "wild_t")
TOY = ([1.0, 1.0], [3.0, 4.0], [10.0, 20.0, 30.0])


# ---------------------------------------------------------------- exact results
def enumerate_cluster_samples(clusters, h: int) -> dict:
    """Every SRSWOR sample of h clusters: mean and variance of the ratio and the Horvitz-Thompson means."""
    clusters = [np.asarray(c, float) for c in clusters]
    t = len(clusters)
    if not 1 <= h <= t or any(len(c) == 0 for c in clusters):
        raise LocalizedError("err.samp_config")
    totals = np.array([c.sum() for c in clusters])
    sizes = np.array([len(c) for c in clusters], float)
    mu = totals.sum() / sizes.sum()
    ratio, ht = [], []
    for s in combinations(range(t), h):
        s = list(s)
        ratio.append(totals[s].sum() / sizes[s].sum())
        ht.append(t / h * totals[s].sum() / sizes.sum())
    ratio, ht = np.array(ratio), np.array(ht)
    return {"mu": float(mu), "samples": len(ratio), "ratio_mean": float(ratio.mean()),
            "ratio_bias": float(ratio.mean() - mu), "ratio_var": float(ratio.var()),
            "ht_mean": float(ht.mean()), "ht_var": float(ht.var()), "ratio_values": ratio, "ht_values": ht}


def icc(clusters) -> tuple[float, float, float]:
    """(sigma^2, W, rho) of a population of equal-size clusters, as in lecture 4."""
    y = np.asarray(clusters, float)
    t, m = y.shape
    if m < 2:
        raise LocalizedError("err.samp_config")
    a = y - y.mean()
    sigma2 = float(np.mean(a ** 2))
    w = float((np.sum(a.sum(axis=1) ** 2) - np.sum(a ** 2)) / (t * m * (m - 1)))
    return sigma2, w, w / sigma2


def design_effect(t: int, m: int, rho: float) -> float:
    """Exact V_cluster / V_SRSWOR for T clusters of size m (lecture 4)."""
    return (1 + (m - 1) * rho) * (t * m - 1) / (m * (t - 1))


def exact_variances(clusters, h: int) -> dict:
    """Variance of the mean under SRSWOR of h clusters and of h * m units, equal sizes."""
    y = np.asarray(clusters, float)
    t, m = y.shape
    if not 1 <= h < t:
        raise LocalizedError("err.samp_config")
    n, big_n = t * m, h * m
    s2 = float(np.var(y, ddof=1))
    s2c = float(np.var(y.mean(axis=1), ddof=1))
    v_srs = (1 - big_n / n) * s2 / big_n
    v_cl = (1 - h / t) * s2c / h
    sigma2, w, rho = icc(y)
    return {"v_srs": v_srs, "v_srswr": sigma2 / big_n, "v_cluster": v_cl, "ratio": v_cl / v_srs, "rho": rho,
            "deff": design_effect(t, m, rho)}


def allocation_table(rho: float, sigma2: float = 1.0, budget: float = 1000.0, cost_cluster: float = 10.0,
                     cost_unit: float = 1.0, sizes=(1, 2, 5, 10, 20, 50, 100)) -> pd.DataFrame:
    """Variance of the mean (no finite-population correction) for each cluster size at a fixed budget."""
    if not 0 <= rho < 1 or min(cost_cluster, cost_unit, budget, sigma2) <= 0:
        raise LocalizedError("err.samp_config")
    rows = []
    for m in sizes:
        h = budget / (cost_cluster + cost_unit * m)
        if h < 2:
            continue
        rows.append({"cluster_size": int(m), "clusters": float(h), "units": float(h * m),
                     "deff": 1 + (m - 1) * rho, "variance": sigma2 * (1 + (m - 1) * rho) / (h * m)})
    return pd.DataFrame(rows)


def kish_optimal_size(rho: float, cost_cluster: float, cost_unit: float) -> float:
    if not 0 < rho < 1:
        return float("inf") if rho <= 0 else 1.0
    return float(np.sqrt(cost_cluster / cost_unit * (1 - rho) / rho))


# ---------------------------------------------------------------- one sample
@dataclass(frozen=True)
class SampleResult:
    table: pd.DataFrame       # method, estimate, se, ci_low, ci_high
    ht: float                 # Horvitz-Thompson mean (needs the population size)
    ht_se: float
    clusters: int


def _ratio_se(tot, siz, t_pop):
    h = len(tot)
    r = tot.sum() / siz.sum()
    z = tot - r * siz
    nbar = siz.mean()
    return r, float(np.sqrt((1 - h / t_pop) * np.sum(z ** 2) / ((h - 1) * h * nbar ** 2)))


def analyse_sample(y, groups, t_pop: int, n_pop: int, draws: int = 399, seed: int = 0,
                   wild_grid: int = 121) -> SampleResult:
    """Inference for the population mean from a cluster sample (every unit of each sampled cluster)."""
    y = np.asarray(y, float)
    codes, labels = pd.factorize(pd.Series(groups))
    h = len(labels)
    if h < 3 or t_pop <= h or n_pop <= len(y):
        raise LocalizedError("err.samp_config")
    tot = np.bincount(codes, weights=y, minlength=h)
    siz = np.bincount(codes, minlength=h).astype(float)
    r, se = _ratio_se(tot, siz, t_pop)
    big_n = len(y)
    naive_se = float(np.sqrt((1 - big_n / n_pop) * y.var(ddof=1) / big_n))
    tq = float(stats.t.ppf(0.975, h - 1))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, h, (draws, h))
    btot, bsiz = tot[idx], siz[idx]
    br = btot.sum(axis=1) / bsiz.sum(axis=1)
    bz = btot - br[:, None] * bsiz
    bse = np.sqrt((1 - h / t_pop) * np.sum(bz ** 2, axis=1) / ((h - 1) * h * bsiz.mean(axis=1) ** 2))
    ok = bse > 0
    tstar = (br[ok] - r) / bse[ok]
    lo_t, hi_t = np.quantile(tstar, [0.025, 0.975])
    rows = [("naive", r, naive_se, r - Z95 * naive_se, r + Z95 * naive_se),
            ("cluster_normal", r, se, r - Z95 * se, r + Z95 * se),
            ("cluster_t", r, se, r - tq * se, r + tq * se),
            ("pairs_percentile", r, float(br.std(ddof=1)), *np.quantile(br, [0.025, 0.975])),
            ("pairs_t", r, se, r - hi_t * se, r - lo_t * se)]
    w = rng.choice(WEBB, (draws, h)) if h < 12 else rng.choice([-1.0, 1.0], (draws, h))
    grid = r + se * np.linspace(-6, 6, wild_grid)
    keep = []
    for mu0 in grid:
        t_obs = abs(r - mu0) / se
        dev = tot - mu0 * siz                               # cluster totals of (y - mu0)
        stot = mu0 * siz[None, :] + w * dev[None, :]
        sr = stot.sum(axis=1) / siz.sum()
        sz = stot - sr[:, None] * siz[None, :]
        sse = np.sqrt((1 - h / t_pop) * np.sum(sz ** 2, axis=1) / ((h - 1) * h * siz.mean() ** 2))
        p = np.mean(np.abs(sr - mu0) / np.where(sse > 0, sse, np.inf) >= t_obs)
        keep.append(p > 0.05)
    keep = np.array(keep)
    lo_w, hi_w = (grid[keep].min(), grid[keep].max()) if keep.any() else (np.nan, np.nan)
    rows.append(("wild_t", r, se, float(lo_w), float(hi_w)))
    ht = t_pop / h * tot.sum() / n_pop                        # (T / H) sum Y_t / n
    ht_se = t_pop / n_pop * np.sqrt((1 - h / t_pop) * tot.var(ddof=1) / h)
    return SampleResult(pd.DataFrame(rows, columns=["method", "estimate", "se", "ci_low", "ci_high"]),
                        float(ht), float(ht_se), h)


# ---------------------------------------------------------------- population and study
@dataclass(frozen=True)
class PopulationConfig:
    """T clusters; cluster means lognormal-skewed with intracluster correlation `rho`;
    `unequal` draws sizes from a skewed distribution, `size_mean_link` ties size to the mean."""
    clusters: int = 200
    mean_size: int = 20
    rho: float = 0.2
    unequal: bool = False
    size_mean_link: float = 0.0
    skewed: bool = True
    seed: int = 0


def population(cfg: PopulationConfig) -> tuple[np.ndarray, np.ndarray]:
    """(y, cluster codes) of the whole population."""
    if cfg.clusters < 6 or cfg.mean_size < 2 or not 0 <= cfg.rho < 1:
        raise LocalizedError("err.samp_config")
    rng = np.random.default_rng(cfg.seed)
    t = cfg.clusters
    a = rng.standard_normal(t)
    if cfg.unequal:
        sizes = np.maximum(2, np.round(cfg.mean_size * np.exp(0.8 * rng.standard_normal(t) - 0.32))).astype(int)
    else:
        sizes = np.full(t, cfg.mean_size)
    if cfg.size_mean_link:
        a = a + cfg.size_mean_link * (np.log(sizes) - np.log(sizes).mean()) / max(np.log(sizes).std(), 1e-9)
        a = (a - a.mean()) / a.std()
    if cfg.skewed:
        a = (np.exp(a) - np.exp(0.5)) / np.sqrt((np.e - 1) * np.e)
    codes = np.repeat(np.arange(t), sizes)
    e = rng.standard_normal(len(codes))
    y = np.sqrt(cfg.rho) * a[codes] + np.sqrt(1 - cfg.rho) * e
    return y, codes


def sampling_study(cfg: PopulationConfig, h: int, reps: int = 500, draws: int = 199) -> pd.DataFrame:
    """Design-based: one fixed population, `reps` SRSWOR samples of h clusters. Coverage of mu,
    mean width; bias and SD of the ratio and Horvitz-Thompson means."""
    y, codes = population(cfg)
    t = cfg.clusters
    if not 3 <= h < t:
        raise LocalizedError("err.samp_config")
    mu = float(y.mean())
    rng = np.random.default_rng(cfg.seed + 1)
    cover = {m: [] for m in METHODS}
    width = {m: [] for m in METHODS}
    est, ht = [], []
    members = [np.flatnonzero(codes == c) for c in range(t)]
    for rep in range(reps):
        s = rng.choice(t, h, replace=False)
        i = np.concatenate([members[c] for c in s])
        res = analyse_sample(y[i], codes[i], t, len(y), draws=draws, seed=rep)
        est.append(res.table["estimate"].iloc[0] - mu)
        ht.append(res.ht - mu)
        for _, row in res.table.iterrows():
            cover[row["method"]].append(row["ci_low"] <= mu <= row["ci_high"])
            width[row["method"]].append(row["ci_high"] - row["ci_low"])
    rows = [{"method": m, "coverage": float(np.mean(cover[m])), "mean_width": float(np.nanmean(width[m]))}
            for m in METHODS]
    out = pd.DataFrame(rows)
    out.attrs.update(ratio_bias=float(np.mean(est)), ratio_sd=float(np.std(est, ddof=1)),
                     ht_bias=float(np.mean(ht)), ht_sd=float(np.std(ht, ddof=1)), mu=mu)
    return out
