"""
Factorial designs and cluster-randomized matched pairs (course lectures
18-19; Muralidharan, Romero & Wuthrich 2025; Imai, King & Nall 2009; Bai,
Romano & Shaikh 2022; Bai, Liu, Shaikh & Tabord-Meehan 2024).

2 x 2 factorial. Two factors A, B in {0, 1}, the four cells randomized with
N/4 units each. Potential outcomes Y(a, b) = mu + tA a + tB b + g a b + e.
- long (saturated) regression Y ~ A + B + A B: the coefficient on A is the
  simple effect of A at B = 0, the interaction coefficient is g;
- short regression Y ~ A + B: the coefficient on A is the main effect of A
  averaged over the experiment's distribution of B (half the units), tA + g/2;
- the (1, 1) - (0, 0) contrast for the policy of turning both on.
With equal cell variances s^2, Var(g_hat) = 16 s^2 / N, four times the
variance of a main effect (4 s^2 / N): the MDE of an interaction is twice
the MDE of a main effect, and detecting an interaction of the same size
needs four times the sample.
The policy question (Muralidharan, Romero & Wuthrich): the effect of adding
A to the status quo, where B is in place for a share q of the population,
is tA + q g. The short model's main effect targets q = 1/2 and is biased for
any other status quo when g != 0, and dropping the interaction after a
non-significant pre-test distorts inference. Their recommendation for
policy evaluation is a multi-arm trial (status quo, A only, B only), N/3
per arm, whose A-vs-status-quo contrast has variance 6 s^2 / N.

Cluster-randomized matched pairs. J clusters of varying size, matched into
pairs by size, one cluster of each pair treated. Estimand: the unit-level
average effect. Estimator: the size-weighted difference in means (the
unit-level difference in means, WLS of Y_ij on D_j). Its linearization is
the mean over pairs of the size-adjusted contrasts
    Delta_p = N_p1 (Ybar_p1 - mu1_hat) / Nbar1 - N_p0 (Ybar_p0 - mu0_hat) / Nbar0,
and the variances are: the cluster-robust SE that ignores the pairing; the
paired variance sum(Delta_p^2) / (P (P - 1)) (Imai, King & Nall 2009); and
the pairs-of-pairs variance of Bai, Romano & Shaikh (2022) applied to
theta_hat + Delta_p in matching order, the architecture that Bai, Liu,
Shaikh & Tabord-Meehan (2024) lift to clusters (an agent's simplification of
their estimator, to be confirmed). Unmatched cluster randomization is shown
for comparison.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from causal_lab.estimators.blocked import brs_se
from causal_lab.estimators.common import Z_95
from causal_lab.utils.i18n import LocalizedError

CELLS = ((0, 0), (1, 0), (0, 1), (1, 1))


# ---------------------------------------------------------------- 2 x 2 factorial
@dataclass(frozen=True)
class FactorialConfig:
    n: int = 960                    # a multiple of 12: four equal cells, or three equal arms
    effect_a: float = 0.2
    effect_b: float = 0.2
    interaction: float = -0.2
    sd: float = 1.0
    status_quo_b: float = 0.0       # share of the population with B in the status quo
    alpha: float = 0.05
    power: float = 0.8
    seed: int = 42


def _check(cfg: FactorialConfig) -> None:
    if cfg.n < 24 or cfg.n % 12 or cfg.sd <= 0 or not 0 <= cfg.status_quo_b <= 1:
        raise LocalizedError("err.fact_design")
    if not 0 < cfg.alpha < 1 or not 0 < cfg.power < 1:
        raise LocalizedError("err.fact_levels")


def factorial_data(cfg: FactorialConfig, rng=None) -> pd.DataFrame:
    _check(cfg)
    rng = np.random.default_rng(cfg.seed) if rng is None else rng
    cell = rng.permutation(np.repeat(np.arange(4), cfg.n // 4))
    a, b = np.array(CELLS)[cell].T
    y = cfg.effect_a * a + cfg.effect_b * b + cfg.interaction * a * b + cfg.sd * rng.standard_normal(cfg.n)
    return pd.DataFrame({"y": y, "a": a, "b": b})


def _hc2_cov(design: np.ndarray, y: np.ndarray):
    bread = np.linalg.inv(design.T @ design)
    beta = bread @ design.T @ y
    e = y - design @ beta
    h = ((design @ bread) * design).sum(axis=1)
    meat = (design * (e ** 2 / (1 - h))[:, None]).T @ design
    return beta, bread @ meat @ bread


def _hc2(design: np.ndarray, y: np.ndarray):
    beta, cov = _hc2_cov(design, y)
    return beta, np.sqrt(np.diag(cov))


def factorial_estimates(df: pd.DataFrame, status_quo_b: float = 0.0) -> pd.DataFrame:
    """Long and short regressions, the both-on contrast and the policy effect of A at the status quo."""
    y, a, b = (df[c].to_numpy(float) for c in ("y", "a", "b"))
    if set(np.unique(a)) != {0, 1} or set(np.unique(b)) != {0, 1} or min(
            ((a == i) & (b == j)).sum() for i, j in CELLS) < 3:
        raise LocalizedError("err.fact_cells")
    one = np.ones(len(y))
    bl, cov = _hc2_cov(np.c_[one, a, b, a * b], y)
    sl = np.sqrt(np.diag(cov))
    bs, ss = _hc2(np.c_[one, a, b], y)
    m = {c: y[(a == c[0]) & (b == c[1])] for c in CELLS}
    both = m[1, 1].mean() - m[0, 0].mean()
    both_se = np.sqrt(m[1, 1].var(ddof=1) / len(m[1, 1]) + m[0, 0].var(ddof=1) / len(m[0, 0]))
    # effect of adding A at the status quo: (1 - q) simple effect at B = 0 + q simple effect at B = 1
    q = status_quo_b
    pol = bl[1] + q * bl[3]
    grad = np.array([0, 1, 0, q])
    rows = [("long_a", bl[1], sl[1]), ("long_b", bl[2], sl[2]), ("interaction", bl[3], sl[3]),
            ("short_a", bs[1], ss[1]), ("short_b", bs[2], ss[2]), ("both", both, both_se),
            ("policy_a", pol, float(np.sqrt(grad @ cov @ grad)))]
    out = pd.DataFrame(rows, columns=["estimand", "estimate", "se"])
    out["ci_low"], out["ci_high"] = out["estimate"] - Z_95 * out["se"], out["estimate"] + Z_95 * out["se"]
    return out


def factorial_truth(cfg: FactorialConfig) -> dict:
    return {"long_a": cfg.effect_a, "long_b": cfg.effect_b, "interaction": cfg.interaction,
            "short_a": cfg.effect_a + cfg.interaction / 2, "short_b": cfg.effect_b + cfg.interaction / 2,
            "both": cfg.effect_a + cfg.effect_b + cfg.interaction,
            "policy_a": cfg.effect_a + cfg.status_quo_b * cfg.interaction}


def design_mdes(cfg: FactorialConfig) -> pd.DataFrame:
    """MDEs with equal cell variances: main effect, simple effect, interaction, and a three-arm trial."""
    _check(cfg)
    k = stats.norm.ppf(1 - cfg.alpha / 2) + stats.norm.ppf(cfg.power)
    s2, n = cfg.sd ** 2, cfg.n
    rows = [("main_effect", 4 * s2 / n), ("simple_effect", 8 * s2 / n), ("interaction", 16 * s2 / n),
            ("three_arm", 6 * s2 / n)]
    return pd.DataFrame([(d, float(np.sqrt(v)), float(k * np.sqrt(v))) for d, v in rows],
                        columns=["contrast", "se", "mde"])


def factorial_simulation(cfg: FactorialConfig, reps: int = 1000, pretest: bool = True) -> pd.DataFrame:
    """Coverage of the policy effect of A by each estimator, and the pre-test-then-short-model procedure."""
    _check(cfg)
    if reps < 50:
        raise LocalizedError("err.fact_reps")
    rng = np.random.default_rng(cfg.seed)
    target = factorial_truth(cfg)["policy_a"]
    rec = {k: [] for k in ("long_policy", "short_a", "pretest", "three_arm")}
    for _ in range(reps):
        est = factorial_estimates(factorial_data(cfg, rng), cfg.status_quo_b).set_index("estimand")
        rec["long_policy"].append(est.loc["policy_a", ["estimate", "se"]].to_numpy())
        rec["short_a"].append(est.loc["short_a", ["estimate", "se"]].to_numpy())
        keep_long = abs(est.loc["interaction", "estimate"] / est.loc["interaction", "se"]) > Z_95
        rec["pretest"].append(est.loc["policy_a" if keep_long else "short_a", ["estimate", "se"]].to_numpy())
        # three-arm trial with the same N: status quo (B at its status-quo share), A added, N/3 each
        k = cfg.n // 3
        q = cfg.status_quo_b
        b0, b1 = rng.random(k) < q, rng.random(k) < q
        y0 = cfg.effect_b * b0 + cfg.sd * rng.standard_normal(k)
        y1 = cfg.effect_a + (cfg.effect_b + cfg.interaction) * b1 + cfg.sd * rng.standard_normal(k)
        rec["three_arm"].append(np.array([y1.mean() - y0.mean(), np.sqrt(y1.var(ddof=1) / k + y0.var(ddof=1) / k)]))
    rows = []
    for name, v in rec.items():
        v = np.array(v)
        rej = np.abs(v[:, 0]) > Z_95 * v[:, 1]
        rows.append((name, float(v[:, 0].mean() - target), float(v[:, 0].std(ddof=1)), float(v[:, 1].mean()),
                     float(np.mean(np.abs(v[:, 0] - target) <= Z_95 * v[:, 1])), float(rej.mean())))
    return pd.DataFrame(rows, columns=["estimator", "bias", "sd", "mean_se", "coverage", "rejection"])


# ---------------------------------------------------------------- cluster-randomized matched pairs
@dataclass(frozen=True)
class ClusterPairsConfig:
    clusters: int = 40
    mean_size: float = 30.0
    size_dispersion: float = 0.8    # SD of log cluster size
    icc: float = 0.1                # share of the outcome variance between clusters (net of size)
    size_effect: float = 0.5        # cluster mean outcome rises with log size
    effect: float = 0.3
    effect_size_slope: float = 0.2  # effect rises with log size: non-ignorable cluster sizes
    seed: int = 42


def _cluster_check(cfg: ClusterPairsConfig) -> None:
    if cfg.clusters < 8 or cfg.clusters % 4 or cfg.mean_size < 2 or cfg.size_dispersion < 0 \
            or not 0 <= cfg.icc < 1:
        raise LocalizedError("err.cpair_design")


def cluster_truth(cfg: ClusterPairsConfig) -> float:
    """Unit-level average effect in the superpopulation of clusters: E[N tau(N)] / E[N].

    With log N ~ N(mu, s^2) it is effect + slope s^2; the sizes are rounded and at least 2, so it is
    computed on 2 million draws of the same size distribution."""
    s = cfg.size_dispersion
    mu = np.log(cfg.mean_size) - s ** 2 / 2
    logn = mu + s * np.random.default_rng(12345).standard_normal(2_000_000)
    size = np.maximum(np.round(np.exp(logn)), 2)
    tau = cfg.effect + cfg.effect_size_slope * (np.log(size) - mu)
    return float(size @ tau / size.sum())


def cluster_world(cfg: ClusterPairsConfig, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cluster sizes, cluster means of Y(0) and Y(1) (unit noise averaged within cluster)."""
    s = cfg.size_dispersion
    mu = np.log(cfg.mean_size) - s ** 2 / 2
    logn = mu + s * rng.standard_normal(cfg.clusters)
    size = np.maximum(np.round(np.exp(logn)), 2).astype(int)
    z = (np.log(size) - mu)
    between = np.sqrt(cfg.icc) * rng.standard_normal(cfg.clusters)
    within = np.sqrt(1 - cfg.icc) * rng.standard_normal(cfg.clusters) / np.sqrt(size)
    y0 = cfg.size_effect * z + between + within
    tau = cfg.effect + cfg.effect_size_slope * z
    return size, y0, y0 + tau


def _cluster_estimate(size, ybar, d):
    w1, w0 = size * d, size * (1 - d)
    mu1, mu0 = (w1 @ ybar) / w1.sum(), (w0 @ ybar) / w0.sum()
    return mu1 - mu0, mu1, mu0


def _cr_se(size, ybar, d, mu1, mu0):
    """Cluster-robust (CR0 with the HC1-type J/(J-2) factor) SE of the size-weighted difference in means."""
    j = len(size)
    r1 = d * size * (ybar - mu1) / (size * d).sum()
    r0 = (1 - d) * size * (ybar - mu0) / (size * (1 - d)).sum()
    return float(np.sqrt(j / (j - 2) * ((r1 ** 2).sum() + (r0 ** 2).sum())))


def cluster_pairs_estimates(size, ybar, d, pair) -> pd.DataFrame:
    """Size-weighted estimate and its SEs for a matched-pair cluster design; pair ids in matching order."""
    size, ybar, d, pair = (np.asarray(v) for v in (size, ybar, d, pair))
    theta, mu1, mu0 = _cluster_estimate(size, ybar, d)
    nbar1, nbar0 = size[d == 1].mean(), size[d == 0].mean()
    ids, slot = np.unique(pair, return_inverse=True)
    # each pair holds exactly one treated and one control cluster: their positions, by pair
    treated, control = np.flatnonzero(d == 1), np.flatnonzero(d == 0)
    if (np.bincount(slot[treated], minlength=len(ids)) != 1).any() \
            or (np.bincount(slot[control], minlength=len(ids)) != 1).any():
        raise LocalizedError("err.cpair_pairs")
    t, c = np.empty(len(ids), int), np.empty(len(ids), int)
    t[slot[treated]], c[slot[control]] = treated, control
    delta = size[t] * (ybar[t] - mu1) / nbar1 - size[c] * (ybar[c] - mu0) / nbar0
    p = len(ids)
    rows = [("cluster_robust", _cr_se(size, ybar, d, mu1, mu0)),
            ("paired", float(np.sqrt((delta ** 2).sum() / (p * (p - 1))))),
            ("pairs_of_pairs", brs_se(theta + delta))]
    out = pd.DataFrame([(name, theta, se) for name, se in rows], columns=["variance", "estimate", "se"])
    out["ci_low"], out["ci_high"] = out["estimate"] - Z_95 * out["se"], out["estimate"] + Z_95 * out["se"]
    return out


def cluster_pairs_simulation(cfg: ClusterPairsConfig, reps: int = 1000) -> pd.DataFrame:
    _cluster_check(cfg)
    if reps < 50:
        raise LocalizedError("err.fact_reps")
    rng = np.random.default_rng(cfg.seed)
    truth = cluster_truth(cfg)
    rec = {k: [] for k in ("unmatched_cluster_robust", "matched_cluster_robust", "matched_paired",
                           "matched_pairs_of_pairs")}
    for _ in range(reps):
        size, y0, y1 = cluster_world(cfg, rng)
        j = cfg.clusters
        # unmatched: complete randomization of J/2 clusters
        d = np.zeros(j)
        d[rng.permutation(j)[: j // 2]] = 1
        theta, mu1, mu0 = _cluster_estimate(size, np.where(d == 1, y1, y0), d)
        rec["unmatched_cluster_robust"].append((theta, _cr_se(size, np.where(d == 1, y1, y0), d, mu1, mu0)))
        # matched by size: sort, adjacent pairs, one of each pair treated
        order = np.argsort(size, kind="stable")
        pair = np.empty(j, int)
        pair[order] = np.arange(j) // 2
        d = np.zeros(j)
        for p in range(j // 2):
            members = order[2 * p: 2 * p + 2]
            d[members[rng.integers(2)]] = 1
        est = cluster_pairs_estimates(size, np.where(d == 1, y1, y0), d, pair).set_index("variance")
        for k in ("cluster_robust", "paired", "pairs_of_pairs"):
            rec[f"matched_{k}"].append((est.loc[k, "estimate"], est.loc[k, "se"]))
    rows = []
    for name, v in rec.items():
        v = np.array(v)
        rows.append((name, float(v[:, 0].mean() - truth), float(v[:, 0].std(ddof=1)), float(v[:, 1].mean()),
                     float(np.mean(np.abs(v[:, 0] - truth) <= Z_95 * v[:, 1]))))
    return pd.DataFrame(rows, columns=["design", "bias", "sd", "mean_se", "coverage"])
