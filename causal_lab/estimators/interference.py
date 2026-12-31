"""
Experiments with interference between units (course lecture 21).

1. Known network, exposure mapping (Aronow & Samii 2017).
   Each unit's exposure combines its own treatment with whether at least one
   neighbour is treated:
       d11 treated, a neighbour treated     d10 treated, no neighbour treated
       d01 control, a neighbour treated     d00 control, no neighbour treated.
   The design (m of N units treated completely at random) gives each unit a
   probability pi_i(d) of each exposure, and each pair a joint probability
   pi_ij(d, d'); they are computed from SIM_DRAWS assignments drawn from the
   design (seed 0), as Aronow & Samii do when they are not tractable.
   Horvitz-Thompson total of exposure d:  T(d) = sum_i 1[D_i = d] Y_i / pi_i(d),
   and the effect of d against d00 is (T(d) - T(d00)) / N. Its variance is
   estimated by Aronow & Samii's conservative estimator (their equations 7
   and 8, with Young's inequality for pairs that can never be observed
   together). The Hajek estimator divides each total by its estimated
   number of units, sum_i 1[D_i = d] / pi_i(d), and its variance is the same
   estimator applied to Y minus the Hajek mean (linearization). Units for
   which an exposure is impossible (pi_i(d) = 0, e.g. no neighbours) are
   outside that exposure's estimand; the table counts them. The naive
   difference in means of treated and control units is shown for contrast:
   it mixes the direct and spillover effects.

2. Partial interference, two-stage randomization (Hudgens & Halloran 2008).
   Groups are randomized to a low or a high saturation (share of units to
   treat), then units within each group are treated at that rate.
   Interference may act within groups but not across them. With Ybar_g(z)
   the mean outcome of units with treatment z in group g, and averages over
   the groups of each saturation a:
       direct(a)            = mean_g [Ybar_g(1) - Ybar_g(0)],
       indirect(a1, a0)     = mean_{g: a1} Ybar_g(0) - mean_{g: a0} Ybar_g(0),
       total(a1, a0)        = mean_{g: a1} Ybar_g(1) - mean_{g: a0} Ybar_g(0),
       overall(a1, a0)      = mean_{g: a1} Ybar_g    - mean_{g: a0} Ybar_g.
   Standard errors treat the groups as the units of randomization: the
   between-group variance of the group-level quantity over the number of
   groups (for contrasts across saturations, the sum over the two
   independent sets of groups). This is the variance for the population of
   groups, of which the randomized ones are taken as a sample. Intervals use
   Student t with C - 1 degrees of freedom (C groups), or Welch-Satterthwaite
   for contrasts: with 5 groups per saturation, normal intervals covered
   87-92% on simulated worlds.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from causal_lab.utils.i18n import LocalizedError

EXPOSURES = ("d11", "d10", "d01", "d00")
SIM_DRAWS = 10_000
SIM_SEED = 0
Z = stats.norm.ppf(0.975)


# --------------------------------------------------------------------------
# 1. Known network
# --------------------------------------------------------------------------
def exposure(z: np.ndarray, adjacency: np.ndarray) -> np.ndarray:
    """Exposure labels (0 = d11, 1 = d10, 2 = d01, 3 = d00) for assignment(s) z,
    a vector of N or a matrix of R x N."""
    z = np.atleast_2d(z)
    spill = (z @ adjacency.T) > 0
    labels = np.where(z == 1, np.where(spill, 0, 1), np.where(spill, 2, 3))
    return labels[0] if labels.shape[0] == 1 else labels


def exposure_probabilities(adjacency: np.ndarray, n_treated: int, draws: int = SIM_DRAWS,
                           seed: int = SIM_SEED) -> tuple[np.ndarray, np.ndarray]:
    """pi (K x N) and joint pi (K x K x N x N) under complete randomization."""
    n = adjacency.shape[0]
    rng = np.random.default_rng(seed)
    z = np.zeros((draws, n))
    for r in range(draws):
        z[r, rng.choice(n, n_treated, replace=False)] = 1
    labels = exposure(z, adjacency)
    ind = np.stack([(labels == k).astype(float) for k in range(4)])       # K x R x N
    pi = ind.mean(axis=1)
    joint = np.empty((4, 4, n, n))
    for a in range(4):                                  # matrix products (BLAS), not einsum
        for b in range(4):
            joint[a, b] = ind[a].T @ ind[b] / draws
    return pi, joint


def _safe(pi):
    return np.where(pi > 0, pi, 1.0)


def _ht_var(y, obs, pi, joint):
    """Aronow & Samii (2017) eq. 7: conservative variance of the HT total of one
    exposure. obs = 1[D_i = d]; joint = pi_ij(d, d)."""
    w = obs * y / _safe(pi)
    var = np.sum(obs * (1 - pi) * w ** 2)
    off = ~np.eye(len(y), dtype=bool)
    positive = (joint > 0) & off
    ratio = np.where(positive, (joint - np.outer(pi, pi)) / _safe(joint), 0.0)
    var += np.sum(ratio * np.outer(w, w))
    never = (joint <= 0) & off
    half = obs * y ** 2 / (2 * _safe(pi))
    var += np.sum(never * (half[:, None] + half[None, :]))
    return float(var)


@dataclass
class NetworkResult:
    table: pd.DataFrame            # effect, estimator, estimate, se, ci_low, ci_high, p_value, n_units
    counts: pd.DataFrame           # exposure, observed units, units with pi > 0
    naive: tuple[float, float]     # difference in means treated - control and its Neyman SE


def network_experiment(y: np.ndarray, z: np.ndarray, adjacency: np.ndarray, pi: np.ndarray | None = None,
                       joint: np.ndarray | None = None) -> NetworkResult:
    """Direct, spillover and total effects (against d00) by Horvitz-Thompson
    and Hajek, under complete randomization of sum(z) units."""
    y, z = np.asarray(y, float), np.asarray(z, float)
    n = len(y)
    if adjacency.shape != (n, n):
        raise LocalizedError("err.network_shape")
    if pi is None or joint is None:
        pi, joint = exposure_probabilities(adjacency, int(z.sum()))
    labels = exposure(z, adjacency)
    obs = np.stack([(labels == k).astype(float) for k in range(4)])
    rows = []
    base = 3
    for name, k in (("direct", 1), ("spillover", 2), ("total", 0)):
        # Units for which both exposures are possible: the common estimand.
        keep = (pi[k] > 0) & (pi[base] > 0)
        if keep.sum() < 2:
            continue
        yk, ok, ob = y[keep], obs[k][keep], obs[base][keep]
        pk, pb = pi[k][keep], pi[base][keep]
        jkk, jbb = joint[k, k][np.ix_(keep, keep)], joint[base, base][np.ix_(keep, keep)]
        jkb = joint[k, base][np.ix_(keep, keep)]
        m = int(keep.sum())
        tk, tb = np.sum(ok * yk / pk), np.sum(ob * yk / pb)
        var = (_ht_var(yk, ok, pk, jkk) + _ht_var(yk, ob, pb, jbb) - 2 * _ht_cov(yk, yk, ok, ob, pk, pb, jkb)) / m ** 2
        rows.append(_row(name, "horvitz_thompson", (tk - tb) / m, var, m))
        # Hajek needs units observed in both exposures; HT does not (an empty
        # exposure has a total of zero, which keeps it unbiased).
        if ok.sum() == 0 or ob.sum() == 0:
            continue
        nk, nb = np.sum(ok / pk), np.sum(ob / pb)
        mk, mb = tk / nk, tb / nb
        rk, rb = yk - mk, yk - mb
        var_h = (_ht_var(rk, ok, pk, jkk) + _ht_var(rb, ob, pb, jbb) - 2 * _ht_cov(rk, rb, ok, ob, pk, pb, jkb)) / m ** 2
        rows.append(_row(name, "hajek", mk - mb, var_h, m))
    counts = pd.DataFrame({"exposure": EXPOSURES, "observed": obs.sum(axis=1).astype(int),
                           "possible": (pi > 0).sum(axis=1).astype(int)})
    y1, y0 = y[z == 1], y[z == 0]
    naive = (float(y1.mean() - y0.mean()), float(np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0))))
    table = pd.DataFrame(rows, columns=["effect", "estimator", "estimate", "se", "ci_low", "ci_high", "p_value",
                                        "n_units"])
    return NetworkResult(table, counts, naive)


def _ht_cov(ra, rb, obs_a, obs_b, pi_a, pi_b, joint):
    """Aronow & Samii (2017) eq. 8: conservative covariance term of two HT totals,
    joint = pi_ij(d_a, d_b); ra and rb are the outcomes (or, for the Hajek
    linearization, the residuals) used for each exposure. Pairs never observed
    together (always i = j) enter through Young's inequality."""
    wa, wb = obs_a * ra / _safe(pi_a), obs_b * rb / _safe(pi_b)
    positive = joint > 0
    ratio = np.where(positive, (joint - np.outer(pi_a, pi_b)) / _safe(joint), 0.0)
    cov = np.sum(ratio * np.outer(wa, wb))
    ha, hb = obs_a * ra ** 2 / (2 * _safe(pi_a)), obs_b * rb ** 2 / (2 * _safe(pi_b))
    cov -= np.sum(~positive * (ha[:, None] + hb[None, :]))
    return float(cov)


def _row(effect, estimator, est, var, n, df=None):
    """Normal interval, or Student t with df degrees of freedom."""
    se = float(np.sqrt(max(var, 0.0)))
    dist = stats.norm if df is None else stats.t(df)
    crit = float(dist.ppf(0.975))
    p = float(2 * dist.sf(abs(est / se))) if se > 0 else float("nan")
    row = dict(effect=effect, estimator=estimator, estimate=float(est), se=se,
               ci_low=float(est - crit * se), ci_high=float(est + crit * se), p_value=p, n_units=n)
    if df is not None:
        row["df"] = float(df)
    return row


# --------------------------------------------------------------------------
# 2. Two-stage randomization (partial interference)
# --------------------------------------------------------------------------
def two_stage(df: pd.DataFrame, outcome: str = "Y", treatment: str = "Z", group: str = "group",
              saturation: str = "saturation") -> pd.DataFrame:
    """Hudgens & Halloran (2008) effects; the saturation column holds each
    group's assigned treatment share (two distinct values)."""
    data = df[[outcome, treatment, group, saturation]].dropna()
    levels = np.sort(data[saturation].unique())
    if len(levels) != 2:
        raise LocalizedError("err.two_stage_levels", n=len(levels))
    low, high = levels
    g = data.groupby(group).agg(sat=(saturation, "first"), mean_all=(outcome, "mean"))
    g["mean_1"] = data[data[treatment] == 1].groupby(group)[outcome].mean()
    g["mean_0"] = data[data[treatment] == 0].groupby(group)[outcome].mean()
    rows = []

    def add(effect, a, b=None):
        # a, b: series of group-level quantities; b None for a one-sample mean.
        # Student t: C - 1 degrees of freedom, or Welch-Satterthwaite for a contrast.
        a = a.dropna()
        if len(a) < 2 or (b is not None and len(b.dropna()) < 2):
            return
        if b is None:
            est, var, n, df = a.mean(), a.var(ddof=1) / len(a), len(a), len(a) - 1
        else:
            b = b.dropna()
            va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
            est, var, n = a.mean() - b.mean(), va + vb, len(a) + len(b)
            df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if va + vb > 0 else n - 2
        rows.append(_row(effect, "groups", est, var, n, df=df))

    for name, level in (("direct_low", low), ("direct_high", high)):
        sub = g[g.sat == level]
        add(name, sub["mean_1"] - sub["mean_0"])
    hi, lo = g[g.sat == high], g[g.sat == low]
    add("indirect", hi["mean_0"], lo["mean_0"])
    add("total", hi["mean_1"], lo["mean_0"])
    add("overall", hi["mean_all"], lo["mean_all"])
    out = pd.DataFrame(rows).drop(columns="estimator")
    out.attrs.update(low=float(low), high=float(high), groups_low=len(lo), groups_high=len(hi))
    return out
