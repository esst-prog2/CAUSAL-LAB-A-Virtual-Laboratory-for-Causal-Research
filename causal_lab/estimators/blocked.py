"""
Blocked and matched-pair experiments (course lectures 18-19).

Blocked (stratified) randomization, blocks b with N_b units, n_1b treated
and n_0b controls:
    tau_block = sum_b (N_b / N) (Ybar_1b - Ybar_0b),
    V_block   = sum_b (N_b / N)^2 (s_1b^2 / n_1b + s_0b^2 / n_0b)     (Neyman, by block),
which needs two units per arm in every block. The regression of Y on D with
block fixed effects weights the blocks by N_b p_b (1 - p_b) instead; it is
shown for comparison (HC2 standard error). It equals tau_block when every
block has the same treated share.

Matched pairs (blocks of two, one treated), pair differences d_k, k = 1..M,
pairs ordered by the matching covariate:
    tau_pair = mean_k d_k;
    paired SE      sqrt( sum_k (d_k - tau_pair)^2 / (M (M - 1)) ),
                   conservative when effects differ across pairs (it adds
                   the spread of the pair effects);
    Fogarty (2018) S^2(Q) = (1 / M^2) sum_k e_k^2 / (1 - h_kk), e the residuals
                   of the pair differences regressed on Q = (1, pair covariate
                   means), h the leverages: less conservative when the
                   covariates predict the pair effects; with Q = 1 it is the
                   paired SE;
    Bai, Romano & Shaikh (2022): pairs of adjacent pairs,
                   v^2 = (1/M) sum d_k^2 - (1/2) [ (2/M) sum_l d_{2l-1} d_{2l} + tau_pair^2 ],
                   SE = v / sqrt(M); consistent, the t-test asymptotically exact.
                   With an odd number of pairs the last one is left out of
                   the cross-products (and M counts the pairs used there).
Matched quartets (two treated, two controls) are blocks: the Neyman blocked
variance applies.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from causal_lab.utils.i18n import LocalizedError

Z = stats.norm.ppf(0.975)


@dataclass
class DesignEstimate:
    estimate: float
    se: float

    @property
    def ci(self) -> tuple[float, float]:
        return self.estimate - Z * self.se, self.estimate + Z * self.se


def neyman(y: np.ndarray, d: np.ndarray) -> DesignEstimate:
    """Difference in means with the Neyman variance (complete randomization)."""
    y1, y0 = y[d == 1], y[d == 0]
    return DesignEstimate(float(y1.mean() - y0.mean()),
                          float(np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0))))


def _members(group: np.ndarray):
    """(level, indices of its members in increasing order) for each level of group, in sorted
    level order: the np.flatnonzero(group == level) of every level from one stable sort."""
    levels, inverse = np.unique(group, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    return zip(levels, np.split(order, np.cumsum(np.bincount(inverse, minlength=len(levels)))[:-1]))


def blocked(y: np.ndarray, d: np.ndarray, block: np.ndarray) -> DesignEstimate:
    """Sum over blocks of (block share) x (difference in means), with the Neyman variance
    of each block; block means and variances from bincount (O(n), one pass per arm)."""
    y, d = np.asarray(y, float), np.asarray(d)
    levels, inverse, counts = np.unique(np.asarray(block), return_inverse=True, return_counts=True)
    stats_ = []
    for arm in (d == 1, d == 0):
        g, v = inverse[arm], y[arm]
        k = np.bincount(g, minlength=len(levels))
        stats_.append((k, g, v))
    small = (stats_[0][0] < 2) | (stats_[1][0] < 2)
    if small.any():
        raise LocalizedError("err.block_arm_size", block=str(levels[np.argmax(small)]))
    mean, var_ = [], []
    for k, g, v in stats_:
        m = np.bincount(g, weights=v, minlength=len(levels)) / k
        mean.append(m)
        var_.append(np.bincount(g, weights=(v - m[g]) ** 2, minlength=len(levels)) / (k - 1) / k)
    w = counts / len(y)
    return DesignEstimate(float(w @ (mean[0] - mean[1])), float(np.sqrt(w ** 2 @ (var_[0] + var_[1]))))


def block_fixed_effects(y: np.ndarray, d: np.ndarray, block: np.ndarray) -> DesignEstimate:
    """OLS of Y on D and block dummies, HC2 standard error.

    By Frisch-Waugh-Lovell, with dt = D minus its block mean: beta = sum(dt y) /
    sum(dt^2), the D row of (X'X)^-1 X' is dt / sum(dt^2), and the leverage of
    the full model is 1 / n_block + dt^2 / sum(dt^2). The HC2 variance of beta
    is then sum(dt^2 e^2 / (1 - h)) / sum(dt^2)^2: O(n), exactly the dense
    regression's (equal to R estimatr, tests/test_course_blocked.py), without
    a matrix with one column per block."""
    codes, inverse, counts = np.unique(block, return_inverse=True, return_counts=True)
    size = counts[inverse].astype(float)
    dt = d - (np.bincount(inverse, weights=d) / counts)[inverse]
    ssd = float(dt @ dt)
    if ssd <= 0:
        raise LocalizedError("err.no_variation", column="D")
    beta = float(dt @ y) / ssd
    resid_within = y - (np.bincount(inverse, weights=y) / counts)[inverse] - beta * dt
    leverage = 1 / size + dt ** 2 / ssd
    var = float((dt ** 2 * resid_within ** 2 / np.clip(1 - leverage, 1e-12, None)).sum()) / ssd ** 2
    return DesignEstimate(beta, float(np.sqrt(var)))


@dataclass
class PairEstimates:
    estimate: float
    se_paired: float
    se_fogarty: float
    se_brs: float
    n_pairs: int


def pair_differences(y, d, pair, x=None):
    """Pair differences (treated minus control) and pair covariate means, pairs
    ordered by the mean covariate (if given) or by their label."""
    frame = pd.DataFrame({"y": y, "d": d, "pair": pair})
    if x is not None:
        frame["x"] = x
    sizes = frame.groupby("pair")["d"].agg(["size", "sum"])
    if not ((sizes["size"] == 2) & (sizes["sum"] == 1)).all():
        raise LocalizedError("err.pair_structure")
    treated = frame[frame.d == 1].set_index("pair")["y"]
    control = frame[frame.d == 0].set_index("pair")["y"]
    diff = (treated - control.reindex(treated.index))
    means = frame.groupby("pair")["x"].mean().reindex(diff.index) if x is not None else None
    if means is not None:
        order = np.argsort(means.to_numpy(), kind="stable")
        return diff.to_numpy()[order], means.to_numpy()[order]
    return diff.to_numpy(), None


def pairs(y, d, pair, x=None) -> PairEstimates:
    diffs, xbar = pair_differences(y, d, pair, x)
    m = len(diffs)
    if m < 4:
        raise LocalizedError("err.pair_count", pairs=m)
    tau = float(diffs.mean())
    se_paired = float(np.sqrt(((diffs - tau) ** 2).sum() / (m * (m - 1))))
    se_fogarty = fogarty_se(diffs, xbar) if xbar is not None else se_paired
    return PairEstimates(tau, se_paired, se_fogarty, brs_se(diffs), m)


def fogarty_se(diffs: np.ndarray, xbar: np.ndarray) -> float:
    q = np.column_stack([np.ones(len(diffs)), xbar])
    qp = q @ np.linalg.pinv(q.T @ q)                 # the hat matrix qp q' is never formed (m x m)
    resid = diffs - qp @ (q.T @ diffs)
    return float(np.sqrt((resid ** 2 / (1 - (qp * q).sum(axis=1))).sum()) / len(diffs))


def brs_se(diffs: np.ndarray) -> float:
    """Bai, Romano & Shaikh (2022) pairs-of-pairs SE; diffs in matching order."""
    m = len(diffs)
    tau = diffs.mean()
    k = m // 2
    cross = 2 / (2 * k) * float((diffs[0:2 * k:2] * diffs[1:2 * k:2]).sum())
    v2 = float((diffs ** 2).mean() - 0.5 * (cross + tau ** 2))
    return float(np.sqrt(max(v2, 0.0) / m))


# --------------------------------------------------------------------------
# Design study (lecture 18, slide 40): X ~ N(0, 1), Y(0) = X + e,
# Y(1) = Y(0) + tau + gamma X
# --------------------------------------------------------------------------
DESIGNS = ("complete", "blocks", "quartets", "pairs")


def _assign(design: str, x: np.ndarray, rng, n_blocks: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(x)
    order = np.argsort(x, kind="stable")
    group = np.empty(n, dtype=int)
    if design == "complete":
        group[:] = 0
    elif design == "blocks":
        group[order] = np.arange(n) * n_blocks // n
    else:
        size = 4 if design == "quartets" else 2
        group[order] = np.arange(n) // size
    d = np.zeros(n)
    for _, members in _members(group):
        d[rng.permutation(members)[:len(members) // 2]] = 1
    return d, group


def design_study(n: int = 200, tau: float = 0.5, gamma: float = 1.5, reps: int = 500, n_blocks: int = 4,
                 seed: int = 0) -> pd.DataFrame:
    """Superpopulation simulation: a new sample in each replication, each design
    applied to it. One row per (design, estimator, SE): SD of the estimates,
    mean SE, and the coverage of the 95% interval for two targets: the sample
    average effect (SATE, tau + gamma mean(X), what the design-based variances
    of the lecture refer to) and the population effect (PATE = tau, what Bai,
    Romano & Shaikh's variance refers to)."""
    if n % 4:
        raise LocalizedError("err.design_n", n=n)
    rng = np.random.default_rng(seed)
    records = []
    for _ in range(reps):
        x = rng.normal(size=n)
        y0 = x + rng.normal(size=n)
        y1 = y0 + tau + gamma * x
        sate = float(np.mean(y1 - y0))
        for design in DESIGNS:
            d, group = _assign(design, x, rng, n_blocks)
            y = np.where(d == 1, y1, y0)
            if design == "complete":
                e = neyman(y, d)
                records.append(("complete", "neyman", e.estimate, e.se, sate))
            elif design in ("blocks", "quartets"):
                e = blocked(y, d, group)
                records.append((design, "neyman_blocked", e.estimate, e.se, sate))
                f = block_fixed_effects(y, d, group)
                records.append((design, "fixed_effects_hc2", f.estimate, f.se, sate))
            else:
                p = pairs(y, d, group, x)
                for name, se in (("paired", p.se_paired), ("fogarty", p.se_fogarty), ("brs", p.se_brs)):
                    records.append(("pairs", name, p.estimate, se, sate))
    raw = pd.DataFrame(records, columns=["design", "se_type", "estimate", "se", "sate"])
    low, high = raw["estimate"] - Z * raw["se"], raw["estimate"] + Z * raw["se"]
    raw["covers_sate"] = (low <= raw["sate"]) & (raw["sate"] <= high)
    raw["covers_pate"] = (low <= tau) & (tau <= high)
    raw["error_sate"] = raw["estimate"] - raw["sate"]
    return (raw.groupby(["design", "se_type"], sort=False)
            .agg(sd_pate=("estimate", "std"), sd_sate=("error_sate", "std"), mean_se=("se", "mean"),
                 coverage_sate=("covers_sate", "mean"), coverage_pate=("covers_pate", "mean"))
            .reset_index())
