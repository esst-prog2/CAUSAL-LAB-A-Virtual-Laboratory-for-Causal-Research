"""
Sharp regression discontinuity with a discrete running variable (course
lecture 17).

When X takes few distinct values ("mass points"), local regression has no data
arbitrarily close to the cutoff: the effective sample size is the number of
mass points, and the usual standard errors ignore the approximation bias. The
lecture lists three answers; all are computed here on the same data.

1. Local linear regression with the triangular kernel, the estimator of
   estimators/rdd.py (same point estimate; checked by the tests), with
   * EHW (HC1) standard errors, the default;
   * standard errors clustered by value of X (Lee & Card 2008). Kolesár &
     Rothe (2018) show these can cover worse than EHW ones; the simulation in
     the validation section confirms it.
2. Honest confidence intervals (Kolesár & Rothe 2018, "BSD"; Armstrong &
   Kolesár 2020): assume |f''| <= M on each side of the cutoff. The estimator
   is linear, tau_hat = sum_i w_i Y_i, and its weights reproduce lines on each
   side, so its bias is sum_i w_i r(x_i) with r(0) = r'(0) = 0. Writing
   r(s) = int_0^s (s - t) r''(t) dt, the largest bias over the class is
   exactly
       B(M) = M * ( int_0^inf |g_R(t)| dt + int_-inf^0 |g_L(t)| dt ),
       g_R(t) = sum_{x_i >= c} w_i (x_i - c - t)_+,  g_L(t) = sum_{x_i < c} w_i (t - x_i + c)_+,
   and the interval is tau_hat +- cv(B / se) * se, where cv(b) is the 95%
   quantile of |N(b, 1)| (a non-central chi-square with one degree of freedom).
   M is the user's choice; the default is the rule of thumb of Armstrong &
   Kolesár (2020): the largest |f''| over the support of a global quartic
   fitted on each side. The rule of thumb is a heuristic: the intervals are
   honest for the M used, not for an M estimated from the data.
3. Local randomization (Cattaneo, Frandsen & Titiunik 2015): keep only the k
   mass points nearest the cutoff on each side, treat the side as randomly
   assigned within that window and compare means: Neyman standard error,
   Fisher permutation p-value of the sharp null of no effect, and a confidence
   interval from inverting the constant-effect null over the same permutations.
   If E[Y | X] has a slope inside the window the difference in means is biased
   by it; the simulated world reports that bias.

Fuzzy designs are not covered here.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from causal_lab.estimators.common import Z_95
from causal_lab.estimators.rdd import MIN_OBS_PER_SIDE
from causal_lab.utils.i18n import LocalizedError

ALPHA = 0.05
PERMUTATIONS = 2000
SEED = 0
GRID = 201
MAX_DATA_POINTS = 100       # the page data are analysed here when X has at most this many values
M_FACTORS = (0.5, 1.0, 2.0)


# ---------------------------------------------------------------- local linear
def _side_weights(s: np.ndarray, h: float) -> np.ndarray:
    """Weights of the intercept of a triangular-kernel local linear fit (s = x - c, one side)."""
    k = np.where(np.abs(s) < h, 1 - np.abs(s) / h, 0.0)
    r = np.column_stack([np.ones_like(s), s])
    g = r.T @ (r * k[:, None])
    if np.linalg.matrix_rank(g) < 2:
        raise LocalizedError("err.rdd_discrete_rank")
    return (np.linalg.solve(g, (r * k[:, None]).T))[0]


def weights(x: np.ndarray, cutoff: float, h: float) -> tuple[np.ndarray, np.ndarray]:
    """tau_hat = w @ y; also returns the fitted values of each side's line (for residuals)."""
    s = np.asarray(x, float) - cutoff
    w = np.zeros(len(s))
    above = s >= 0
    w[above] = _side_weights(s[above], h)
    w[~above] = -_side_weights(s[~above], h)
    return w, above


def _residuals(s: np.ndarray, y: np.ndarray, h: float, above: np.ndarray) -> np.ndarray:
    e = np.zeros(len(y))
    for side in (above, ~above):
        k = np.where(np.abs(s[side]) < h, 1 - np.abs(s[side]) / h, 0.0)
        r = np.column_stack([np.ones(side.sum()), s[side]])
        beta = np.linalg.lstsq(r * np.sqrt(k)[:, None], y[side] * np.sqrt(k), rcond=None)[0]
        e[side] = y[side] - r @ beta
    return e


def ehw_se(x: np.ndarray, y: np.ndarray, cutoff: float, h: float) -> float:
    """HC1 on each side, as estimators.rdd.rd_fit's conventional standard error."""
    w, above = weights(x, cutoff, h)
    e = _residuals(np.asarray(x, float) - cutoff, y, h, above)
    var = 0.0
    for side in (above, ~above):
        used = side & (w != 0)
        n = int(used.sum())
        var += n / (n - 2) * float(np.sum(w[used] ** 2 * e[used] ** 2))
    return float(np.sqrt(var))


def cluster_se(x: np.ndarray, y: np.ndarray, cutoff: float, h: float) -> tuple[float, int]:
    """Standard error clustered by value of X (Lee & Card 2008), CR1 factor G / (G - 1)."""
    w, above = weights(x, cutoff, h)
    e = _residuals(np.asarray(x, float) - cutoff, y, h, above)
    used = w != 0
    groups = pd.Series(w[used] * e[used]).groupby(np.asarray(x)[used]).sum().to_numpy()
    g = len(groups)
    return float(np.sqrt(g / (g - 1) * np.sum(groups ** 2))) if g > 1 else float("nan"), g


# ---------------------------------------------------------------- honest CI
def _integral_abs(points: np.ndarray, w: np.ndarray) -> float:
    """int_0^inf |sum_i w_i (p_i - t)_+| dt for points p_i >= 0 (piecewise linear, exact)."""
    if len(points) == 0:
        return 0.0
    order = np.argsort(points)
    p, w = points[order], w[order]
    knots = np.concatenate([[0.0], np.unique(p)])
    total = 0.0
    for a, b in zip(knots[:-1], knots[1:]):
        live = p >= b                      # points beyond the segment: g linear on [a, b]
        ga, gb = float(np.sum(w[live] * (p[live] - a))), float(np.sum(w[live] * (p[live] - b)))
        if ga * gb >= 0:
            total += 0.5 * (abs(ga) + abs(gb)) * (b - a)
        else:                              # sign change inside the segment
            root = a + (b - a) * ga / (ga - gb)
            total += 0.5 * (abs(ga) * (root - a) + abs(gb) * (b - root))
    return total


def worst_bias(x: np.ndarray, cutoff: float, h: float, m: float) -> float:
    """Largest bias of the local linear estimate over |f''| <= m on each side (exact)."""
    w, above = weights(x, cutoff, h)
    s = np.asarray(x, float) - cutoff
    return float(m * (_integral_abs(s[above], w[above]) + _integral_abs(-s[~above], w[~above])))


def critical_value(b: float, alpha: float = ALPHA) -> float:
    """1 - alpha quantile of |N(b, 1)|."""
    if b < 1e-10:
        return float(stats.norm.ppf(1 - alpha / 2))
    return float(np.sqrt(stats.ncx2.ppf(1 - alpha, 1, b ** 2)))


def rule_of_thumb_m(x: np.ndarray, y: np.ndarray, cutoff: float) -> float:
    """Armstrong & Kolesár (2020): max |f''| over the support of a global quartic on each side."""
    s = np.asarray(x, float) - cutoff
    m = 0.0
    for side in (s >= 0, s < 0):
        distinct = len(np.unique(s[side]))
        order = min(4, distinct - 1)
        if order < 2:
            raise LocalizedError("err.rdd_discrete_rot", points=distinct)
        coef = np.polynomial.polynomial.polyfit(s[side], y[side], order)
        second = np.polynomial.polynomial.polyder(coef, 2)
        grid = np.linspace(s[side].min(), s[side].max(), 200)
        m = max(m, float(np.max(np.abs(np.polynomial.polynomial.polyval(grid, second)))))
    return m


# ---------------------------------------------------------------- local randomization
def local_randomization(x: np.ndarray, y: np.ndarray, cutoff: float, k: int = 1,
                        permutations: int = PERMUTATIONS, seed: int = SEED, alpha: float = ALPHA) -> dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    below, above = np.unique(x[x < cutoff]), np.unique(x[x >= cutoff])
    if len(below) < k or len(above) < k:
        raise LocalizedError("err.rdd_discrete_window", k=k, below=len(below), above=len(above))
    lo, hi = below[-k], above[k - 1]
    inside = (x >= lo) & (x <= hi)
    xw, yw = x[inside], y[inside]
    d = (xw >= cutoff).astype(float)
    n1, n0 = int(d.sum()), int(len(d) - d.sum())
    if min(n1, n0) < 2:
        raise LocalizedError("err.rdd_discrete_window", k=k, below=n0, above=n1)
    est = float(yw[d == 1].mean() - yw[d == 0].mean())
    se = float(np.sqrt(yw[d == 1].var(ddof=1) / n1 + yw[d == 0].var(ddof=1) / n0))
    rng = np.random.default_rng(seed)
    perms = np.array([rng.permutation(d) for _ in range(permutations)])

    def p_value(tau: float) -> float:
        adj = yw - tau * d                 # outcomes under the constant-effect null
        stat = abs(adj[d == 1].mean() - adj[d == 0].mean())
        sims = np.abs(perms @ adj / n1 - (1 - perms) @ adj / n0)
        return float((1 + np.sum(sims >= stat - 1e-12)) / (permutations + 1))

    grid = np.linspace(est - 6 * se, est + 6 * se, GRID)
    accepted = grid[np.array([p_value(t) for t in grid]) > alpha]
    ci = (float(accepted.min()), float(accepted.max())) if len(accepted) else (float("nan"), float("nan"))
    return dict(estimate=est, se=se, p_value=p_value(0.0), ci=ci, n_below=n0, n_above=n1,
                window=(float(lo), float(hi)), k=k, permutations=permutations)


# ---------------------------------------------------------------- everything
@dataclass(frozen=True)
class DiscreteRDResult:
    table: pd.DataFrame
    h: float
    m: float
    m_rule: str
    points_left: int
    points_right: int
    n_left: int
    n_right: int
    randomization: dict


def discrete_rd(x, y, cutoff: float, h: float, m: float | None = None, k: int = 1,
                permutations: int = PERMUTATIONS, seed: int = SEED) -> DiscreteRDResult:
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    if h <= 0:
        raise LocalizedError("err.rdd_bandwidth_positive")
    s = x - cutoff
    inside = np.abs(s) < h
    left_pts, right_pts = len(np.unique(x[inside & (s < 0)])), len(np.unique(x[inside & (s >= 0)]))
    if min(left_pts, right_pts) < 2:
        raise LocalizedError("err.rdd_discrete_points", left=left_pts, right=right_pts)
    n_left, n_right = int((inside & (s < 0)).sum()), int((inside & (s >= 0)).sum())
    if min(n_left, n_right) < MIN_OBS_PER_SIDE:
        raise LocalizedError("err.rdd_bandwidth_sides", h=h, cutoff=cutoff, left=n_left, right=n_right,
                             minimum=MIN_OBS_PER_SIDE)
    w, _ = weights(x, cutoff, h)
    est, se = float(w @ y), ehw_se(x, y, cutoff, h)
    se_cl, clusters = cluster_se(x, y, cutoff, h)
    m_rule = "user" if m is not None else "rule_of_thumb"
    m = float(m) if m is not None else rule_of_thumb_m(x, y, cutoff)
    n_used = n_left + n_right
    rows = [dict(inference="ehw", estimate=est, se=se, m=np.nan, bias_bound=np.nan,
                 ci_low=est - Z_95 * se, ci_high=est + Z_95 * se, p_value=2 * stats.norm.sf(abs(est / se)),
                 n=n_used, clusters=clusters),
            dict(inference="cluster", estimate=est, se=se_cl, m=np.nan, bias_bound=np.nan,
                 ci_low=est - Z_95 * se_cl, ci_high=est + Z_95 * se_cl,
                 p_value=2 * stats.norm.sf(abs(est / se_cl)), n=n_used, clusters=clusters)]
    for factor in M_FACTORS:
        mf = m * factor
        bias = worst_bias(x, cutoff, h, mf)
        half = critical_value(bias / se) * se
        rows.append(dict(inference="honest", estimate=est, se=se, m=mf, bias_bound=bias,
                         ci_low=est - half, ci_high=est + half, p_value=np.nan, n=n_used, clusters=clusters))
    lr = local_randomization(x, y, cutoff, k, permutations, seed)
    rows.append(dict(inference="local_randomization", estimate=lr["estimate"], se=lr["se"], m=np.nan,
                     bias_bound=np.nan, ci_low=lr["ci"][0], ci_high=lr["ci"][1], p_value=lr["p_value"],
                     n=lr["n_below"] + lr["n_above"], clusters=2 * k))
    return DiscreteRDResult(pd.DataFrame(rows), float(h), m, m_rule, left_pts, right_pts,
                            n_left, n_right, lr)


# ---------------------------------------------------------------- world
@dataclass(frozen=True)
class DiscreteRDWorldConfig:
    n: int = 2000
    points: int = 10              # distinct values of X on each side of the cutoff 0
    effect: float = 0.5
    slope: float = 0.5
    curvature: float = 1.0        # f''(x): the true M
    noise: float = 1.0
    seed: int = 42


def discrete_rd_world(cfg: DiscreteRDWorldConfig) -> tuple[pd.DataFrame, dict]:
    """X uniform on 2 * points equally spaced values in [-1, 1), cutoff 0 (a mass point above);
    Y = slope * X + curvature * X^2 / 2 + effect * 1[X >= 0] + noise."""
    if cfg.points < 2:
        raise LocalizedError("err.rdd_discrete_points", left=cfg.points, right=cfg.points)
    rng = np.random.default_rng(cfg.seed)
    support = -1 + np.arange(2 * cfg.points) / cfg.points
    x = rng.choice(support, cfg.n)

    def f(v):
        return cfg.slope * v + cfg.curvature * v ** 2 / 2

    y = f(x) + cfg.effect * (x >= 0) + cfg.noise * rng.standard_normal(cfg.n)
    step = 1 / cfg.points
    window_bias = float(f(0.0) - f(-step))           # bias of the k = 1 difference in means
    return pd.DataFrame({"X": x, "Y": y}), {"effect": cfg.effect, "m": abs(cfg.curvature), "cutoff": 0.0,
                                            "window_bias": window_bias}
