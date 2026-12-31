"""
Tests of the LATE assumptions with a binary instrument and treatment and a
continuous outcome (course lecture 10).

Under exclusion, independence and monotonicity, the treated with Z = 1 are
compliers and always-takers, the treated with Z = 0 always-takers only, and so
on. Two families of testable implications follow (for binary Y, the
instrumental inequality of Balke & Pearl, see estimators/iv_bounds.py):

1. Kitagawa (2015). For every interval B of outcome values,
       P(Y in B, D = 1 | Z = 1) >= P(Y in B, D = 1 | Z = 0)
       P(Y in B, D = 0 | Z = 0) >= P(Y in B, D = 0 | Z = 1),
   the strongest testable implications of IV validity. The statistic is the
   largest violation over closed intervals with ends on a grid of the
   outcome's quantiles, each divided by max(xi, sigma(B)), sigma^2(B) =
   lambda P(B)(1 - P(B)) + (1 - lambda) Q(B)(1 - Q(B)) with lambda the
   share of Z = 1 (a variance-weighted Kolmogorov-Smirnov statistic), scaled
   by sqrt(n1 n0 / n). The p-value is a bootstrap that draws both Z-groups
   from the pooled sample (the least favourable null of equal distributions),
   as Kitagawa's procedure. xi = 1 gives the unweighted statistic. The grid
   (GRID points) replaces Kitagawa's all-pairs intervals for speed.
2. Huber & Mellace (2015). With q = P(D = 1 | Z = 0) / P(D = 1 | Z = 1) the
   always-takers' share among the treated with Z = 1, their mean E[Y | D = 1,
   Z = 0] must lie between the means of the lowest and of the highest q
   fraction of Y among the treated with Z = 1; likewise for the never-takers
   with r = P(D = 0 | Z = 1) / P(D = 0 | Z = 0). Four inequalities theta_k <= 0;
   each gets a bootstrap SE and a one-sided p-value, and the joint p-value is
   their Bonferroni minimum (conservative; Huber & Mellace use a refined
   bootstrap of the same moments).

Passing either test cannot confirm the instrument: IV validity is refutable but
not verifiable (Kitagawa 2015, Prop. 1.1), and a violation does not say which
assumption fails.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from causal_lab.utils.i18n import LocalizedError

GRID = 60
DRAWS = 300
SEED = 0
XI = 0.07                     # Kitagawa's trimming constant (he reports 0.07, 0.3 and 1)


def _binary(v, name):
    v = np.asarray(v, float)
    if not np.isin(v, (0.0, 1.0)).all() or len(np.unique(v)) < 2:
        raise LocalizedError("err.compliers_binary", column=name)
    return v.astype(int)


# ---------------------------------------------------------------- Kitagawa
def _interval_probs(y: np.ndarray, d: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """P(Y in [g_a, g_b], D = 1) and P(Y in [g_a, g_b], D = 0) over the group; shape (2, G, G)."""
    out = []
    for dv in (1, 0):
        yy = np.sort(y[d == dv])
        upper = np.searchsorted(yy, grid, side="right")      # count Y <= g_b
        lower = np.searchsorted(yy, grid, side="left")       # count Y < g_a
        out.append(np.clip(upper[None, :] - lower[:, None], 0, None) / len(y))
    return np.array(out)


def _kitagawa_stat(y, d, z, grid, xi):
    p = _interval_probs(y[z == 1], d[z == 1], grid)          # Z = 1
    q = _interval_probs(y[z == 0], d[z == 0], grid)          # Z = 0
    n1, n0 = int((z == 1).sum()), int((z == 0).sum())
    lam = n1 / (n1 + n0)
    valid = np.triu(np.ones((len(grid), len(grid)), bool))
    best = -np.inf
    # D = 1: Q (Z = 0) must not exceed P (Z = 1); D = 0: P must not exceed Q
    for gap, a, b in ((q[0] - p[0], p[0], q[0]), (p[1] - q[1], p[1], q[1])):
        sigma = np.sqrt(lam * a * (1 - a) + (1 - lam) * b * (1 - b))
        best = max(best, float(np.max((gap / np.maximum(xi, sigma))[valid])))
    return np.sqrt(n1 * n0 / (n1 + n0)) * max(best, 0.0)


def kitagawa_test(y, d, z, xi: float = XI, draws: int = DRAWS, seed: int = SEED, grid_size: int = GRID) -> dict:
    y = np.asarray(y, float)
    d, z = _binary(d, "D"), _binary(z, "Z")
    grid = np.unique(np.quantile(y, np.linspace(0, 1, grid_size)))
    stat = _kitagawa_stat(y, d, z, grid, xi)
    rng = np.random.default_rng(seed)
    n, n1 = len(y), int(z.sum())
    sims = []
    for _ in range(draws):
        i = rng.integers(0, n, n)
        zb = np.zeros(n, int)
        zb[:n1] = 1                                          # both groups drawn from the pooled sample
        sims.append(_kitagawa_stat(y[i], d[i], zb, grid, xi))
    sims = np.array(sims)
    return dict(statistic=float(stat), p_value=float((1 + np.sum(sims >= stat - 1e-12)) / (draws + 1)),
                xi=xi, draws=draws, grid=len(grid))


# ---------------------------------------------------------------- Huber-Mellace
def _hm_moments(y, d, z) -> np.ndarray:
    p1 = d[z == 1].mean()
    p0 = d[z == 0].mean()
    if p1 <= p0:
        raise LocalizedError("err.compliers_share", share=p1 - p0)
    out = []
    y11, y10 = np.sort(y[(d == 1) & (z == 1)]), y[(d == 1) & (z == 0)]
    y00, y01 = np.sort(y[(d == 0) & (z == 0)]), y[(d == 0) & (z == 1)]
    for top, other, share in ((y11, y10, p0 / p1), (y00, y01, (1 - p1) / (1 - p0))):
        if len(other) == 0 or len(top) == 0:
            out.extend([np.nan, np.nan])
            continue
        k = max(1, int(round(share * len(top))))
        out.append(top[:k].mean() - other.mean())            # mean of the lowest share <= the type's mean
        out.append(other.mean() - top[-k:].mean())           # the type's mean <= mean of the highest share
    return np.array(out)


def huber_mellace_test(y, d, z, draws: int = DRAWS, seed: int = SEED) -> pd.DataFrame:
    y = np.asarray(y, float)
    d, z = _binary(d, "D"), _binary(z, "Z")
    theta = _hm_moments(y, d, z)
    rng = np.random.default_rng(seed)
    n = len(y)
    boots = []
    for _ in range(draws):
        i = rng.integers(0, n, n)
        try:
            boots.append(_hm_moments(y[i], d[i], z[i]))
        except LocalizedError:
            continue
    boots = np.array(boots)
    se = np.nanstd(boots, axis=0, ddof=1)
    p = stats.norm.sf(theta / se)                            # H0: theta <= 0
    rows = [dict(moment=name, theta=float(t), se=float(s), p_value=float(pv))
            for name, t, s, pv in zip(("always_low", "always_high", "never_low", "never_high"), theta, se, p)]
    rows.append(dict(moment="joint", theta=float(np.nanmax(theta / se)), se=np.nan,
                     p_value=float(min(1.0, 4 * np.nanmin(p)))))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- world
@dataclass(frozen=True)
class LateTestWorldConfig:
    n: int = 2000
    compliers: float = 0.5
    always_takers: float = 0.2
    defiers: float = 0.0
    exclusion_violation: float = 0.0     # direct effect of Z on Y
    effect: float = 1.0
    seed: int = 42


def late_test_world(cfg: LateTestWorldConfig) -> tuple[pd.DataFrame, dict]:
    never = 1 - cfg.compliers - cfg.always_takers - cfg.defiers
    if min(never, cfg.compliers, cfg.always_takers, cfg.defiers) < -1e-12:
        raise LocalizedError("err.bp_shares")
    rng = np.random.default_rng(cfg.seed)
    shares = np.clip([never, cfg.compliers, cfg.always_takers, cfg.defiers], 0, None)
    kind = rng.choice(4, cfg.n, p=shares / shares.sum())     # never, complier, always, defier
    d1 = np.isin(kind, (1, 2)).astype(int)
    d0 = np.isin(kind, (2, 3)).astype(int)
    z = rng.binomial(1, 0.5, cfg.n)
    d = np.where(z == 1, d1, d0)
    level = np.array([-1.0, 0.0, 1.0, -2.5])[kind]          # types differ in Y(0): selection; defiers far below
    y = level + cfg.effect * d + cfg.exclusion_violation * z + rng.standard_normal(cfg.n)
    return pd.DataFrame({"Y": y, "D": d, "Z": z}), dict(valid=bool(cfg.defiers == 0 and cfg.exclusion_violation == 0))
