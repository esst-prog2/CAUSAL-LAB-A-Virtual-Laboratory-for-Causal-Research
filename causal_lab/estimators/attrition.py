"""
Testing attrition bias with a baseline outcome (course lecture 23; Ghanem,
Hirshleifer & Ortiz-Becerra 2026).

A randomized experiment with a baseline outcome Y0 for everyone and an
endline outcome Y1 observed only for respondents (R = 1). Two estimands and
two identifying assumptions:

* ATE-R, the effect among respondents, E[Y1(1) - Y1(0) | R = 1], identified
  by the respondents' difference in means under IVal-R: the unobservables
  are independent of D given R (random assignment holds within respondents
  and within attritors);
* ATE, the effect in the study population, identified by the same
  difference under IVal-P: the unobservables are independent of R given D
  (response ignorable).

Neither is testable on Y1, but each implies a sharp restriction on Y0:
IVal-R that Y0 has the same distribution in the two arms among respondents
and among attritors; IVal-P that Y0 has the same distribution in all four
(D, R) cells. Both are tested here by means (Wald tests with the cells'
variances) and by distributions (Kolmogorov-Smirnov statistics with a
permutation of D within response strata for IVal-R and of the (D, R) labels
for IVal-P).

The usual check compares attrition rates between arms. Equal rates are
neither necessary (rates can differ while IVal-P holds, when response does
not depend on the unobservables) nor sufficient (rates can be equal while
response selects on the unobservables differently in each arm).

The world: u ~ N(0, 1) drives Y0 = u + e0, Y1(0) = u + e1 and the effect
tau(u) = effect + heterogeneity * u. Response in arm d is
1{a_d + s_d u + v > 0}, with a_d set so that the response rate is the chosen
r_d whatever the selection s_d.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from causal_lab.estimators.common import Z_95
from causal_lab.utils.i18n import LocalizedError

PRESETS = {
    # equal attrition, response unrelated to u: both assumptions hold
    "ignorable": dict(rate_control=0.8, rate_treated=0.8, sel_control=0.0, sel_treated=0.0),
    # different rates, response unrelated to u: the rate test rejects, both assumptions hold
    "differential_rates": dict(rate_control=0.85, rate_treated=0.7, sel_control=0.0, sel_treated=0.0),
    # same selection on u in both arms, same rates: IVal-R holds, IVal-P fails
    "same_selection": dict(rate_control=0.75, rate_treated=0.75, sel_control=1.0, sel_treated=1.0),
    # selection on u in one arm only, same rates: the rate test passes, both assumptions fail
    "differential_selection": dict(rate_control=0.75, rate_treated=0.75, sel_control=0.0, sel_treated=1.0),
}


@dataclass(frozen=True)
class AttritionConfig:
    n: int = 2000
    rate_control: float = 0.8
    rate_treated: float = 0.8
    sel_control: float = 0.0
    sel_treated: float = 0.0
    effect: float = 0.3
    heterogeneity: float = 0.3
    seed: int = 42


def _check(cfg: AttritionConfig) -> None:
    if cfg.n < 100 or not (0.05 <= cfg.rate_control <= 0.99 and 0.05 <= cfg.rate_treated <= 0.99):
        raise LocalizedError("err.attr_design")


def _draw(cfg: AttritionConfig, n: int, rng):
    u = rng.standard_normal(n)
    d = rng.permutation(np.arange(n) < n // 2).astype(float)
    y0 = u + rng.standard_normal(n)
    y1_0 = u + rng.standard_normal(n)
    tau = cfg.effect + cfg.heterogeneity * u
    a = np.where(d == 1, stats.norm.ppf(cfg.rate_treated) * np.sqrt(1 + cfg.sel_treated ** 2),
                 stats.norm.ppf(cfg.rate_control) * np.sqrt(1 + cfg.sel_control ** 2))
    s = np.where(d == 1, cfg.sel_treated, cfg.sel_control)
    r = (a + s * u + rng.standard_normal(n) > 0).astype(float)
    return u, d, y0, y1_0 + d * tau, r, tau


def attrition_world(cfg: AttritionConfig) -> pd.DataFrame:
    _check(cfg)
    u, d, y0, y1, r, _ = _draw(cfg, cfg.n, np.random.default_rng(cfg.seed))
    return pd.DataFrame({"d": d, "y0": y0, "r": r, "y1": np.where(r == 1, y1, np.nan)})


def attrition_truth(cfg: AttritionConfig) -> dict:
    """ATE and ATE-R (effect among the units that respond under the assignment they get), on 2 million draws."""
    _check(cfg)
    u, d, y0, y1, r, tau = _draw(cfg, 2_000_000, np.random.default_rng(12345))
    return dict(ate=float(cfg.effect), ate_r=float(tau[r == 1].mean()))


# ------------------------------------------------------------------ tests
def _ks(a: np.ndarray, b: np.ndarray) -> float:
    """sqrt(n_a n_b / (n_a + n_b)) times the two-sample Kolmogorov-Smirnov distance."""
    if len(a) == 0 or len(b) == 0:
        return 0.0
    grid = np.sort(np.concatenate([a, b]))
    fa = np.searchsorted(np.sort(a), grid, side="right") / len(a)
    fb = np.searchsorted(np.sort(b), grid, side="right") / len(b)
    return float(np.sqrt(len(a) * len(b) / (len(a) + len(b))) * np.abs(fa - fb).max())


def _stat_r(y0, d, r) -> float:
    return sum(_ks(y0[(d == 1) & (r == k)], y0[(d == 0) & (r == k)]) for k in (0, 1))


def _stat_p(y0, d, r) -> float:
    return sum(_ks(y0[(d == a) & (r == k)], y0[~((d == a) & (r == k))]) for a in (0, 1) for k in (0, 1))


class _SortedKS:
    """The statistics of _stat_r and _stat_p for many relabellings of the same y0, with y0
    sorted once: the empirical CDFs of two groups at every pooled value are cumulative
    counts at the ends of the tie groups of the sorted pooled sample, divided by the group
    sizes, so the numbers are those of _ks (same integer counts, same divisions)."""

    def __init__(self, y0, r):
        order = np.argsort(y0, kind="stable")
        self.order, self.last = order, self._ends(y0[order])
        self.strata = []
        for k in (0, 1):
            pos = order[r[order] == k]
            self.strata.append((pos, self._ends(y0[pos])))

    @staticmethod
    def _ends(v):
        return np.flatnonzero(np.r_[v[1:] != v[:-1], True]) if len(v) else np.zeros(0, int)

    @staticmethod
    def _ks(in_a, ends) -> float:
        na = int(in_a.sum())
        nb = len(in_a) - na
        if na == 0 or nb == 0:
            return 0.0
        ca = np.cumsum(in_a)[ends]
        cb = (ends + 1) - ca
        return float(np.sqrt(na * nb / (na + nb)) * np.abs(ca / na - cb / nb).max())

    def stat_r(self, d) -> float:
        return sum(self._ks(d[pos] == 1, ends) for pos, ends in self.strata)

    def stat_p(self, d, r) -> float:
        ds, rs = d[self.order], r[self.order]
        return sum(self._ks((ds == a) & (rs == k), self.last) for a in (0, 1) for k in (0, 1))


def attrition_tests(d, y0, r, permutations: int = 499, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cell summary and the four tests: attrition rates, IVal-R and IVal-P by means and by distributions."""
    d, y0, r = (np.asarray(a, float) for a in (d, y0, r))
    if not (np.isin(d, (0, 1)).all() and np.isin(r, (0, 1)).all()) or len(d) != len(y0) or len(d) != len(r):
        raise LocalizedError("err.attr_inputs")
    cells = {}
    for a in (0, 1):
        for k in (0, 1):
            v = y0[(d == a) & (r == k)]
            if len(v) < 5:
                raise LocalizedError("err.attr_cells")
            cells[(a, k)] = (len(v), float(v.mean()), float(v.var(ddof=1)) / len(v))
    summary = pd.DataFrame([dict(arm=a, responded=k, n=c[0], mean_y0=c[1], se=np.sqrt(c[2]))
                            for (a, k), c in cells.items()])
    rows = []
    # 1. differential attrition rate
    p1, p0 = 1 - r[d == 1].mean(), 1 - r[d == 0].mean()
    n1, n0 = (d == 1).sum(), (d == 0).sum()
    se = np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
    z = (p1 - p0) / se if se > 0 else 0.0
    rows.append(dict(test="rate", statistic=float(z), df=1, p_value=float(2 * stats.norm.sf(abs(z))),
                     value=float(p1 - p0)))
    # 2. IVal-R, means: mu(1, r) = mu(0, r) for r = 0, 1 (independent cells)
    diffs = np.array([cells[(1, k)][1] - cells[(0, k)][1] for k in (0, 1)])
    var = np.array([cells[(1, k)][2] + cells[(0, k)][2] for k in (0, 1)])
    stat = float((diffs ** 2 / var).sum())
    rows.append(dict(test="ivalr_mean", statistic=stat, df=2, p_value=float(stats.chi2.sf(stat, 2)), value=np.nan))
    # 3. IVal-P, means: the four cell means equal (contrasts against cell (0, 0))
    keys = [(0, 1), (1, 0), (1, 1)]
    c = np.array([cells[k][1] - cells[(0, 0)][1] for k in keys])
    V = np.full((3, 3), cells[(0, 0)][2]) + np.diag([cells[k][2] for k in keys])
    stat = float(c @ np.linalg.solve(V, c))
    rows.append(dict(test="ivalp_mean", statistic=stat, df=3, p_value=float(stats.chi2.sf(stat, 3)), value=np.nan))
    # 4-5. distributional tests by permutation
    rng = np.random.default_rng(seed)
    t_r, t_p = _stat_r(y0, d, r), _stat_p(y0, d, r)
    fast = _SortedKS(y0, r) if np.isfinite(y0).all() else None
    ge_r = ge_p = 0
    idx_strata = [np.flatnonzero(r == k) for k in (0, 1)]
    for _ in range(permutations):
        dp = d.copy()
        for idx in idx_strata:
            dp[idx] = rng.permutation(d[idx])
        ge_r += (fast.stat_r(dp) if fast else _stat_r(y0, dp, r)) >= t_r
        perm = rng.permutation(len(d))
        ge_p += (fast.stat_p(d[perm], r[perm]) if fast else _stat_p(y0, d[perm], r[perm])) >= t_p
    rows.append(dict(test="ivalr_ks", statistic=t_r, df=np.nan, p_value=(1 + ge_r) / (1 + permutations),
                     value=np.nan))
    rows.append(dict(test="ivalp_ks", statistic=t_p, df=np.nan, p_value=(1 + ge_p) / (1 + permutations),
                     value=np.nan))
    return summary, pd.DataFrame(rows)


def respondent_estimate(d, y1, r) -> dict:
    """Difference in endline means among respondents: ATE-R under IVal-R, ATE under IVal-P."""
    d, y1, r = (np.asarray(a, float) for a in (d, y1, r))
    a, b = y1[(r == 1) & (d == 1)], y1[(r == 1) & (d == 0)]
    if len(a) < 2 or len(b) < 2:
        raise LocalizedError("err.attr_cells")
    est = float(a.mean() - b.mean())
    se = float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))
    return dict(estimate=est, se=se, ci_low=est - Z_95 * se, ci_high=est + Z_95 * se)
