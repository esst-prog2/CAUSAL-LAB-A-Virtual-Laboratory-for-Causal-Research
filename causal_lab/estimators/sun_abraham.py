"""
Sun & Abraham (2021) interaction-weighted event-study estimator for staggered
adoption (course lecture 13).

A TWFE event study pools cohorts that adopt at different dates; with effects
that differ across cohorts, each relative-period coefficient is contaminated
by the effects at other relative periods. Sun & Abraham saturate the model
instead: one coefficient per adoption cohort g and relative period e = t - g,

    Y_it = alpha_i + lambda_t + sum_g sum_{e != -1} delta_{g,e} 1{G_i = g} 1{t - g = e} + u_it,

with the never-treated units as the only control group and e = -1 as the
reference. Each delta_{g,e} is then a clean DiD of cohort g against the
never-treated, between periods g + e and g - 1 (CATT_{g,e} under parallel
trends and no anticipation). They are averaged with the cohorts' shares:

    event study   ATT(e) = sum_g delta_{g,e} * n_g / sum_{g at e} n_g
    overall ATT   average of delta_{g,e} over e >= 0, weighted by the number
                  of treated observations in each (g, e) cell

as R fixest's sunab() and aggregate(agg = "ATT") do. Standard errors are
clustered by unit with fixest's small-sample factor, G/(G - 1) x (N - 1)/(N - K),
where K counts the coefficients and the period effects (unit effects are
nested in the clusters); the aggregates get w' V w. Units treated from the
first period have no reference period and are dropped; without never-treated
units the estimator is refused (it needs a clean control group).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse, stats

from causal_lab.estimators.staggered_did import _wide
from causal_lab.utils.i18n import LocalizedError

REFERENCE = -1


@dataclass
class SunAbrahamResult:
    att: float
    se: float
    ci_low: float
    ci_high: float
    p_value: float
    event_study: pd.DataFrame       # rel_period, estimate, se, ci_low, ci_high
    cells: pd.DataFrame             # cohort, rel_period, estimate, se, n_units
    n_units: int
    n_clusters: int
    n_always_treated: int
    n_dropped: int


def _within(m: np.ndarray, n_units: int, n_periods: int) -> np.ndarray:
    """Two-way within transformation of each column of a (units*periods) x k
    matrix ordered unit by unit (balanced panel)."""
    cube = m.reshape(n_units, n_periods, -1)
    out = cube - cube.mean(axis=1, keepdims=True) - cube.mean(axis=0, keepdims=True) \
        + cube.mean(axis=(0, 1), keepdims=True)
    return out.reshape(n_units * n_periods, -1)


def estimate_sun_abraham(df: pd.DataFrame, outcome_col: str = "Y", treatment_col: str = "D",
                         unit_col: str = "unit", time_col: str = "period") -> SunAbrahamResult:
    data = df[[unit_col, time_col, outcome_col, treatment_col]].dropna()
    y, periods, first, n_dropped = _wide(data, outcome_col, unit_col, time_col, treatment_col)
    always = np.isfinite(first) & (first <= periods[0])
    keep = ~always
    y, first = y[keep], first[keep]
    if not np.isfinite(first).any():
        raise LocalizedError("err.no_variation", column=treatment_col)
    if np.isfinite(first).all():
        raise LocalizedError("err.sa_no_never_treated")
    n_units, n_periods = y.shape
    position = {p: i for i, p in enumerate(periods)}

    # One dummy per (cohort, relative period) observed, except the reference e = -1,
    # ordered by cohort then relative period. Each row (unit, period) has at most one.
    treated_units = np.flatnonzero(np.isfinite(first))
    uu = np.repeat(treated_units, n_periods)
    tt = np.tile(np.arange(n_periods), len(treated_units))
    ee = tt - np.repeat([position[f] for f in first[treated_units]], n_periods)
    pairs, inverse = np.unique(np.column_stack([first[uu], ee]), axis=0, return_inverse=True)
    kept = pairs[:, 1] != REFERENCE
    columns = [(float(g), int(e)) for g, e in pairs[kept]]
    col = np.where(kept, np.cumsum(kept) - 1, -1)[inverse.ravel()]
    on = col >= 0
    unit_of, period_of, col = uu[on], tt[on], col[on]
    n_cells, n_obs = len(columns), n_units * n_periods
    rows = unit_of * n_periods + period_of
    dummies = sparse.csr_matrix((np.ones(len(rows)), (rows, col)), shape=(n_obs, n_cells))

    # The regression on the two-way demeaned dummies M X, without forming that
    # dense (units x periods) x cells matrix: with A = X'U and B = X'P the cell
    # counts by unit and by period and s = X'1 (balanced panel),
    #   (MX)'(MX) = X'MX = diag(s) - A A'/T - B B'/N + s s'/(NT),  (MX)'My = X'My,
    # the fitted values are M(X b), and the unit-clustered scores
    #   sum_t (MX)_ut r_ut = sum_t X_ut r_ut - A_u rho_u / T - sum_t B_t r_ut / N + s rho_u / (NT)
    # with rho_u = sum_t r_ut. The same numbers as the dense computation up to rounding.
    by_unit = np.zeros((n_cells, n_units)); np.add.at(by_unit, (col, unit_of), 1.0)
    by_period = np.zeros((n_cells, n_periods)); np.add.at(by_period, (col, period_of), 1.0)
    count = np.bincount(col, minlength=n_cells).astype(float)
    gram = (np.diag(count) - by_unit @ by_unit.T / n_periods - by_period @ by_period.T / n_units
            + np.outer(count, count) / n_obs)
    yw = _within(y.reshape(-1, 1), n_units, n_periods).ravel()
    xtx_inv = np.linalg.pinv(gram)
    b = xtx_inv @ (dummies.T @ yw)
    resid = yw - _within((dummies @ b)[:, None], n_units, n_periods).ravel()
    r_cube = resid.reshape(n_units, n_periods)
    rho = r_cube.sum(axis=1)
    direct = sparse.csr_matrix((resid[rows], (unit_of, col)), shape=(n_units, n_cells)).toarray()
    scores = (direct - by_unit.T / n_periods * rho[:, None] - r_cube @ by_period.T / n_units
              + np.outer(rho, count) / n_obs)

    # Clustered by unit, fixest small-sample factor; K = coefficients + period effects
    # (the intercept included): unit effects are nested in the clusters.
    k = n_cells + n_periods
    factor = n_units / (n_units - 1) * (n_obs - 1) / (n_obs - k)
    v = factor * xtx_inv @ (scores.T @ scores) @ xtx_inv
    dof = n_units - 1

    cohort_size = {g: int(np.sum(first == g)) for g, _ in columns}
    cells = pd.DataFrame({"cohort": [g for g, _ in columns], "rel_period": [e for _, e in columns],
                          "estimate": b, "se": np.sqrt(np.diag(v)),
                          "n_units": [cohort_size[g] for g, _ in columns]})
    q = stats.t.ppf(0.975, dof)

    def combine(weights: np.ndarray) -> tuple[float, float]:
        return float(weights @ b), float(np.sqrt(weights @ v @ weights))

    rows = []
    for e in sorted(set(cells["rel_period"])):
        w = np.where(cells["rel_period"] == e, cells["n_units"], 0.0)
        est, se = combine(w / w.sum())
        rows.append((int(e), est, se, est - q * se, est + q * se))
    event = pd.DataFrame(rows, columns=["rel_period", "estimate", "se", "ci_low", "ci_high"])
    w = np.where(cells["rel_period"] >= 0, cells["n_units"], 0.0)      # one observation per unit and cell
    if w.sum() == 0:
        raise LocalizedError("err.cs_no_cells")
    att, se = combine(w / w.sum())
    p = float(2 * stats.t.sf(abs(att / se), dof)) if se > 0 else float("nan")
    return SunAbrahamResult(att=att, se=se, ci_low=att - q * se, ci_high=att + q * se, p_value=p,
                            event_study=event, cells=cells, n_units=n_units, n_clusters=n_units,
                            n_always_treated=int(always.sum()), n_dropped=n_dropped)
