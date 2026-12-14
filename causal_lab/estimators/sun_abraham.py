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
from scipy import stats

from estimators.staggered_did import _wide
from utils.i18n import LocalizedError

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

    # One dummy per (cohort, relative period) observed, except the reference e = -1.
    columns, cell_index = [], {}
    rel = np.full((n_units, n_periods), np.nan)
    for u in range(n_units):
        if np.isfinite(first[u]):
            rel[u] = np.arange(n_periods) - position[first[u]]
    for g in sorted(set(first[np.isfinite(first)].tolist())):
        for e in sorted(set(rel[first == g].ravel().astype(int).tolist())):
            if e != REFERENCE:
                cell_index[(g, e)] = len(columns)
                columns.append((g, e))
    x = np.zeros((n_units, n_periods, len(columns)))
    for u in range(n_units):
        if np.isfinite(first[u]):
            for t in range(n_periods):
                j = cell_index.get((first[u], int(rel[u, t])))
                if j is not None:
                    x[u, t, j] = 1.0
    x = _within(x.reshape(n_units * n_periods, -1), n_units, n_periods)
    yw = _within(y.reshape(-1, 1), n_units, n_periods).ravel()
    xtx_inv = np.linalg.pinv(x.T @ x)
    b = xtx_inv @ x.T @ yw
    resid = yw - x @ b

    # Clustered by unit, fixest small-sample factor; K = coefficients + period effects
    # (the intercept included): unit effects are nested in the clusters.
    n_obs, k = len(yw), len(columns) + n_periods
    scores = (x * resid[:, None]).reshape(n_units, n_periods, -1).sum(axis=1)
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
