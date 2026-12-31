"""
Two heterogeneity-robust estimators for staggered adoption (course lecture 13,
slides 20-21 and 24).

Imputation (Borusyak, Jaravel & Spiess 2024).
  1. Fit Y_it = alpha_i + lambda_t + e_it by OLS on the untreated
     observations only (D_it = 0: never-treated units, and treated units
     before their adoption).
  2. Impute the untreated outcome of each treated observation,
     Y_it(0) = alpha_i + lambda_t, and take tau_it = Y_it - Y_it(0).
  3. Average: the ATT gives every treated observation the same weight; the
     event-study effect at horizon h averages the treated observations h
     periods after adoption.
  The estimate is linear in Y, tau_w = sum_it v_it Y_it, with v_it = w_it on
  treated observations and v = -Z0 (Z0'Z0)^-1 Z1' w on untreated ones (Z the
  fixed-effect dummies). It equals the coefficients of a TWFE regression with
  one dummy per treated observation, averaged with w. Standard error: the
  conservative clustered variance of BJS (Theorem 3),
      sum_i (sum_t v_it e_it)^2,
  with e_it the step-1 residual on untreated observations and tau_it minus the
  mean tau of its cohort x period cell on treated ones. Units treated from
  the first period have no untreated observation and are dropped, as are
  treated observations in a period with no untreated unit.

DID_M (de Chaisemartin & D'Haultfoeuille 2020), binary absorbing treatment.
  For each period t, the joiners (first treated at t) are compared with the
  units untreated at both t - 1 and t:
      DID_t = mean_joiners(Y_t - Y_t-1) - mean_stable(Y_t - Y_t-1),
  and DID_M averages DID_t with weights proportional to the number of
  joiners. It targets the effect in the period of switching, not the later
  ones. Here it equals the cohort-size-weighted average of the Callaway &
  Sant'Anna ATT(g, g) with not-yet-treated controls. Standard error: bootstrap
  of the units (999 draws, seed 0), as the lecture names for dCDH.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse, stats
from scipy.sparse.linalg import spsolve

from causal_lab.estimators.staggered_did import _wide
from causal_lab.utils.i18n import LocalizedError

DCDH_DRAWS = 999
DCDH_SEED = 0


@dataclass
class ImputationResult:
    att: float
    se: float
    ci_low: float
    ci_high: float
    p_value: float
    event_study: pd.DataFrame      # horizon, estimate, se, ci_low, ci_high, n_obs
    n_units: int
    n_treated_obs: int
    n_dropped_units: int


def _normal(est: float, se: float) -> tuple[float, float, float]:
    q = stats.norm.ppf(0.975)
    return est - q * se, est + q * se, float(2 * stats.norm.sf(abs(est / se))) if se > 0 else float("nan")


def _dummies(units: np.ndarray, periods: np.ndarray, n_units: int, n_periods: int):
    """Sparse unit and period dummies (period 0 dropped for identification)."""
    n = len(units)
    rows = np.r_[np.arange(n), np.arange(n)[periods > 0]]
    cols = np.r_[units, n_units + periods[periods > 0] - 1]
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n_units + n_periods - 1))


def imputation_did(df: pd.DataFrame, outcome_col: str = "Y", unit_col: str = "unit", time_col: str = "period",
                   treatment_col: str = "D") -> ImputationResult:
    y, periods, first, _ = _wide(df, outcome_col, unit_col, time_col, treatment_col)
    keep = ~(first <= periods[0])                       # untreated at least once
    y, first = y[keep], first[keep]
    n_units, n_periods = y.shape
    if n_units < 2 or not np.isfinite(first).any():
        raise LocalizedError("err.imputation_no_treated")
    unit_idx = np.repeat(np.arange(n_units), n_periods)
    period_idx = np.tile(np.arange(n_periods), n_units)
    yy = y.ravel()
    treated = np.repeat(first, n_periods) <= np.tile(periods, n_units)
    untreated_periods = set(period_idx[~treated])
    target = treated & np.isin(period_idx, list(untreated_periods))
    z0 = _dummies(unit_idx[~treated], period_idx[~treated], n_units, n_periods)
    z1 = _dummies(unit_idx[target], period_idx[target], n_units, n_periods)
    gram = (z0.T @ z0).tocsc()
    coef = spsolve(gram, z0.T @ yy[~treated])
    resid0 = yy[~treated] - z0 @ coef
    tau = yy[target] - z1 @ coef
    cohort = np.repeat(first, n_periods)[target]
    per = period_idx[target]
    horizon = per - np.searchsorted(periods, cohort)

    units0, units1 = unit_idx[~treated], unit_idx[target]

    def leave_out(w: np.ndarray) -> np.ndarray:
        """tau_it minus the w^2-weighted mean tau of the other treated
        observations of its cohort x period cell (of its cohort when it is
        alone in the cell), as in BJS's leave-out variance."""
        out = np.zeros(len(tau))
        w2 = w ** 2
        for keys in ((cohort, per), (cohort,)):
            frame = pd.DataFrame({"k%d" % i: k for i, k in enumerate(keys)})
            s_wt = pd.Series(w2 * tau).groupby([frame[c] for c in frame]).transform("sum").to_numpy()
            s_w = pd.Series(w2).groupby([frame[c] for c in frame]).transform("sum").to_numpy()
            other = s_w - w2
            ok = (other > 0) & (out == 0) & (w2 > 0)
            out[ok] = tau[ok] - (s_wt[ok] - w2[ok] * tau[ok]) / other[ok]
        return out

    def aggregate(w: np.ndarray) -> tuple[float, float]:
        """Estimate and BJS conservative SE for weights w on the treated obs."""
        v0 = -(z0 @ spsolve(gram, z1.T @ w))
        contrib = np.bincount(units0, v0 * resid0, n_units) + np.bincount(units1, w * leave_out(w), n_units)
        return float(w @ tau), float(np.sqrt(np.sum(contrib ** 2)))

    n1 = int(target.sum())
    att, se = aggregate(np.full(n1, 1 / n1))
    rows = []
    for h in sorted(set(horizon)):
        mask = horizon == h
        est, s = aggregate(mask / mask.sum())
        lo, hi, _ = _normal(est, s)
        rows.append(dict(horizon=int(h), estimate=est, se=s, ci_low=lo, ci_high=hi, n_obs=int(mask.sum())))
    lo, hi, p = _normal(att, se)
    return ImputationResult(att, se, lo, hi, p, pd.DataFrame(rows), n_units, n1, int((~keep).sum()))


@dataclass
class DIDMResult:
    estimate: float
    se: float
    ci_low: float
    ci_high: float
    p_value: float
    by_period: pd.DataFrame         # period, did, n_joiners, n_stable
    n_switchers: int
    draws: int


def _did_m(dy: np.ndarray, first: np.ndarray, periods: np.ndarray) -> tuple[float, list]:
    """dy: units x (T - 1) first differences, column k = period k+1 minus k."""
    total, weight, parts = 0.0, 0, []
    for k in range(1, len(periods)):
        t = periods[k]
        joiners = first == t
        stable = first > t
        if joiners.any() and stable.any():
            did = dy[joiners, k - 1].mean() - dy[stable, k - 1].mean()
            parts.append((t, did, int(joiners.sum()), int(stable.sum())))
            total += joiners.sum() * did
            weight += joiners.sum()
    return (total / weight if weight else float("nan")), parts


def did_m(df: pd.DataFrame, outcome_col: str = "Y", unit_col: str = "unit", time_col: str = "period",
          treatment_col: str = "D", draws: int = DCDH_DRAWS, seed: int = DCDH_SEED) -> DIDMResult:
    y, periods, first, _ = _wide(df, outcome_col, unit_col, time_col, treatment_col)
    dy = np.diff(y, axis=1)
    est, parts = _did_m(dy, first, periods)
    if not parts:
        raise LocalizedError("err.didm_no_switchers")
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(draws):
        idx = rng.integers(0, len(y), len(y))
        b, _ = _did_m(dy[idx], first[idx], periods)
        if np.isfinite(b):
            boot.append(b)
    se = float(np.std(boot, ddof=1))
    lo, hi, p = _normal(est, se)
    by = pd.DataFrame(parts, columns=["period", "did", "n_joiners", "n_stable"])
    return DIDMResult(float(est), se, lo, hi, p, by, int(by["n_joiners"].sum()), len(boot))
