"""
Conformal inference for one treated unit (course lecture 14; Chernozhukov,
Wuthrich & Zhu 2021).

Data: the treated unit's outcomes y1 (T periods, the last T* after the
treatment) and the donors' outcomes Y0 (T x J). To test the sharp null that
the effect is theta_t in each post period:

1. Subtract theta_t from the treated unit's post-treatment outcomes; under the
   null this is Y1t(0) in every period.
2. Fit the counterfactual model on ALL T periods of the adjusted data, so that
   pre- and post-treatment periods are treated alike, and take the residuals
   u_t = adjusted y1_t - fitted_t.
3. Statistic over the post periods: S_q(u) = ((1 / sqrt(T*)) sum |u_t|^q)^(1/q),
   q = 1 or 2 (power against persistent effects) or q = inf (the largest
   residual, power against a large transient effect).
4. p-value = share of permutations pi of the T residuals with
   S_q(u_pi) >= S_q(u). Moving-block permutations are the T cyclic shifts
   t -> t + j (mod T): valid under stationarity and weak dependence. i.i.d.
   permutations (PERMUTATIONS random draws plus the identity) are exact when
   the residuals are exchangeable.

Counterfactual models (both fitted on all T periods, as the method needs):
"sc" the canonical synthetic control (weights on the simplex, no intercept;
the NNLS solver of the synthetic control estimator) and "did" (the donor
mean plus a level shift).

Confidence sets invert the test. For a constant effect theta the set
{theta : p(theta) > alpha} is found by marching out from the synthetic
control estimate in doubling steps until rejection, then bisecting; a grid
between the two ends checks that the set has no hole. For each post period
alone (the test run on the pre periods plus that one period, T* = 1, so the
smallest p-value is 1 / (T0 + 1)) the same inversion gives a per-period
interval; it is unbounded when 1 / (T0 + 1) > alpha.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from causal_lab.utils.i18n import LocalizedError

PERMUTATIONS = 2000
SEED = 0
BISECTIONS = 40
MAX_DOUBLINGS = 30
HOLE_GRID = 41
METHODS = ("sc", "did")
SCHEMES = ("moving_block", "iid")


def _simplex_ls(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    from causal_lab.estimators.synthetic_control import _simplex_weights
    return _simplex_weights(y, x, np.ones(len(y)))


def fitted(y1: np.ndarray, y0: np.ndarray, method: str) -> np.ndarray:
    """The counterfactual model fitted on every period given."""
    if method == "sc":
        return y0 @ _simplex_ls(y1, y0)
    if method == "did":
        m = y0.mean(axis=1)
        return m + (y1 - m).mean()
    raise LocalizedError("err.conformal_method", method=method)


def residuals(y1, y0, n_pre: int, theta, method: str) -> np.ndarray:
    adjusted = np.asarray(y1, float).copy()
    adjusted[n_pre:] -= theta
    return adjusted - fitted(adjusted, y0, method)


def statistic(u_post: np.ndarray, q: float) -> np.ndarray:
    """S_q over the last axis."""
    a = np.abs(u_post)
    if np.isinf(q):
        return a.max(axis=-1)
    return ((a ** q).sum(axis=-1) / np.sqrt(a.shape[-1])) ** (1 / q)


def p_value(u: np.ndarray, n_pre: int, q: float = 1, scheme: str = "moving_block") -> float:
    t = len(u)
    s0 = statistic(u[n_pre:], q)
    if scheme == "moving_block":
        idx = (np.arange(t)[None, :] + np.arange(t)[:, None]) % t
        s = statistic(u[idx][:, n_pre:], q)
        return float(np.mean(s >= s0 - 1e-12 * (1 + abs(s0))))
    if scheme == "iid":
        rng = np.random.default_rng(SEED)
        perms = np.argsort(rng.random((PERMUTATIONS, t)), axis=1)
        s = statistic(u[perms][:, n_pre:], q)
        return float((1 + np.sum(s >= s0 - 1e-12 * (1 + abs(s0)))) / (PERMUTATIONS + 1))
    raise LocalizedError("err.conformal_scheme", scheme=scheme)


def null_test(y1, y0, n_pre: int, theta, method: str = "sc", q: float = 1, scheme: str = "moving_block") -> float:
    """p-value of the sharp null 'effect = theta' (scalar or one value per post period)."""
    return p_value(residuals(y1, y0, n_pre, theta, method), n_pre, q, scheme)


def _invert(pfun, center: float, step: float, alpha: float) -> tuple[float, float, bool]:
    """(low, high, has_hole) of {theta : pfun(theta) > alpha} around center;
    low/high are infinite when no rejection is found; nan, nan when center is
    rejected and no accepted point is found on a grid around it."""
    step = max(step, 1e-8)
    if pfun(center) <= alpha:
        grid = center + step * np.linspace(-20, 20, 161)
        ok = [g for g in grid if pfun(g) > alpha]
        if not ok:
            return np.nan, np.nan, False
        center = ok[len(ok) // 2]
    ends = []
    for sign in (-1, 1):
        inside, h = center, step
        for _ in range(MAX_DOUBLINGS):
            out = center + sign * h
            if pfun(out) <= alpha:
                break
            inside, h = out, 2 * h
        else:
            ends.append(sign * np.inf)
            continue
        for _ in range(BISECTIONS):
            mid = (inside + out) / 2
            if pfun(mid) > alpha:
                inside = mid
            else:
                out = mid
        ends.append(inside)
    low, high = ends
    hole = False
    if np.isfinite(low) and np.isfinite(high) and high > low:
        hole = any(pfun(g) <= alpha for g in np.linspace(low, high, HOLE_GRID)[1:-1])
    return float(low), float(high), hole


@dataclass(frozen=True)
class ConformalResult:
    p_zero: pd.DataFrame        # p-value of "no effect in any post period", by method, q and scheme
    constant: pd.DataFrame      # confidence set for a constant effect, by method
    per_period: pd.DataFrame    # interval for each post period (moving block, q irrelevant)
    alpha: float
    n_pre: int
    n_post: int


def conformal(y1, y0, n_pre: int, periods=None, alpha: float = 0.05, q: float = 1,
              methods=METHODS) -> ConformalResult:
    y1, y0 = np.asarray(y1, float), np.asarray(y0, float)
    t = len(y1)
    if y0.ndim != 2 or y0.shape[0] != t or y0.shape[1] < 1:
        raise LocalizedError("err.conformal_shape")
    if n_pre < 2 or n_pre >= t:
        raise LocalizedError("err.conformal_periods", pre=n_pre, post=t - n_pre)
    periods = np.arange(t) if periods is None else np.asarray(periods)
    rows = []
    for method in methods:
        for qq in (1, 2, np.inf):
            for scheme in SCHEMES:
                rows.append({"method": method, "q": qq, "scheme": scheme,
                             "p_value": null_test(y1, y0, n_pre, 0.0, method, qq, scheme)})
    p_zero = pd.DataFrame(rows)

    sc_fit = y0 @ _simplex_ls(y1[:n_pre], y0[:n_pre])
    gaps = y1 - sc_fit
    step = 0.5 * float(np.std(gaps[:n_pre])) + 1e-3 * (1 + float(np.abs(gaps).max()))
    const = []
    for method in methods:
        center = float(gaps[n_pre:].mean())
        low, high, hole = _invert(lambda th: null_test(y1, y0, n_pre, th, method, q), center, step, alpha)
        const.append({"method": method, "estimate": center, "ci_low": low, "ci_high": high, "hole": hole})
    per = []
    for k in range(n_pre, t):
        keep = np.r_[np.arange(n_pre), k]
        for method in methods:
            low, high, hole = _invert(lambda th: null_test(y1[keep], y0[keep], n_pre, th, method, 1),
                                      float(gaps[k]), step, alpha)
            per.append({"period": periods[k], "method": method, "gap": float(gaps[k]),
                        "ci_low": low, "ci_high": high, "hole": hole})
    return ConformalResult(p_zero, pd.DataFrame(const), pd.DataFrame(per), alpha, n_pre, t - n_pre)


def panel_arrays(df: pd.DataFrame, unit_col: str, period_col: str, outcome_col: str, treated_unit,
                 treatment_period):
    """(y1, Y0, n_pre, periods) from a long panel, as the synthetic control estimator reads it."""
    wide = df[[unit_col, period_col, outcome_col]].dropna().pivot(
        index=period_col, columns=unit_col, values=outcome_col).sort_index()
    if treated_unit not in wide.columns or wide.isna().any().any():
        raise LocalizedError("err.sc_unbalanced")
    periods = wide.index.to_numpy()
    donors = [u for u in wide.columns if u != treated_unit]
    return (wide[treated_unit].to_numpy(float), wide[donors].to_numpy(float),
            int((periods < treatment_period).sum()), periods)
