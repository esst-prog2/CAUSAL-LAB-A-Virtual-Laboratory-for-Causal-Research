"""
Regression kink design (course lecture 17, slides 20-25; Card, Lee, Pei &
Weber 2015).

A policy rule makes the treatment D (for example a benefit amount) a kinked
function of the running variable X at x0: its slope changes from d0 to d1,
while the other determinants of the outcome change smoothly. Then

    tau = [lim_{x -> x0+} dE[Y|X=x]/dx - lim_{x -> x0-} dE[Y|X=x]/dx] / (d1 - d0),

the change in the slope of the outcome over the change in the slope of the
treatment. Each slope change is the first-derivative version of the RD jump:
a local polynomial of order p on each side, triangular kernel, the
coefficient on (X - x0) compared across the cutoff (rdrobust with deriv = 1).
Three versions:
  - fuzzy: d1 - d0 estimated from D in the same way (ratio of two kinks,
    delta-method standard error);
  - known rule: d1 - d0 taken from the policy rule, when the rule is
    deterministic (the outcome kink is divided by a constant);
  - the outcome kink alone (the reduced form).
Each is reported for local linear (p = 1) and local quadratic (p = 2, the
rdrobust default for a derivative) fits, conventional and robust
bias-corrected (CCT 2014), each at its own MSE-optimal bandwidth.

Bandwidth: rdrobust's "mserd" selector (Calonico, Cattaneo & Titiunik 2014;
rdbwselect), ported with vce = "hc1", the triangular kernel, no covariates
and a continuous running variable (no mass-point adjustment): the running
variable is standardized, a pilot bandwidth C_c * min(1, IQR / 1.349) *
n^(-1/5) gives the variance constants, then the bias bandwidths d (order
q + 1), b (order q) and finally h (order p, derivative deriv), each the MSE
optimum with rdrobust's regularization term. It equals R rdbwselect to
rounding (tests).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from causal_lab.estimators.common import estimate_row
from causal_lab.estimators.rdd import MIN_OBS_PER_SIDE, rd_fit
from causal_lab.utils.i18n import LocalizedError, Msg

C_TRIANGULAR_PILOT = 2.576          # rdbwselect's C_c for the triangular kernel
ORDERS = (1, 2)


# --------------------------------------------------------------------------
# rdbwselect "mserd", vce = "hc1" (port)
# --------------------------------------------------------------------------
def _kernel(x: np.ndarray, c: float, h: float) -> np.ndarray:
    u = (x - c) / h
    return np.where(np.abs(u) <= 1, (1 - np.abs(u)) / h, 0.0)


def _fit(x, d, c, h, order):
    """Weighted local polynomial: (R, weights, inverse Gram, coefficients, HC1 residuals)."""
    w = _kernel(x, c, h)
    keep = w > 0
    x, d, w = x[keep], d[keep], w[keep]
    r = np.vander(x - c, order + 1, increasing=True)
    inv_g = np.linalg.inv(r.T @ (r * w[:, None]))
    beta = inv_g @ (r * w[:, None]).T @ d
    n = len(x)
    res = np.sqrt(n / (n - (order + 1))) * (d - r @ beta)
    return x, r, w, inv_g, beta, res


def _s_vector(beta: np.ndarray, nu: int) -> np.ndarray:
    if beta.shape[1] == 1:
        return np.array([1.0])
    tau_y, tau_t = math.factorial(nu) * beta[nu, 0], math.factorial(nu) * beta[nu, 1]
    return np.array([1 / tau_t, -tau_y / tau_t ** 2])


def _constants(x, d, c, o, nu, o_b, h_v, h_b, regularize: bool):
    """rdrobust_bw: (V, B, R) for a local polynomial of order o estimating the
    nu-th derivative, its bias from order o_b at bandwidth h_b."""
    xv, r_v, w_v, inv_g_v, beta_v, res_v = _fit(x, d, c, h_v, o)
    s = _s_vector(beta_v, nu)
    score = (r_v * w_v[:, None]) * (res_v @ s)[:, None]
    v_v = (inv_g_v @ score.T @ score @ inv_g_v)[nu, nu]
    v = (r_v * w_v[:, None]).T @ ((xv - c) / h_v) ** (o + 1)
    b_const = (h_v ** np.arange(o + 1) * (inv_g_v @ v))[nu]
    _, r_b, w_b, inv_g_b, beta_b, res_b = _fit(x, d, c, h_b, o_b)
    bw_reg = 0.0
    if regularize:
        score_b = (r_b * w_b[:, None]) * (res_b @ s)[:, None]
        v_b = (inv_g_b @ score_b.T @ score_b @ inv_g_b)[o + 1, o + 1]
        bw_reg = 3 * b_const ** 2 * v_b
    big_b = math.sqrt(2 * (o + 1 - nu)) * b_const * float(s @ beta_b[o + 1])
    big_v = (2 * nu + 1) * h_v ** (2 * nu + 1) * v_v
    big_r = (2 * (o + 1 - nu)) * bw_reg if regularize else 0.0
    return big_v, big_b, big_r, 1 / (2 * o + 3)


def mserd_bandwidth(x: np.ndarray, y: np.ndarray, cutoff: float, p: int = 1, deriv: int = 0,
                    treatment: np.ndarray | None = None) -> tuple[float, float]:
    """(h, b): rdbwselect(y, x, c, p, deriv, fuzzy, bwselect = "mserd", vce = "hc1")."""
    q = p + 1
    x = np.asarray(x, float)
    d = np.column_stack([y] if treatment is None else [y, treatment]).astype(float)
    x_sd = float(np.std(x, ddof=1))
    q75, q25 = np.quantile(x, [0.75, 0.25], method="averaged_inverted_cdf")      # R type = 2
    xs, c = x / x_sd, cutoff / x_sd
    bwp = min(1.0, (q75 - q25) / x_sd / 1.349)
    n = len(x)
    left, right = xs < c, xs >= c
    range_l, range_r = abs(c - xs.min()), abs(c - xs.max())
    bw_max = max(range_l, range_r)
    c_bw = min(C_TRIANGULAR_PILOT * bwp * n ** (-1 / 5), bw_max)
    sides = ((xs[left], d[left], range_l), (xs[right], d[right], range_r))
    eps = 1 + math.sqrt(np.finfo(float).eps)

    c_d = [_constants(xx, dd, c, q + 1, q + 1, q + 2, c_bw, rng * eps, regularize=False) for xx, dd, rng in sides]
    d_bw = min(((c_d[0][0] + c_d[1][0]) / (c_d[1][1] - c_d[0][1]) ** 2) ** c_d[0][3], bw_max)
    c_b = [_constants(xx, dd, c, q, p + 1, q + 1, c_bw, d_bw, regularize=True) for xx, dd, _ in sides]
    b_bw = min(((c_b[0][0] + c_b[1][0]) / ((c_b[1][1] - c_b[0][1]) ** 2 + c_b[1][2] + c_b[0][2]))
               ** c_b[0][3], bw_max)
    c_h = [_constants(xx, dd, c, p, deriv, q, c_bw, b_bw, regularize=True) for xx, dd, _ in sides]
    h_bw = min(((c_h[0][0] + c_h[1][0]) / ((c_h[1][1] - c_h[0][1]) ** 2 + c_h[1][2] + c_h[0][2]))
               ** c_h[0][3], bw_max)
    return float(x_sd * h_bw), float(x_sd * b_bw)


# --------------------------------------------------------------------------
# Kink estimates
# --------------------------------------------------------------------------
@dataclass
class KinkResult:
    rows: list[dict]               # estimates table
    fits: dict                     # (kind, p) -> rd_fit output and bandwidths
    first_stage: dict | None       # p -> treatment slope change (fuzzy)
    n: int
    cutoff: float


def estimate_kink(df: pd.DataFrame, outcome_col: str, running_col: str, cutoff: float,
                  treatment_col: str | None = None, rule_kink: float | None = None,
                  orders: tuple[int, ...] = ORDERS) -> KinkResult:
    """Kink estimates for each polynomial order. `treatment_col` gives the fuzzy
    ratio; `rule_kink` = d1 - d0 from a known rule gives the sharp version."""
    cols = [outcome_col, running_col] + ([treatment_col] if treatment_col else [])
    data = df[cols].dropna()
    x = data[running_col].to_numpy(float)
    y = data[outcome_col].to_numpy(float)
    t = data[treatment_col].to_numpy(float) if treatment_col else None
    if not x.min() < cutoff < x.max():
        raise LocalizedError("err.kink_cutoff", cutoff=cutoff)
    if min((x < cutoff).sum(), (x >= cutoff).sum()) < MIN_OBS_PER_SIDE:
        raise LocalizedError("err.kink_sides", minimum=MIN_OBS_PER_SIDE)
    if rule_kink is not None and abs(rule_kink) < 1e-12:
        raise LocalizedError("err.kink_rule_zero")
    rows, fits, first_stage = [], {}, {}
    n = len(x)
    for p in orders:
        h, b = mserd_bandwidth(x, y, cutoff, p=p, deriv=1)
        reduced = rd_fit(x, y, cutoff, h, b=b, p=p, deriv=1)
        fits[("outcome", p)] = dict(reduced, h=h)
        if rule_kink is not None:
            rows.append(_row("rule", p, h, reduced, 1 / rule_kink, n, rule=rule_kink))
        if t is not None:
            hf, bf = mserd_bandwidth(x, y, cutoff, p=p, deriv=1, treatment=t)
            fuzzy = rd_fit(x, y, cutoff, hf, treatment=t, b=bf, p=p, deriv=1)
            fits[("fuzzy", p)] = dict(fuzzy, h=hf)
            first_stage[p] = dict(fuzzy["first_stage"], h=hf)
            rows.append(_row("fuzzy", p, hf, fuzzy, 1.0, n))
        rows.append(_row("outcome", p, h, reduced, 1.0, n))
    return KinkResult(rows, fits, first_stage or None, n, float(cutoff))


def _row(kind: str, p: int, h: float, fit: dict, factor: float, n: int, **params) -> dict:
    """Two rows' worth in one: conventional estimate with the robust CI and
    p-value (the app's RD convention), scaled by `factor` for the known rule."""
    est, se = factor * fit["estimate"], abs(factor) * fit["se"]
    lo, hi = (factor * v for v in fit["ci_robust"])
    lo, hi = min(lo, hi), max(lo, hi)
    estimand = "kink_outcome" if kind == "outcome" else "kink_effect"
    return estimate_row(estimand, Msg(f"est.kink_{kind}", p=p, h=h, **params), est, se, lo, hi,
                        fit["p_robust"], n=fit["n_left"] + fit["n_right"])
