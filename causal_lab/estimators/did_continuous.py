"""
Difference-in-differences with a continuous treatment (course lecture 12;
Callaway, Goodman-Bacon & Sant'Anna 2026).

Two periods; unit i receives dose D_i >= 0 in the second, some units D = 0.
With dY_i the change in outcome:

* parallel trends with the untreated, E[dY(0) | D = d] = E[dY(0) | D = 0],
  identifies ATT(d | d) = E[dY | D = d] - E[dY | D = 0], the effect of dose d
  on the units that chose it, and ATT^o = E[dY | D > 0] - E[dY | D = 0], the
  binarized DiD;
* comparing doses, the derivative of ATT(d | d) mixes the average causal
  response ACRT(d | d) with selection bias: units choosing higher doses may
  gain more. Only "strong" parallel trends (no selection on gains, so
  ATT(d | d) = ATE(d)) makes the slope causal;
* the TWFE coefficient (the OLS slope of dY on D) is a weighted average of
  slopes of ATT(d | d), with weights that differ from the dose distribution
  and with the jump at d = 0 counted as a slope; it is not ACRT^o in general.

Estimators: ATT(d | d) in quantile bins of the positive doses; a cubic
B-spline regression of dY on the dose among the treated (interior knots at
quantiles), minus the untreated mean, with pointwise 95% bands (HC1, the two
samples independent); ACRT^o, the mean over the treated of the spline's
derivative, with a bootstrap SE; ATT^o; and the TWFE slope (HC1).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.interpolate import BSpline

from causal_lab.estimators.common import Z_95
from causal_lab.utils.i18n import LocalizedError

BINS = 5
KNOTS = 3
DRAWS = 300
SEED = 0


def _basis(d: np.ndarray, lo: float, hi: float, knots: int) -> tuple[np.ndarray, np.ndarray]:
    inner = np.quantile(d, np.linspace(0, 1, knots + 2)[1:-1]) if knots else np.array([])
    t = np.concatenate([[lo] * 4, inner, [hi] * 4])
    k = len(t) - 4
    eye = np.eye(k)

    def design(x, nu=0):
        x = np.clip(x, lo, hi)
        return np.column_stack([BSpline(t, eye[j], 3)(x, nu=nu) for j in range(k)])

    return design, t


def _spline_fit(dose, dy, untreated_dy, grid, knots):
    design, _ = _basis(dose, dose.min(), dose.max(), knots)
    x = design(dose)
    fit = sm.OLS(dy, x).fit(cov_type="HC1")
    xg = design(grid)
    m0, v0 = untreated_dy.mean(), untreated_dy.var(ddof=1) / len(untreated_dy)
    att = xg @ fit.params - m0
    se = np.sqrt(((xg @ fit.cov_params()) * xg).sum(axis=1) + v0)
    acrt_o = float(np.mean(design(dose, nu=1) @ fit.params))
    return att, se, acrt_o, fit.params


@dataclass(frozen=True)
class ContinuousDiDResult:
    summary: pd.DataFrame     # quantity, estimate, se, ci_low, ci_high
    bins: pd.DataFrame        # dose_low, dose_high, dose_mean, n, att, se
    curve: pd.DataFrame       # dose, att, ci_low, ci_high
    n_treated: int
    n_untreated: int


def continuous_did(dose, dy, bins: int = BINS, knots: int = KNOTS, draws: int = DRAWS,
                   seed: int = SEED) -> ContinuousDiDResult:
    dose, dy = np.asarray(dose, float), np.asarray(dy, float)
    if (dose < 0).any():
        raise LocalizedError("err.cdose_negative")
    treated, untreated = dose > 0, dose == 0
    if untreated.sum() < 5 or treated.sum() < 4 * (knots + 4):
        raise LocalizedError("err.cdose_groups", treated=int(treated.sum()), untreated=int(untreated.sum()))
    d1, y1, y0 = dose[treated], dy[treated], dy[untreated]
    grid = np.linspace(d1.min(), d1.max(), 60)
    att, se, acrt_o, _ = _spline_fit(d1, y1, y0, grid, knots)
    curve = pd.DataFrame({"dose": grid, "att": att, "ci_low": att - Z_95 * se, "ci_high": att + Z_95 * se})

    edges = np.unique(np.quantile(d1, np.linspace(0, 1, bins + 1)))
    which = np.clip(np.searchsorted(edges, d1, side="right") - 1, 0, len(edges) - 2)
    brow = []
    for b in range(len(edges) - 1):
        yb = y1[which == b]
        if len(yb) < 2:
            continue
        brow.append(dict(dose_low=edges[b], dose_high=edges[b + 1], dose_mean=float(d1[which == b].mean()),
                         n=len(yb), att=float(yb.mean() - y0.mean()),
                         se=float(np.sqrt(yb.var(ddof=1) / len(yb) + y0.var(ddof=1) / len(y0)))))

    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(draws):
        i1, i0 = rng.integers(0, len(d1), len(d1)), rng.integers(0, len(y0), len(y0))
        boot.append(_spline_fit(d1[i1], y1[i1], y0[i0], grid[:1], knots)[2])
    acrt_se = float(np.std(boot, ddof=1))
    att_o = float(y1.mean() - y0.mean())
    att_o_se = float(np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0)))
    twfe = sm.OLS(dy, sm.add_constant(dose)).fit(cov_type="HC1")
    rows = [("att_o", att_o, att_o_se), ("acrt_o", acrt_o, acrt_se),
            ("twfe", float(twfe.params[1]), float(twfe.bse[1]))]
    summary = pd.DataFrame(rows, columns=["quantity", "estimate", "se"])
    summary["ci_low"], summary["ci_high"] = summary["estimate"] - Z_95 * summary["se"], summary["estimate"] + Z_95 * summary["se"]
    return ContinuousDiDResult(summary, pd.DataFrame(brow), curve, int(treated.sum()), int(untreated.sum()))


# ---------------------------------------------------------------- world
@dataclass(frozen=True)
class ContinuousWorldConfig:
    n: int = 2000
    untreated_share: float = 0.3
    shape: str = "concave"        # "linear", "concave" (sqrt d), "convex" (d^1.5)
    scale: float = 1.0            # effect at dose 1
    selection: float = 0.0        # in [-1, 1]; > 0: units with larger gains choose larger doses
    trend: float = 0.5            # common trend
    seed: int = 42


SHAPES = ("linear", "concave", "convex")
_POWER = dict(linear=1.0, concave=0.5, convex=1.5)


def _g(d, shape, nu=0):
    if shape not in _POWER:
        raise LocalizedError("err.cdose_shape")
    a = _POWER[shape]
    d = np.maximum(d, 1e-12)
    return d ** a if nu == 0 else a * d ** (a - 1)


def continuous_world(cfg: ContinuousWorldConfig) -> tuple[pd.DataFrame, dict]:
    if not 0 < cfg.untreated_share < 1 or cfg.n < 100:
        raise LocalizedError("err.cdose_groups", treated=0, untreated=0)
    _g(1.0, cfg.shape)
    rho = float(np.clip(cfg.selection, -1, 1))
    rng = np.random.default_rng(cfg.seed)
    z = rng.standard_normal(cfg.n)
    gain = 1 + 0.5 * z                                            # the unit's effect multiplier, mean 1
    latent = rho * z + np.sqrt(1 - rho ** 2) * rng.standard_normal(cfg.n)
    dose = 2 * np.exp(0.5 * latent - 0.125)                       # log-normal doses with mean 2
    dose[rng.random(cfg.n) < cfg.untreated_share] = 0.0
    dy = cfg.trend + cfg.scale * gain * _g(dose, cfg.shape) * (dose > 0) + rng.standard_normal(cfg.n)

    def mean_gain(d):                                             # E[gain | D = d] = 1 + 0.5 rho latent(d)
        return 1 + 0.5 * rho * 2 * (np.log(d / 2) + 0.125)

    def att_dd(d):
        return cfg.scale * mean_gain(d) * _g(d, cfg.shape)

    def att_dd_slope(d):
        return cfg.scale * (rho / d * _g(d, cfg.shape) + mean_gain(d) * _g(d, cfg.shape, 1))

    t = dose > 0
    grid = np.linspace(dose[t].min(), dose[t].max(), 60)
    dt = dose[t]
    truth = dict(att_o=float(np.mean(att_dd(dt))),
                 acrt_o_slope=float(np.mean(att_dd_slope(dt))),            # what the slope of ATT(d | d) averages to
                 acrt_o_causal=float(np.mean(cfg.scale * mean_gain(dt) * _g(dt, cfg.shape, 1))),
                 grid=grid, att_dd=att_dd(grid), ate_d=cfg.scale * _g(grid, cfg.shape))
    return pd.DataFrame({"dY": dy, "dose": dose}), truth
