"""
Prediction intervals and subsampling for the synthetic control (course
lecture 14; Cattaneo, Feng & Titiunik 2021; Li 2020).

Model: Y_1t(0) = Y_0t' w0 + u_t, w0 on the simplex, fitted by least squares
on the T0 pre-periods (weights w_hat on the simplex). The effect in post
period t is tau_t = Y_1t - Y_1t(0), estimated by the gap tau_hat_t =
Y_1t - Y_0t' w_hat, so
    tau_hat_t - tau_t = Y_0t'(w0 - w_hat) + u_t:
an in-sample error (the weights are estimated) plus an out-of-sample error
(the period's own shock).

Prediction intervals (CFT 2021, simplified). In-sample: w_hat - w0 solves
min over the simplex shifted by w0 of d'Q d - 2 G'd with Q = Z'Z and G = Z'u
(Z the donors' pre-period outcomes). Replacing G by draws G* ~ N(0, Z' diag(u_hat^2) Z)
and centring the constraint set at w_hat is the same as refitting the simplex
weights to y* = Z w_hat + P_Z (u_hat * xi), xi ~ N(0, 1), with P_Z the
projection on Z. The alpha/4 and 1 - alpha/4 quantiles of Y_0t'(w* - w_hat)
bound the in-sample error. Out-of-sample: u_t is bounded either by a normal
with the pre-period residual variance ("gaussian") or by the empirical
alpha/4 and 1 - alpha/4 quantiles of the pre-period residuals ("empirical").
The two bounds, each at level alpha/2, are added (Bonferroni), so the
interval for tau_t has coverage at least 1 - alpha when each bound holds.
CFT localize the constraint set with a tuning parameter and use sub-Gaussian
bounds; the version here keeps the constraint set at w_hat and is an
agent's simplification, to be confirmed.

Subsampling (Li 2020) for the average effect over the T1 post periods,
tau_bar. Its estimate errs by -xbar_post'(w_hat - w0) + mean of post shocks.
The weight error is not normal when constraints bind, and the bootstrap of
the pre-periods is inconsistent; Li's subsampling refits the weights on m of
the T0 pre-periods drawn without replacement, and sqrt(m)(w*_m - w_hat)
approximates the law of sqrt(T0)(w_hat - w0) when m -> inf and m / T0 -> 0.
In finite samples the draws are rescaled by sqrt(m / (T0 - m)) rather than
sqrt(m / T0): drawing without replacement, the spread of w*_m around w_hat
is proportional to 1/m - 1/T0 (finite-population correction, agent's choice,
to be confirmed; the two agree as m / T0 -> 0). The interval combines that draw with a normal draw for the mean post shock
(variance from the pre-period residuals, divided by T0 minus the number of
free weights, the active donors less one). Shown with it: the same with the
naive bootstrap (T0 periods with replacement), and an interval that ignores
the weight error.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from causal_lab.estimators.synthetic_control import _simplex_weights
from causal_lab.utils.i18n import LocalizedError

DRAWS = 500
SEED = 0
OUT_OF_SAMPLE = ("gaussian", "empirical")
AVERAGE_METHODS = ("subsampling", "bootstrap", "post_only")


def _fit(y1: np.ndarray, y0: np.ndarray) -> np.ndarray:
    return _simplex_weights(y1, y0, np.ones(len(y1)))


def subsample_size(n_pre: int) -> int:
    """m = T0^(2/3), at least 5 and below T0 (agent's choice, to be confirmed)."""
    return int(min(max(5, round(n_pre ** (2 / 3))), n_pre - 1))


@dataclass(frozen=True)
class ScInferenceResult:
    per_period: pd.DataFrame     # period, gap, in_low, in_high, ci_low/ci_high per out-of-sample bound
    average: pd.DataFrame        # method, estimate, ci_low, ci_high
    weights: np.ndarray
    sigma: float                 # SD of the pre-period residuals
    n_pre: int
    n_post: int
    m: int


def sc_inference(y1, y0, n_pre: int, periods=None, alpha: float = 0.10, draws: int = DRAWS,
                 seed: int = SEED, m: int | None = None) -> ScInferenceResult:
    y1, y0 = np.asarray(y1, float), np.asarray(y0, float)
    t_all, j = y0.shape
    n_post = t_all - n_pre
    if len(y1) != t_all or j < 2 or n_pre < 6 or n_post < 1:
        raise LocalizedError("err.scpi_shapes")
    if not 0 < alpha < 1:
        raise LocalizedError("err.scpi_alpha")
    periods = np.arange(t_all) if periods is None else np.asarray(periods)
    z, y = y0[:n_pre], y1[:n_pre]
    x_post = y0[n_pre:]
    w = _fit(y, z)
    u = y - z @ w
    gap = y1[n_pre:] - x_post @ w
    free = max(int((w > 1e-6).sum()) - 1, 0)          # free weights: active donors minus the sum-to-one constraint
    sigma = float(np.sqrt(u @ u / (n_pre - free)))
    rng = np.random.default_rng(seed)

    # in-sample: refit to y* = Z w + P_Z (u * xi)
    proj = z @ np.linalg.pinv(z)
    dev = np.empty((draws, n_post))
    for b in range(draws):
        ws = _fit(z @ w + proj @ (u * rng.standard_normal(n_pre)), z)
        dev[b] = x_post @ (ws - w)
    a4 = alpha / 4
    # Y_1t(0) - fitted = -x'(w_hat - w0) + u_t, and -x'(w_hat - w0) is approximated by -dev
    in_lo, in_hi = np.quantile(-dev, a4, axis=0), np.quantile(-dev, 1 - a4, axis=0)
    out = {"gaussian": (stats.norm.ppf(a4) * sigma, stats.norm.ppf(1 - a4) * sigma),
           "empirical": tuple(np.quantile(u, [a4, 1 - a4]))}
    per = pd.DataFrame({"period": periods[n_pre:], "gap": gap, "in_low": in_lo, "in_high": in_hi})
    for name, (e_lo, e_hi) in out.items():
        per[f"{name}_low"] = gap - (in_hi + e_hi)
        per[f"{name}_high"] = gap - (in_lo + e_lo)

    # average effect: subsampling (Li 2020), naive bootstrap, post-period noise only
    m = subsample_size(n_pre) if m is None else int(m)
    if not 2 <= m < n_pre:
        raise LocalizedError("err.scpi_m")
    xbar = x_post.mean(axis=0)
    tau = float(gap.mean())
    noise = sigma / np.sqrt(n_post)

    def interval(stat):
        lo, hi = np.quantile(stat, [alpha / 2, 1 - alpha / 2])
        return tau - hi, tau - lo

    sub, boot = np.empty(draws), np.empty(draws)
    for b in range(draws):
        idx = rng.choice(n_pre, m, replace=False)
        ws = _fit(y[idx], z[idx])
        sub[b] = -xbar @ (ws - w) * np.sqrt(m / (n_pre - m))   # finite-population correction
        idx = rng.integers(0, n_pre, n_pre)
        ws = _fit(y[idx], z[idx])
        boot[b] = -xbar @ (ws - w)
    shocks = noise * rng.standard_normal(draws)
    # tau_hat - tau = -xbar'(w_hat - w0) + mean shock; the draws approximate that error
    rows = [("subsampling", tau, *interval(sub + shocks)), ("bootstrap", tau, *interval(boot + shocks)),
            ("post_only", tau, tau - stats.norm.ppf(1 - alpha / 2) * noise, tau + stats.norm.ppf(1 - alpha / 2) * noise)]
    avg = pd.DataFrame(rows, columns=["method", "estimate", "ci_low", "ci_high"])
    return ScInferenceResult(per, avg, w, sigma, n_pre, n_post, m)


# ---------------------------------------------------------------- world
@dataclass(frozen=True)
class ScWorldConfig:
    donors: int = 10
    pre_periods: int = 30
    post_periods: int = 10
    noise: float = 0.5
    effect: float = 1.0
    seed: int = 42


TRUE_WEIGHTS = (0.5, 0.3, 0.2)


def sc_world(cfg: ScWorldConfig) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Donors from a two-factor model with stationary factors; the treated unit is Y_0t' w0 + u_t with w0 on the boundary of the simplex."""
    if cfg.donors < 3 or cfg.pre_periods < 6 or cfg.post_periods < 1 or cfg.noise < 0:
        raise LocalizedError("err.scpi_shapes")
    rng = np.random.default_rng(cfg.seed)
    t_all = cfg.pre_periods + cfg.post_periods
    f = np.empty((t_all, 2))                               # stationary AR(1) factors (Li's setting)
    f[0] = rng.normal(0, 1, 2)
    for t in range(1, t_all):
        f[t] = 0.5 * f[t - 1] + np.sqrt(0.75) * rng.normal(0, 1, 2)
    lam = rng.uniform(0.5, 1.5, (2, cfg.donors))
    level = rng.uniform(3, 7, cfg.donors)                 # donors differ in level, so weight errors matter
    y0 = level + f @ lam + rng.normal(0, 0.5, (t_all, cfg.donors))
    w0 = np.zeros(cfg.donors)
    w0[:3] = TRUE_WEIGHTS
    y1 = y0 @ w0 + cfg.noise * rng.standard_normal(t_all)
    y1[cfg.pre_periods:] += cfg.effect
    return y1, y0, cfg.pre_periods, cfg.effect
