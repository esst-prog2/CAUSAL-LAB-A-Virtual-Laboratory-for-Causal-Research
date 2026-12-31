"""
Interrupted Time Series (ITS): segmented regression of one series observed
before and after an intervention (Wagner et al. 2002; Bernal, Cummins &
Gasparrini 2017):

    Y_t = b0 + b1 (t - T0) + b2 post_t + b3 (t - T0) post_t + e_t

with T0 the first treated period and post_t = 1 from T0 on. b2 is the level
change at T0, b3 the change of slope. The counterfactual is the pre-period
line extended past T0, so the effect at period t >= T0 is b2 + b3 (t - T0).

Estimand reported: the average effect over the observed post-periods,

    theta = b2 + b3 * mean_{t >= T0}(t - T0),

which is what the virtual world's true effect measures. The level and slope
changes are reported beside it, never in its place.

Standard error: Newey-West (1987) HAC variance, Bartlett kernel, lag
floor(4 (n/100)^(2/9)) (Newey & West 1994), with the n/(n - k) correction.
These are the conventions of Stata's `newey` and of R
sandwich::NeweyWest(adjust = TRUE, prewhite = FALSE); the generated scripts
reproduce the estimate and SE exactly (Python, R).

Interval and p-value: a parametric bootstrap-t. The Newey-West t-statistic is
not Student t in short series: HAC variances are biased down there, by the
leverage of the points at both ends of a segmented trend as much as by the
autocorrelation (with independent errors the t(n - 4) interval covered 87%).
Its distribution is simulated instead: errors are drawn from an AR(1) fitted
by restricted maximum likelihood (REML: in the simulations of Turner et al.
2021 it gave the least biased autocorrelation of the methods compared, which
all underestimated it), added to the OLS fit, and each draw is refitted and studentised
with its own Newey-West SE. The 95% quantile of |t*| replaces the t(n - 4)
critical value; the SE itself is unchanged. 999 draws, seed 0.

Measured on the ITS virtual world (600 to 2,000 series per setting,
2026-12-14), coverage of the 95% interval, t(n - 4) then bootstrap-t:
36 points, AR(1) 0.3: 81% -> 93%; independent errors: 87% -> 94%;
AR(1) 0.6: 72% -> 92%; 90 points: 89% -> 95%; 18 points: 80% -> 93%.
With errors that are not AR(1) the calibration is approximate but never worse:
AR(2) 0.3, 0.3: 72% -> 88%; MA(1) 0.6: 82% -> 95%; AR(2) 0.6, -0.3: 87% -> 98%;
a variance that doubles at the intervention: 79% -> 91%. The interval is
wider (2.4 -> 3.9 on the default world): that is the price of the coverage.
The t(n - 4) interval is kept in the details for comparison, and Prais-Winsten
(AR(1) feasible GLS) beside the main estimate as a sensitivity analysis.

Identification: without a control series, anything else that changes at T0
is attributed to the intervention, and the pre-trend must be the right
model of what would have happened (linear here). Break My Design tests the
pre-trend's linearity and a placebo break inside the pre-period; neither can
detect a concurrent shock.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import optimize, stats

from causal_lab.estimators.common import MethodResult, estimate_row, format_summary
from causal_lab.utils.i18n import LocalizedError, Msg

MIN_PRE = 3        # an intercept and a slope, plus one degree of freedom
MIN_POST = 2       # a level and a slope change
BOOT_DRAWS = 999
BOOT_SEED = 0


def newey_west_lags(n: int) -> int:
    """Newey & West (1994) rule of thumb: floor(4 (n/100)^(2/9))."""
    return int(np.floor(4 * (n / 100) ** (2 / 9)))


def segmented_fit(time: np.ndarray, y: np.ndarray, break_at: float, lags: int | None = None):
    """OLS of the segmented model with HAC variance; returns (fit, design)."""
    k = time - break_at
    post = (time >= break_at).astype(float)
    design = np.column_stack([np.ones(len(time)), k, post, k * post])
    lags = newey_west_lags(len(time)) if lags is None else lags
    fit = sm.OLS(y, design).fit(cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": True})
    return fit, design


def prais_winsten(y: np.ndarray, design: np.ndarray, max_iter: int = 50) -> tuple[np.ndarray, np.ndarray, float]:
    """Iterated Prais-Winsten AR(1) feasible GLS, keeping the first observation
    (scaled by sqrt(1 - rho^2)). Returns (coefficients, covariance, rho)."""
    b = np.linalg.lstsq(design, y, rcond=None)[0]
    e = y - design @ b
    rho = float(np.clip(np.sum(e[1:] * e[:-1]) / np.sum(e ** 2), -0.99, 0.99))
    for _ in range(max_iter):
        scale = np.sqrt(1 - rho ** 2)
        ys = np.r_[scale * y[0], y[1:] - rho * y[:-1]]
        xs = np.vstack([scale * design[0], design[1:] - rho * design[:-1]])
        fit = sm.OLS(ys, xs).fit()
        e = y - design @ fit.params
        new = float(np.clip(np.sum(e[1:] * e[:-1]) / np.sum(e[:-1] ** 2), -0.99, 0.99))
        if abs(new - rho) < 1e-8:
            rho = new
            break
        rho = new
    return np.asarray(fit.params), np.asarray(fit.cov_params()), rho


def _ar1_transform(a: np.ndarray, rho: float) -> np.ndarray:
    """Prais-Winsten transform: rows become independent with equal variance
    when the errors are AR(1) with coefficient rho."""
    a = np.asarray(a, float)
    return np.concatenate([np.sqrt(1 - rho ** 2) * a[:1], a[1:] - rho * a[:-1]])


def ar1_reml(y: np.ndarray, design: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Regression with AR(1) errors by restricted maximum likelihood, rho
    profiled on (-0.98, 0.98). Returns (coefficients, covariance, rho,
    innovation variance)."""
    n, k = design.shape

    def fit(rho):
        ys, xs = _ar1_transform(y, rho), _ar1_transform(design, rho)
        b = np.linalg.lstsq(xs, ys, rcond=None)[0]
        return b, xs, float(np.sum((ys - xs @ b) ** 2))

    def neg_restricted_loglik(rho):
        _, xs, rss = fit(rho)
        # |R| of the AR(1) correlation matrix is 1 / (1 - rho^2) once the innovations have unit scale
        return 0.5 * ((n - k) * np.log(rss / (n - k)) - np.log(1 - rho ** 2) + np.linalg.slogdet(xs.T @ xs)[1])

    rho = float(optimize.minimize_scalar(neg_restricted_loglik, bounds=(-0.98, 0.98), method="bounded",
                                         options={"xatol": 1e-8}).x)
    b, xs, rss = fit(rho)
    s2 = rss / (n - k)
    return b, s2 * np.linalg.inv(xs.T @ xs), rho, s2


def newey_west_variance(design: np.ndarray, resid: np.ndarray, grad: np.ndarray, lags: int) -> np.ndarray:
    """Newey-West variance of grad'b, Bartlett kernel, with the n/(n - k)
    correction, for each column of `resid` (n x draws); equals statsmodels'
    HAC with use_correction=True."""
    n, k = design.shape
    u = (design @ np.linalg.solve(design.T @ design, grad))[:, None] * resid
    v = np.sum(u * u, axis=0)
    for lag in range(1, lags + 1):
        v += 2 * (1 - lag / (lags + 1)) * np.sum(u[lag:] * u[:-lag], axis=0)
    return v * n / (n - k)


def bootstrap_t(design: np.ndarray, b: np.ndarray, grad: np.ndarray, lags: int, rho: float, s2: float,
                t_obs: float, draws: int = BOOT_DRAWS, seed: int = BOOT_SEED) -> tuple[float, float]:
    """Parametric bootstrap of the Newey-West t-statistic under AR(1) errors
    (rho, innovation variance s2). Returns (95% quantile of |t*|, p-value of
    |t_obs|)."""
    rng = np.random.default_rng(seed)
    n = len(design)
    e = np.empty((n, draws))
    e[0] = rng.normal(0, np.sqrt(s2 / (1 - rho ** 2)), draws)       # stationary start
    shocks = rng.normal(0, np.sqrt(s2), (n, draws))
    for t in range(1, n):
        e[t] = rho * e[t - 1] + shocks[t]
    ys = (design @ b)[:, None] + e
    bs = np.linalg.lstsq(design, ys, rcond=None)[0]
    t_star = np.abs(grad @ (bs - b[:, None])) / np.sqrt(newey_west_variance(design, ys - design @ bs, grad, lags))
    return float(np.quantile(t_star, 0.95)), float((1 + np.sum(t_star >= abs(t_obs))) / (draws + 1))


def estimate_its(df: pd.DataFrame, outcome_col: str = "Y", time_col: str = "period",
                 treatment_period: float | None = None) -> MethodResult:
    if treatment_period is None:
        raise LocalizedError("err.its_no_period")
    data = df[[outcome_col, time_col]].dropna()
    if not pd.api.types.is_numeric_dtype(data[time_col]):
        raise LocalizedError("err.its_time_numeric", column=time_col)
    if data[time_col].duplicated().any():
        raise LocalizedError("err.its_duplicate_periods", column=time_col,
                             n=int(data[time_col].duplicated().sum()))
    data = data.sort_values(time_col).reset_index(drop=True)
    time = data[time_col].to_numpy(float)
    y = data[outcome_col].to_numpy(float)
    t0 = float(treatment_period)
    n_pre, n_post = int(np.sum(time < t0)), int(np.sum(time >= t0))
    if n_pre < MIN_PRE or n_post < MIN_POST:
        raise LocalizedError("err.its_too_short", pre=n_pre, post=n_post, min_pre=MIN_PRE, min_post=MIN_POST)

    n = len(y)
    lags = newey_west_lags(n)
    fit, design = segmented_fit(time, y, t0, lags)
    b, v = np.asarray(fit.params), np.asarray(fit.cov_params())
    dof = n - design.shape[1]
    mean_k = float(np.mean(time[time >= t0] - t0))
    grad = np.array([0.0, 0.0, 1.0, mean_k])
    theta = float(grad @ b)
    se = float(np.sqrt(grad @ v @ grad))
    q_t = stats.t.ppf(0.975, dof)
    p_t = float(2 * stats.t.sf(abs(theta / se), dof)) if se > 0 else float("nan")
    b_reml, v_reml, rho_reml, s2_reml = ar1_reml(y, design)
    if se > 0:
        q, p_value = bootstrap_t(design, b, grad, lags, rho_reml, s2_reml, theta / se)
    else:                                            # a perfect fit: nothing to calibrate
        q, p_value = q_t, p_t

    def _coef(j):
        s = float(np.sqrt(v[j, j]))
        return dict(estimate=float(b[j]), se=s, p_value=float(2 * stats.t.sf(abs(b[j] / s), dof)) if s > 0 else
                    float("nan"))

    k = time - t0
    counterfactual = b[0] + b[1] * k
    paths = pd.DataFrame({"period": time, "observed": y, "fitted": design @ b,
                          "counterfactual": counterfactual, "post": (time >= t0).astype(int)})
    resid = y - design @ b
    b_pw, v_pw, rho = prais_winsten(y, design)
    pw_theta, pw_se = float(grad @ b_pw), float(np.sqrt(grad @ v_pw @ grad))
    q_pw = stats.t.ppf(0.975, dof - 1)               # rho is estimated too
    # Full estimation table: the average effect under each inference, then the
    # level and slope changes.
    theta_reml, se_reml = float(grad @ b_reml), float(np.sqrt(grad @ v_reml @ grad))
    q_reml = stats.t.ppf(0.975, dof - 1)                          # rho is estimated too
    p_reml = float(2 * stats.t.sf(abs(theta_reml / se_reml), dof - 1)) if se_reml > 0 else float("nan")
    rows = [estimate_row("its_mean", Msg("est.its_nw_boot", lags=lags), theta, se, theta - q * se, theta + q * se,
                         p_value, n=n),
            estimate_row("its_mean", Msg("est.its_nw_t", lags=lags, dof=dof), theta, se, theta - q_t * se,
                         theta + q_t * se, p_t, n=n),
            estimate_row("its_mean", Msg("est.its_reml", rho=rho_reml), theta_reml, se_reml,
                         theta_reml - q_reml * se_reml, theta_reml + q_reml * se_reml, p_reml, n=n),
            estimate_row("its_mean", Msg("est.its_pw", rho=rho), pw_theta, pw_se, pw_theta - q_pw * pw_se,
                         pw_theta + q_pw * pw_se,
                         float(2 * stats.t.sf(abs(pw_theta / pw_se), dof - 1)) if pw_se > 0 else None, n=n)]
    for key, j in (("its_level", 2), ("its_slope", 3)):
        c = _coef(j)
        s = c["se"]
        rows.append(estimate_row(key, Msg("est.its_nw_t", lags=lags, dof=dof), c["estimate"], s,
                                 c["estimate"] - q_t * s, c["estimate"] + q_t * s, c["p_value"], n=n))
    warnings: list[Msg] = []
    result = MethodResult(
        method="Interrupted Time Series", key="its", estimand=Msg("estimand.its"),
        estimate=theta, se=se, ci_low=theta - q * se, ci_high=theta + q * se, p_value=p_value, n_obs=n,
        details=dict(
            level_change=_coef(2), slope_change=_coef(3), pre_slope=_coef(1),
            mean_post_offset=mean_k, treatment_period=t0, n_pre=n_pre, n_post=n_post, lags=lags, dof=dof,
            bootstrap=dict(draws=BOOT_DRAWS, seed=BOOT_SEED, critical_value=float(q), rho_reml=rho_reml),
            reml=dict(estimate=theta_reml, se=se_reml, rho=rho_reml), estimates=rows,
            t_interval=dict(ci_low=float(theta - q_t * se), ci_high=float(theta + q_t * se), p_value=p_t,
                            critical_value=float(q_t)),
            durbin_watson=float(np.sum(np.diff(resid) ** 2) / np.sum(resid ** 2)),
            prais_winsten=dict(estimate=pw_theta, se=pw_se, ci_low=pw_theta - q_pw * pw_se,
                               ci_high=pw_theta + q_pw * pw_se, rho=rho),
            paths=paths, notes=Msg("note.its"),
        ),
        warnings=warnings,
    )
    result.summary_text = format_summary(result, [
        Msg("summary.its.level", value=b[2], se=result.details["level_change"]["se"]),
        Msg("summary.its.slope", value=b[3], se=result.details["slope_change"]["se"]),
        Msg("summary.its.hac", lags=lags, dof=dof),
        Msg("summary.its.bootstrap", draws=BOOT_DRAWS, q=q, rho=rho_reml, q_t=q_t,
            lo=theta - q_t * se, hi=theta + q_t * se),
        Msg("summary.its.prais_winsten", value=pw_theta, se=pw_se, rho=rho),
    ])
    return result
