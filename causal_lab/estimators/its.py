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

Inference: Newey-West (1987) HAC variance, Bartlett kernel, lag
floor(4 (n/100)^(2/9)) (Newey & West 1994), with the n/(n - k) correction;
Student t with n - 4 degrees of freedom. These are the conventions of Stata's
`newey` and of R sandwich::NeweyWest(adjust = TRUE, prewhite = FALSE); the
generated scripts reproduce the estimate and SE exactly (Python, R).

Measured on the ITS virtual world (1,000 to 2,000 series per setting,
2026-12-14): the 95% Newey-West interval covers 82% with 36 points and AR(1)
errors of 0.3, 87% with 90 points or with independent errors. HAC variances
are biased down in short series, and the estimand extrapolates the pre-trend.
Prais-Winsten (AR(1) feasible GLS) covers better on these AR(1) worlds (89%,
92%), at the price of assuming the AR(1) form; it is reported beside the main
estimate as a sensitivity analysis, not in its place. The app states this
under-coverage with every result (note.its).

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
from scipy import stats

from estimators.common import MethodResult, format_summary
from utils.i18n import LocalizedError, Msg

MIN_PRE = 3        # an intercept and a slope, plus one degree of freedom
MIN_POST = 2       # a level and a slope change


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
    q = stats.t.ppf(0.975, dof)
    p_value = float(2 * stats.t.sf(abs(theta / se), dof)) if se > 0 else float("nan")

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
    warnings: list[Msg] = []
    result = MethodResult(
        method="Interrupted Time Series", key="its", estimand=Msg("estimand.its"),
        estimate=theta, se=se, ci_low=theta - q * se, ci_high=theta + q * se, p_value=p_value, n_obs=n,
        details=dict(
            level_change=_coef(2), slope_change=_coef(3), pre_slope=_coef(1),
            mean_post_offset=mean_k, treatment_period=t0, n_pre=n_pre, n_post=n_post, lags=lags, dof=dof,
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
        Msg("summary.its.prais_winsten", value=pw_theta, se=pw_se, rho=rho),
    ])
    return result
