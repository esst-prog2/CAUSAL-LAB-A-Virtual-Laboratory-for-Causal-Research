"""
Difference-in-differences under conditional parallel trends (course lecture
12, slides 16-17 and 31-32).

When the untreated trend differs with covariates X whose distribution differs
between the groups, the unconditional DiD is biased, while parallel trends
may hold among units with the same X:

    E[Y_1(0) - Y_0(0) | T = 1, X] = E[Y_1(0) - Y_0(0) | T = 0, X],
    with P(T = 1 | X) < 1.

The panel is reduced to two periods per unit, the mean outcome before and the
mean outcome after the (single) treatment date, so dY = post mean - pre mean.
Without covariates, the difference in mean dY between treated and controls is
the two-way fixed-effects estimate on a balanced panel. X are time-invariant
unit covariates (their first value per unit). Four estimators of the ATT:

  1. Regression with X x Post (common slope): OLS of dY on 1, T and X, HC1
     standard error. It imposes the same X slope on both groups, which can
     bias the ATT when effects vary with X (lecture slide 17).
  2. Outcome regression (Heckman, Ichimura & Todd 1997): OLS of dY on X among
     the controls, predicted for the treated; ATT = mean over the treated of
     dY - prediction.
  3. Normalized IPW (Abadie 2005): controls weighted by p(X) / (1 - p(X)),
     p from a logit of T on X, weights normalized to sum to one.
  4. Doubly robust (Sant'Anna & Zhao 2020, the "traditional" locally
     efficient estimator): IPW applied to dY minus the controls' outcome
     regression; consistent if either the logit or the outcome regression is
     right.

Estimators 2-4 and their standard errors (from the influence function, normal
interval) follow R DRDID's reg_did_panel, std_ipw_did_panel and drdid_panel,
with propensities capped at 1 - 1e-6 as there.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from causal_lab.estimators.common import estimate_row
from causal_lab.utils.i18n import LocalizedError, Msg

PS_CAP = 1 - 1e-6
EXCLUDED = ("unit", "period", "D", "Y", "Y0", "Y1", "treated_unit", "treated_now", "post")


def time_invariant_covariates(df: pd.DataFrame, unit_col: str = "unit") -> list[str]:
    """Numeric columns constant within every unit and varying across units,
    other than the panel's own columns (and the simulated Y0, Y1)."""
    out = []
    for c in df.columns:
        if c in EXCLUDED or not pd.api.types.is_numeric_dtype(df[c]):
            continue
        per_unit = df.groupby(unit_col)[c]
        if (per_unit.nunique(dropna=False) <= 1).all() and df[c].nunique() > 1:
            out.append(c)
    return out


def collapse(df: pd.DataFrame, treatment_period: int, covariates: list[str], outcome_col: str = "Y",
             unit_col: str = "unit", time_col: str = "period", group_col: str = "treated_unit") -> pd.DataFrame:
    """One row per unit: y_pre, y_post (mean outcome before and from the
    treatment date), dY, the group T and the covariates."""
    post = df[time_col] >= treatment_period
    g = df.groupby(unit_col)
    out = pd.DataFrame({"y_pre": df[~post].groupby(unit_col)[outcome_col].mean(),
                        "y_post": df[post].groupby(unit_col)[outcome_col].mean(),
                        "T": g[group_col].first().astype(int)})
    for c in covariates:
        out[c] = g[c].first()
    out = out.dropna()
    out["dY"] = out["y_post"] - out["y_pre"]
    return out


def _logit(t: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fitted propensity (capped) and n * vcov of the logit coefficients."""
    fit = sm.Logit(t, x).fit(disp=0, maxiter=200)
    ps = np.minimum(fit.predict(x), PS_CAP)
    return ps, np.asarray(fit.cov_params()) * len(t)


def _ols_controls(dy: np.ndarray, t: np.ndarray, x: np.ndarray):
    """Controls' regression of dY on X: fitted values for everyone and the
    asymptotic linear representation of its coefficients."""
    n = len(dy)
    w = 1.0 - t
    beta = np.linalg.lstsq(x[t == 0], dy[t == 0], rcond=None)[0]
    fitted = x @ beta
    xpx_inv = np.linalg.inv((w[:, None] * x).T @ x / n)
    lin_rep = (w * (dy - fitted))[:, None] * x @ xpx_inv
    return fitted, lin_rep


def _se(influence: np.ndarray) -> float:
    """sqrt(mean(IF^2) / n), as DRDID 1.3 (the influence function has mean 0)."""
    return float(np.sqrt(np.mean(influence ** 2) / len(influence)))


def outcome_regression(dy, t, x) -> tuple[float, float]:
    fitted, lin_rep = _ols_controls(dy, t, x)
    w = t.astype(float)
    eta_t = np.mean(w * dy) / np.mean(w)
    eta_c = np.mean(w * fitted) / np.mean(w)
    inf_t = (w * dy - w * eta_t) / np.mean(w)
    inf_c = ((w * fitted - w * eta_c) + lin_rep @ np.mean(w[:, None] * x, axis=0)) / np.mean(w)
    return float(eta_t - eta_c), _se(inf_t - inf_c)


def ipw(dy, t, x) -> tuple[float, float]:
    ps, hessian = _logit(t, x)
    w_t, w_c = t.astype(float), ps * (1 - t) / (1 - ps)
    eta_t = np.mean(w_t * dy) / np.mean(w_t)
    eta_c = np.mean(w_c * dy) / np.mean(w_c)
    lin_ps = ((t - ps)[:, None] * x) @ hessian
    inf_t = (w_t * dy - w_t * eta_t) / np.mean(w_t)
    m2 = np.mean((w_c * (dy - eta_c))[:, None] * x, axis=0)
    inf_c = ((w_c * dy - w_c * eta_c) + lin_ps @ m2) / np.mean(w_c)
    return float(eta_t - eta_c), _se(inf_t - inf_c)


def doubly_robust(dy, t, x) -> tuple[float, float]:
    ps, hessian = _logit(t, x)
    fitted, lin_ols = _ols_controls(dy, t, x)
    w_t, w_c = t.astype(float), ps * (1 - t) / (1 - ps)
    resid = dy - fitted
    eta_t = np.mean(w_t * resid) / np.mean(w_t)
    eta_c = np.mean(w_c * resid) / np.mean(w_c)
    lin_ps = ((t - ps)[:, None] * x) @ hessian
    inf_t = ((w_t * resid - w_t * eta_t) - lin_ols @ np.mean(w_t[:, None] * x, axis=0)) / np.mean(w_t)
    m2 = np.mean((w_c * (resid - eta_c))[:, None] * x, axis=0)
    inf_c = ((w_c * resid - w_c * eta_c) + lin_ps @ m2
             - lin_ols @ np.mean(w_c[:, None] * x, axis=0)) / np.mean(w_c)
    return float(eta_t - eta_c), _se(inf_t - inf_c)


def common_slope(dy, t, x) -> tuple[float, float]:
    """OLS of dY on 1, T, X (x includes the constant); HC1 SE of T."""
    design = np.column_stack([x[:, :1], t, x[:, 1:]])
    fit = sm.OLS(dy, design).fit(cov_type="HC1")
    return float(fit.params[1]), float(fit.bse[1])


def conditional_did(df: pd.DataFrame, treatment_period: int, covariates: list[str], **cols) -> dict:
    """The four conditional DiD estimates, and the unconditional one on the
    same collapsed panel, as rows of an estimation table."""
    if not covariates:
        raise LocalizedError("err.needs_covariate", method=Msg("method.did"))
    data = collapse(df, treatment_period, covariates, **cols)
    t = data["T"].to_numpy(int)
    if t.min() == t.max():
        raise LocalizedError("err.no_variation", column="treated_unit")
    dy = data["dY"].to_numpy(float)
    x = np.column_stack([np.ones(len(data)), data[covariates].to_numpy(float)])
    n = len(data)
    plain = float(dy[t == 1].mean() - dy[t == 0].mean())
    plain_se = float(np.sqrt(dy[t == 1].var(ddof=1) / np.sum(t) + dy[t == 0].var(ddof=1) / np.sum(1 - t)))
    rows = [estimate_row("att", Msg("est.did_unconditional"), plain, plain_se, n=n)]
    for key, fn in (("est.did_common_slope", common_slope), ("est.did_outcome_regression", outcome_regression),
                    ("est.did_ipw", ipw), ("est.did_dr", doubly_robust)):
        est, se = fn(dy, t, x)
        rows.append(estimate_row("att", Msg(key), est, se, n=n))
    return dict(rows=rows, n_units=n, n_treated=int(t.sum()), covariates=list(covariates),
                collapsed=data)
