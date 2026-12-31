"""
Double / Debiased Machine Learning estimator (Chernozhukov et al. 2018)
for the partially linear model

    Y = theta * D + g(X) + e,      D = m(X) + v.

With K-fold cross-fitting, l(X) = E[Y|X] and m(X) = E[D|X] are
predicted for each fold by random forests trained on the other folds.
theta is the coefficient from regressing the outcome residuals
Y - l(X) on the treatment residuals D - m(X). Its standard error comes
from the influence function psi = (u - theta * v) * v.

Unlike OLS with linear controls, this stays consistent when the
covariates affect treatment and outcome non-linearly.

theta is the effect only if it is the same for everyone. When it varies with
X, theta is a variance-weighted average of the conditional effects, weighting
each X by Var(D | X); it is then not the ATE (the interactive model of
Chernozhukov et al. 2018, Section 5.1, targets the ATE). The estimand label
says so.

When the treatment is binary, the ATE itself is also estimated, by cross-fitted
AIPW (the interactive model; course lecture 8, Robins et al. 1994, Bang &
Robins 2005). On each fold, mu_0(X) and mu_1(X) are random forests fitted on
the other folds' control and treated units, e(X) a random-forest classifier,
clipped to [0.01, 0.99]; the pseudo-outcome

    phi_i = mu_1(X_i) - mu_0(X_i) + D_i (Y_i - mu_1(X_i)) / e(X_i)
            - (1 - D_i) (Y_i - mu_0(X_i)) / (1 - e(X_i))

is averaged, and its empirical variance over N gives the SE. The score is
Neyman-orthogonal and doubly robust: the estimate stays centred on the ATE if
either the outcome models or the propensity is right, and the bias is of the
order of the product of their errors.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import KFold

from causal_lab.estimators.common import MethodResult, estimate_row, format_summary, normal_inference
from causal_lab.utils.i18n import LocalizedError, Msg


PROPENSITY_CLIP = 0.01


def aipw(y: np.ndarray, d: np.ndarray, mu0: np.ndarray, mu1: np.ndarray, e: np.ndarray,
         clip: float = PROPENSITY_CLIP) -> dict:
    """AIPW estimate of the ATE from (cross-fitted) nuisance predictions, with
    the propensity clipped to [clip, 1 - clip]."""
    e_c = np.clip(e, clip, 1 - clip)
    phi = mu1 - mu0 + d * (y - mu1) / e_c - (1 - d) * (y - mu0) / (1 - e_c)
    ate = float(phi.mean())
    se = float(np.sqrt(np.mean((phi - ate) ** 2) / len(phi)))
    low, high, p = normal_inference(ate, se)
    return dict(estimate=ate, se=se, ci_low=low, ci_high=high, p_value=p,
                n_clipped=int(np.sum((e < clip) | (e > 1 - clip))))


def _forest(kind, seed: int):
    # The classifier considers every covariate at each split, as the regression forests
    # do (scikit-learn's classifier default is sqrt(p)): with sqrt(p) the propensity
    # missed the non-linear confounding, and AIPW was biased by +0.04 (2026-12-14 study,
    # docs/reviews/course-coverage.md). On a 0/1 target Gini and squared-error splits agree.
    if kind == "classifier":
        return RandomForestClassifier(n_estimators=200, min_samples_leaf=5, max_features=None,
                                      random_state=seed, n_jobs=-1)
    return RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=seed, n_jobs=-1)


def _predict(model, x):
    # See estimate_dml: predicting on one core keeps results bit-for-bit reproducible.
    model.set_params(n_jobs=1)
    return model.predict_proba(x)[:, 1] if hasattr(model, "predict_proba") else model.predict(x)


def cross_fitted_aipw(y: np.ndarray, d: np.ndarray, x: np.ndarray, n_folds: int = 5, seed: int = 0) -> dict:
    """Cross-fitted AIPW for a binary treatment: outcome forests by arm, a
    propensity forest, all trained out of fold."""
    mu0, mu1, e = np.empty_like(y), np.empty_like(y), np.empty_like(y)
    for train, test in KFold(n_splits=n_folds, shuffle=True, random_state=seed).split(x):
        treated, control = train[d[train] == 1], train[d[train] == 0]
        if len(treated) < 2 or len(control) < 2:
            raise LocalizedError("err.aipw_fold", folds=n_folds)
        mu1[test] = _predict(_forest("regressor", seed).fit(x[treated], y[treated]), x[test])
        mu0[test] = _predict(_forest("regressor", seed).fit(x[control], y[control]), x[test])
        e[test] = _predict(_forest("classifier", seed).fit(x[train], d[train].astype(int)), x[test])
    out = aipw(y, d, mu0, mu1, e)
    out["propensity_range"] = (float(e.min()), float(e.max()))
    return out


def _r2(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(1 - np.sum((actual - predicted) ** 2) / np.sum((actual - actual.mean()) ** 2))


def estimate_dml(df: pd.DataFrame, outcome_col: str = "Y", treatment_col: str = "D",
                 covariate_cols: list[str] | None = None, n_folds: int = 5,
                 seed: int = 0) -> MethodResult:
    covariate_cols = list(covariate_cols or [])
    if not covariate_cols:
        raise LocalizedError("err.needs_covariate", method=Msg("method.dml"))
    data = df[[outcome_col, treatment_col] + covariate_cols].dropna().astype(float)
    if len(data) < 10 * n_folds:
        raise LocalizedError("err.dml_too_few", needed=10 * n_folds, folds=n_folds, found=len(data))
    if data[treatment_col].nunique() < 2:
        raise LocalizedError("err.no_variation", column=treatment_col)
    y = data[outcome_col].to_numpy()
    d = data[treatment_col].to_numpy()
    x = data[covariate_cols].to_numpy()

    l_hat, m_hat = np.empty_like(y), np.empty_like(d)
    for train, test in KFold(n_splits=n_folds, shuffle=True, random_state=seed).split(x):
        for target, out in ((y, l_hat), (d, m_hat)):
            model = RandomForestRegressor(n_estimators=200, min_samples_leaf=5,
                                          random_state=seed, n_jobs=-1)
            model.fit(x[train], target[train])
            # Parallel prediction sums the trees in thread-completion order,
            # which changes floating-point rounding between runs; predicting
            # on one core keeps results bit-for-bit reproducible.
            model.set_params(n_jobs=1)
            out[test] = model.predict(x[test])

    u, v = y - l_hat, d - m_hat
    theta = float(np.sum(v * u) / np.sum(v * v))
    psi = (u - theta * v) * v
    se = float(np.sqrt(np.mean(psi ** 2) / np.mean(v * v) ** 2 / len(y)))
    ci_low, ci_high, p_value = normal_inference(theta, se)

    ols = sm.OLS(y, sm.add_constant(data[[treatment_col] + covariate_cols], has_constant="add")) \
        .fit(cov_type="HC1")

    binary = set(np.unique(d)) <= {0.0, 1.0}
    ate = cross_fitted_aipw(y, d, x, n_folds, seed) if binary else None

    n = len(y)
    rows = [estimate_row("theta_plr", Msg("est.dml_plr", folds=n_folds), theta, se, n=n)]
    if ate:
        rows.append(estimate_row("ate", Msg("est.dml_aipw", folds=n_folds), ate["estimate"], ate["se"],
                                 ate["ci_low"], ate["ci_high"], ate["p_value"], n=n))
    rows.append(estimate_row("none", Msg("est.ols_linear_controls"), float(ols.params[treatment_col]),
                             float(ols.bse[treatment_col]), n=n))

    warnings: list[str] = []
    r2_d = _r2(d, m_hat)
    if r2_d > 0.95:
        warnings.append(Msg("warn.dml_weak", r2=r2_d))

    result = MethodResult(
        method="Double Machine Learning", key="dml",
        estimand=Msg("estimand.dml"),
        estimate=theta, se=se, ci_low=ci_low, ci_high=ci_high, p_value=p_value,
        n_obs=len(y),
        details=dict(
            n_folds=n_folds, learner="RandomForestRegressor(n_estimators=200, min_samples_leaf=5)",
            r2_outcome=_r2(y, l_hat), r2_treatment=r2_d,
            ols_estimate=float(ols.params[treatment_col]), ols_se=float(ols.bse[treatment_col]),
            covariates=covariate_cols, aipw=ate, estimates=rows,
        ),
        warnings=warnings,
    )
    result.summary_text = format_summary(result, [
        Msg("summary.dml.crossfit", folds=n_folds, r2y=result.details["r2_outcome"], r2d=r2_d),
        Msg("summary.dml.ols", value=result.details["ols_estimate"], se=result.details["ols_se"]),
    ] + ([Msg("summary.dml.aipw", value=ate["estimate"], se=ate["se"], lo=ate["ci_low"], hi=ate["ci_high"],
              clipped=ate["n_clipped"], clip=PROPENSITY_CLIP)] if ate else []))
    return result
