"""
Why double machine learning needs both an orthogonal score and cross-fitting (course lecture 8).

With a binary treatment and confounders X, the ATE can be estimated by
plugging machine-learning fits into an identification formula:

    outcome regression (OR):  mean( mu1(X) - mu0(X) ),
    inverse weighting (IPW):  mean( D Y / e(X) - (1 - D) Y / (1 - e(X)) ).

ML fits are regularized, so their errors shrink more slowly than 1/sqrt(N),
and the plug-in inherits that error to first order: regularization bias.
The augmented (AIPW) score adds a weighted residual term that makes the
estimate insensitive, to first order, to errors in mu and e (Neyman
orthogonality); its error is of the order of the product of the two
nuisance errors. But if the nuisances are fitted on the same units they are
evaluated on, a flexible learner reproduces those units' outcomes, the
residuals are too small, and the correction vanishes: overfitting bias.
Cross-fitting (fit on the other folds, predict on the held-out fold)
restores the needed independence (Chernozhukov et al. 2018).

Four estimators on the same simulated data, all with the random forests of
estimators/dml.py: OR and IPW plug-ins with forests fitted on the whole
sample, AIPW with in-sample forests, and AIPW cross-fitted (dml.cross_fitted_aipw).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from causal_lab.estimators.dml import PROPENSITY_CLIP, _forest, _predict, aipw, cross_fitted_aipw
from causal_lab.utils.i18n import LocalizedError

ESTIMATORS = ("or_plugin", "ipw_plugin", "aipw_in_sample", "aipw_cross_fit")


def estimates(y: np.ndarray, d: np.ndarray, x: np.ndarray, seed: int = 0, folds: int = 5) -> dict:
    """{estimator: (estimate, se or nan)}."""
    y, d, x = np.asarray(y, float), np.asarray(d, int), np.asarray(x, float)
    if d.min() == d.max() or min(int(d.sum()), int((1 - d).sum())) < 2 * folds:
        raise LocalizedError("err.dmlb_small")
    t, c = d == 1, d == 0
    mu1 = _predict(_forest("regressor", seed).fit(x[t], y[t]), x)
    mu0 = _predict(_forest("regressor", seed).fit(x[c], y[c]), x)
    e = _predict(_forest("classifier", seed).fit(x, d), x)
    e_c = np.clip(e, PROPENSITY_CLIP, 1 - PROPENSITY_CLIP)
    ins = aipw(y, d, mu0, mu1, e)
    cf = cross_fitted_aipw(y, d, x, n_folds=folds, seed=seed)
    return {"or_plugin": (float(np.mean(mu1 - mu0)), np.nan),
            "ipw_plugin": (float(np.mean(d * y / e_c - (1 - d) * y / (1 - e_c))), np.nan),
            "aipw_in_sample": (ins["estimate"], ins["se"]),
            "aipw_cross_fit": (cf["estimate"], cf["se"])}


@dataclass(frozen=True)
class DmlWorldConfig:
    n: int = 1000
    covariates: int = 5
    confounding: float = 1.0       # strength of the non-linear confounding
    effect: float = 1.0
    seed: int = 0


def dml_world(cfg: DmlWorldConfig):
    """Y = tau D + g(X) + e with a non-linear g and a non-linear propensity sharing X1 and X2."""
    if cfg.n < 100 or cfg.covariates < 2:
        raise LocalizedError("err.dmlb_small")
    rng = np.random.default_rng(cfg.seed)
    x = rng.uniform(-1, 1, (cfg.n, cfg.covariates))
    g = cfg.confounding * (2 * np.sin(np.pi * x[:, 0]) + 2 * x[:, 1] ** 2 + x[:, 0] * x[:, 1])
    logit = cfg.confounding * (1.5 * np.sin(np.pi * x[:, 0]) + 1.0 * x[:, 1] ** 2 - 0.5)
    d = (rng.uniform(size=cfg.n) < 1 / (1 + np.exp(-logit))).astype(int)
    y = cfg.effect * d + g + rng.normal(0, 1, cfg.n)
    return y, d, x, float(cfg.effect)


def dml_study(cfg: DmlWorldConfig, reps: int = 100) -> pd.DataFrame:
    """Bias, SD, RMSE by estimator; for the two AIPW, coverage of the 95% interval and the mean SE."""
    rows = {k: [] for k in ESTIMATORS}
    for rep in range(reps):
        y, d, x, tau = dml_world(DmlWorldConfig(**{**cfg.__dict__, "seed": cfg.seed + rep + 1}))
        for k, (est, se) in estimates(y, d, x, seed=rep).items():
            rows[k].append((est - tau, se))
    z = stats.norm.ppf(0.975)
    out = []
    for k, v in rows.items():
        err = np.array([a for a, _ in v])
        se = np.array([b for _, b in v])
        out.append({"estimator": k, "bias": float(err.mean()), "sd": float(err.std(ddof=1)),
                    "rmse": float(np.sqrt(np.mean(err ** 2))),
                    "mean_se": float(np.mean(se)) if np.isfinite(se).all() else np.nan,
                    "coverage": float(np.mean(np.abs(err) <= z * se)) if np.isfinite(se).all() else np.nan})
    return pd.DataFrame(out)
