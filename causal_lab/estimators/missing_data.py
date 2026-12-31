"""
Missing data in randomized experiments under restrictions on missingness
(course lecture 23; Robins, Rotnitzky & Zhao 1994, 1995; Zhao & Ding 2024).

Missing outcomes. D is randomized, X observed for everyone, Y observed when
R = 1. Under missingness at random with respect to covariates,
Y(d) independent of R given (D, X), so
    E[Y(d)] = E[ E[Y | D = d, X, R = 1] ]:
the experiment becomes an observational study in (D, X) and the usual
estimators apply:
- complete-case difference in means (consistent only under MCAR);
- complete-case regression with treatment-covariate interactions (Lin),
  consistent when the outcome model is linear;
- inverse probability weighting by a logistic response model
  P(R = 1 | D, X), normalized within arm (Hajek);
- imputation: fit E[Y | D = d, X, R = 1] in each arm, predict for everyone;
- AIPW: imputation plus the IPW-weighted residuals of the respondents,
  consistent if either the response model or the outcome model is right.
The two-step estimators' SEs come from a nonparametric bootstrap that refits
both steps (lecture: account for the first step's uncertainty).

Missing covariates (Zhao & Ding 2024). The covariate X2 is missing for some
units, with missingness that may depend on X2 itself and on the potential
outcomes but not on treatment (pre-treatment covariates). Strategies:
complete-case analysis (drop units with a missing X2), complete-covariate
analysis (drop X2), single imputation (observed mean), the
missingness-indicator method (impute 0, add the indicator M, Lin's
fully-interacted OLS), and the missingness-pattern method (Lin's regression
within each pattern, averaged with the pattern shares). Zhao & Ding show the
indicator method is consistent and at least as efficient as complete-covariate
and single-imputation analysis; complete-case analysis is generally
inconsistent.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from causal_lab.estimators.common import Z_95
from causal_lab.utils.i18n import LocalizedError

BOOT = 200
OUTCOME_METHODS = ("complete_case", "complete_case_lin", "ipw", "imputation", "aipw")
COVARIATE_METHODS = ("unadjusted", "complete_case", "complete_covariate", "single_imputation", "mim", "pattern")


def _logit(x: np.ndarray, r: np.ndarray, iters: int = 50) -> np.ndarray:
    """Logistic regression by Newton's method, with a tiny ridge for separated samples."""
    b = np.zeros(x.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(x @ b, -30, 30)))
        g = x.T @ (r - p) - 1e-6 * b
        h = (x * (p * (1 - p))[:, None]).T @ x + 1e-6 * np.eye(len(b))
        step = np.linalg.solve(h, g)
        b += step
        if np.abs(step).max() < 1e-10:
            break
    return 1 / (1 + np.exp(-np.clip(x @ b, -30, 30)))


def _ols_predict(x_fit, y_fit, x_new):
    beta = np.linalg.lstsq(x_fit, y_fit, rcond=None)[0]
    return x_new @ beta


def outcome_point_estimates(y, d, x, r) -> dict:
    """The five ATE estimates with missing outcomes (y may be NaN where r = 0)."""
    n = len(d)
    one = np.ones(n)
    xc = x - x.mean(axis=0)
    resp = r == 1
    out = {}
    out["complete_case"] = y[resp & (d == 1)].mean() - y[resp & (d == 0)].mean()
    design = np.c_[one, d, xc, d[:, None] * xc]
    beta = np.linalg.lstsq(design[resp], y[resp], rcond=None)[0]
    out["complete_case_lin"] = beta[1]
    pi = _logit(np.c_[one, d, x, d[:, None] * x], r.astype(float))
    pi = np.clip(pi, 1e-3, 1)
    m, yfill = {}, np.where(resp, y, 0.0)
    for arm in (1, 0):
        a = d == arm
        w = r[a] / pi[a]
        ipw_mean = np.sum(w * yfill[a]) / np.sum(w)
        fit = resp & a
        m[arm] = _ols_predict(np.c_[one, x][fit], y[fit], np.c_[one, x])
        out.setdefault("_ipw", {})[arm] = ipw_mean
        aug = m[arm][a] + r[a] / pi[a] * (yfill[a] - m[arm][a])
        out.setdefault("_aipw", {})[arm] = aug.mean()
    out["ipw"] = out["_ipw"][1] - out["_ipw"][0]
    out["imputation"] = m[1].mean() - m[0].mean()
    out["aipw"] = out["_aipw"][1] - out["_aipw"][0]
    return {k: float(out[k]) for k in OUTCOME_METHODS}


def missing_outcomes(y, d, x, r, boot: int = BOOT, seed: int = 0) -> pd.DataFrame:
    y, d, x, r = np.asarray(y, float), np.asarray(d, float), np.asarray(x, float), np.asarray(r, int)
    if x.ndim == 1:
        x = x[:, None]
    if set(np.unique(d)) != {0, 1} or not set(np.unique(r)) <= {0, 1} or len(y) != len(d) or len(x) != len(d) \
            or np.isnan(y[r == 1]).any():
        raise LocalizedError("err.miss_outcomes")
    for arm in (0, 1):
        if ((d == arm) & (r == 1)).sum() < x.shape[1] + 3:
            raise LocalizedError("err.miss_outcomes")
    if boot < 20:
        raise LocalizedError("err.miss_boot")
    est = outcome_point_estimates(y, d, x, r)
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in OUTCOME_METHODS}
    n = len(d)
    for _ in range(boot):
        idx = np.concatenate([rng.choice(np.flatnonzero(d == arm), (d == arm).sum()) for arm in (0, 1)])
        try:
            b = outcome_point_estimates(y[idx], d[idx], x[idx], r[idx])
        except (np.linalg.LinAlgError, ValueError, ZeroDivisionError):
            continue
        for k in OUTCOME_METHODS:
            draws[k].append(b[k])
    rows = []
    for k in OUTCOME_METHODS:
        se = float(np.std(draws[k], ddof=1))
        rows.append((k, est[k], se, est[k] - Z_95 * se, est[k] + Z_95 * se))
    return pd.DataFrame(rows, columns=["estimator", "estimate", "se", "ci_low", "ci_high"])


# ---------------------------------------------------------------- missing covariates
def lin(y, d, x) -> tuple[float, float]:
    """Lin (2013) fully interacted OLS: coefficient on D and its HC2 SE."""
    n = len(y)
    xc = x - x.mean(axis=0) if x.size else np.empty((n, 0))
    design = np.column_stack([np.ones(n), d, xc, d[:, None] * xc])
    bread = np.linalg.pinv(design.T @ design)
    beta = bread @ design.T @ y
    e = y - design @ beta
    h = ((design @ bread) * design).sum(axis=1)
    meat = (design * (e ** 2 / np.clip(1 - h, 1e-8, None))[:, None]).T @ design
    return float(beta[1]), float(np.sqrt((bread @ meat @ bread)[1, 1]))


def missing_covariates(y, d, x1, x2) -> pd.DataFrame:
    """The strategies of Zhao & Ding (2024); x2 holds NaN where it is missing."""
    y, d, x1, x2 = (np.asarray(v, float) for v in (y, d, x1, x2))
    m = np.isnan(x2)
    if set(np.unique(d)) != {0, 1} or m.all() or (~m).sum() < 8 or ((d == 1) & ~m).sum() < 4 \
            or ((d == 0) & ~m).sum() < 4:
        raise LocalizedError("err.miss_covariates")
    rows = []
    rows.append(("unadjusted", *lin(y, d, np.empty((len(y), 0)))))
    cc = ~m
    rows.append(("complete_case", *lin(y[cc], d[cc], np.c_[x1[cc], x2[cc]])))
    rows.append(("complete_covariate", *lin(y, d, x1[:, None])))
    filled = np.where(m, np.nanmean(x2), x2)
    rows.append(("single_imputation", *lin(y, d, np.c_[x1, filled])))
    if m.any():
        rows.append(("mim", *lin(y, d, np.c_[x1, np.where(m, 0.0, x2), m.astype(float)])))
    else:
        rows.append(("mim", *lin(y, d, np.c_[x1, x2])))
    # missingness patterns: X2 observed or not (X1 always observed here)
    est, var = 0.0, 0.0
    for pattern in (False, True):
        g = m == pattern
        if g.sum() == 0:
            continue
        if ((d == 1) & g).sum() < 3 or ((d == 0) & g).sum() < 3:
            raise LocalizedError("err.miss_covariates")
        xs = x1[g][:, None] if pattern else np.c_[x1[g], x2[g]]
        b, s = lin(y[g], d[g], xs)
        share = g.mean()
        est += share * b
        var += share ** 2 * s ** 2
    rows.append(("pattern", est, float(np.sqrt(var))))
    out = pd.DataFrame(rows, columns=["estimator", "estimate", "se"])
    out["n"] = [len(y), int(cc.sum()), len(y), len(y), len(y), len(y)]
    out["ci_low"], out["ci_high"] = out["estimate"] - Z_95 * out["se"], out["estimate"] + Z_95 * out["se"]
    return out


# ---------------------------------------------------------------- worlds
@dataclass(frozen=True)
class MissingWorldConfig:
    n: int = 1000
    effect: float = 1.0
    heterogeneity: float = 1.0      # the effect rises with X1 (and X2): tau(x) = effect + h (x1 + x2) / 2
    response_rate: float = 0.7      # average share of observed outcomes, or of observed X2
    selection: float = 1.0          # missingness on X1 (outcomes) or on X2 and Y(0) (covariates)
    outcome_nonlinear: bool = False  # E[Y(1) | X] has an X1^2 term the linear models miss
    response_nonlinear: bool = False  # the response depends on X1^2, which the logistic model misses
    mnar: float = 0.0               # missing outcomes: treated units' response depends on Y itself (MAR fails)
    seed: int = 42


def _check(cfg: MissingWorldConfig) -> None:
    if cfg.n < 50 or not 0.1 <= cfg.response_rate <= 0.95:
        raise LocalizedError("err.miss_world")


def _calibrate(index: np.ndarray, rate: float) -> np.ndarray:
    """The intercept that makes the mean of logistic(a + index) equal to rate."""
    lo, hi = -20.0, 20.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if np.mean(1 / (1 + np.exp(-(mid + index)))) < rate:
            lo = mid
        else:
            hi = mid
    return 1 / (1 + np.exp(-((lo + hi) / 2 + index)))


def outcome_world(cfg: MissingWorldConfig):
    """Missing outcomes: (y with NaN, d, x, r, true ATE)."""
    _check(cfg)
    rng = np.random.default_rng(cfg.seed)
    x = rng.standard_normal((cfg.n, 2))
    d = np.zeros(cfg.n)
    d[rng.permutation(cfg.n)[: cfg.n // 2]] = 1
    y0 = x @ [1.0, 0.5] + rng.standard_normal(cfg.n)
    # the nonlinear term is in the effect (treated arm only), so a linear outcome model in that arm is wrong;
    # it has mean zero, so the ATE is still cfg.effect
    y1 = y0 + cfg.effect + cfg.heterogeneity * x.mean(axis=1) + (x[:, 0] ** 2 - 1 if cfg.outcome_nonlinear else 0)
    y = np.where(d == 1, y1, y0)
    index = cfg.selection * (x[:, 0] * (d - 0.5) * 2) + 0.5 * cfg.selection * x[:, 1]
    if cfg.response_nonlinear:
        index = index + cfg.selection * (x[:, 0] ** 2 - 1)
    index = index + cfg.mnar * d * (y - y.mean()) / y.std()   # MNAR: treated units respond more when Y is high
    r = (rng.random(cfg.n) < _calibrate(index, cfg.response_rate)).astype(int)
    return np.where(r == 1, y, np.nan), d, x, r, float(cfg.effect)


def covariate_world(cfg: MissingWorldConfig):
    """Missing covariate X2: (y, d, x1, x2 with NaN, true ATE). Missingness depends on X2 and Y(0), not on D."""
    _check(cfg)
    rng = np.random.default_rng(cfg.seed)
    x1, x2 = rng.standard_normal(cfg.n), rng.standard_normal(cfg.n)
    d = np.zeros(cfg.n)
    d[rng.permutation(cfg.n)[: cfg.n // 2]] = 1
    y0 = x1 + x2 + rng.standard_normal(cfg.n)
    y1 = y0 + cfg.effect + cfg.heterogeneity * (x1 + x2) / 2
    y = np.where(d == 1, y1, y0)
    keep = _calibrate(-cfg.selection * (x2 + 0.5 * (y0 - y0.mean())), cfg.response_rate)
    observed = rng.random(cfg.n) < keep
    return y, d, x1, np.where(observed, x2, np.nan), float(cfg.effect)
