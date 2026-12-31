"""
Selection models for missing outcomes (course lecture 23; Heckman 1979; Das, Newey & Vella 2003;
Newey 2009; Puhani 2000).

In an experiment with randomized D, the outcome is observed only when R = 1:

    Y = a + b D + c X + u,        R = 1[g0 + g1 D + g2 X + g3 W + v > 0],

with u and v dependent (who answers depends on the unobserved part of the
outcome). The lecture: "selection modeling (Heckman) is least design-based;
viable mainly with credible exclusion restrictions" -- a variable W that moves
response but not the outcome.

Estimators of b on the respondents:

* complete cases: OLS of Y on (1, D, X). Biased when E[u | R = 1, D, X]
  depends on D, which happens as soon as D changes response.
* Heckman two-step: probit of R on (1, D, X, W); OLS of Y on (1, D, X,
  lambda), lambda = phi(index) / Phi(index) the inverse Mills ratio.
  Consistent if (u, v) are jointly normal.
* Heckman without the excluded W: identified only by the nonlinearity of
  lambda, which is nearly linear over most of its range, so the estimate is
  very imprecise (Puhani 2000).
* Series control function (Das, Newey & Vella 2003; Newey 2009): replace
  lambda by a cubic polynomial in the estimated probit index. It drops the
  normality of the errors (E[u | R = 1, index] is any smooth function of the
  index) and keeps the exclusion restriction; b is identified, the intercept
  is not. With a misspecified first-stage link the index is still the probit's.

Standard errors: nonparametric bootstrap of both steps.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from causal_lab.utils.i18n import LocalizedError

Z95 = float(stats.norm.ppf(0.975))
ESTIMATORS = ("complete_case", "heckman", "heckman_no_exclusion", "series")


def _ols_b(y, x) -> float:
    """Coefficient on the second column (D)."""
    return float(np.linalg.lstsq(x, y, rcond=None)[0][1])


def _probit_index(r, z, iters: int = 50) -> np.ndarray:
    """Probit maximum likelihood by Newton's method (equal to statsmodels' Probit to 1e-6, much
    faster inside the bootstrap); returns the fitted index z @ g."""
    g = np.linalg.lstsq(z, (r - r.mean()) * 2.5, rcond=None)[0]
    q = 2 * r - 1
    for _ in range(iters):
        t = q * (z @ g)
        lam = q * np.exp(stats.norm.logpdf(t) - stats.norm.logcdf(t))      # d loglik / d index
        h = lam * (lam + z @ g)                                             # minus d^2 loglik / d index^2
        step = np.linalg.solve((z * h[:, None]).T @ z, z.T @ lam)
        g = g + step
        if np.max(np.abs(step)) < 1e-10:
            break
    if not np.all(np.isfinite(g)):
        raise ValueError("probit did not converge")
    return z @ g


def _point(y, d, x, w, r) -> dict:
    one = np.ones_like(d)
    obs = r == 1
    base = np.column_stack([one, d, x])
    out = {"complete_case": _ols_b(y[obs], base[obs])}
    idx = _probit_index(r, np.column_stack([one, d, x, w]))
    mills = stats.norm.pdf(idx) / np.clip(stats.norm.cdf(idx), 1e-12, None)
    out["heckman"] = _ols_b(y[obs], np.column_stack([base, mills])[obs])
    idx0 = _probit_index(r, np.column_stack([one, d, x]))
    mills0 = stats.norm.pdf(idx0) / np.clip(stats.norm.cdf(idx0), 1e-12, None)
    out["heckman_no_exclusion"] = _ols_b(y[obs], np.column_stack([base, mills0])[obs])
    s = (idx - idx[obs].mean()) / idx[obs].std()
    out["series"] = _ols_b(y[obs], np.column_stack([base, s, s ** 2, s ** 3])[obs])
    return out


@dataclass(frozen=True)
class SelectionResult:
    table: pd.DataFrame       # estimator, estimate, se, ci_low, ci_high
    response_rate: float
    draws_used: int


def selection_estimates(y, d, x, w, r, draws: int = 200, seed: int = 0) -> SelectionResult:
    """y is read only where r = 1. x: one covariate; w: the variable excluded from the outcome."""
    y, d, x, w = (np.asarray(v, float) for v in (y, d, x, w))
    r = np.asarray(r, int)
    if len(y) < 100 or r.sum() < 30 or (1 - r).sum() < 10 or d.min() == d.max():
        raise LocalizedError("err.heck_config")
    y = np.where(r == 1, y, 0.0)
    try:
        point = _point(y, d, x, w, r)
    except (np.linalg.LinAlgError, ValueError) as exc:
        raise LocalizedError("err.heck_fit") from exc
    rng = np.random.default_rng(seed)
    n, boot = len(y), []
    for _ in range(draws):
        i = rng.integers(0, n, n)
        if r[i].sum() < 30 or d[i].min() == d[i].max():
            continue
        try:
            boot.append(_point(y[i], d[i], x[i], w[i], r[i]))
        except (np.linalg.LinAlgError, ValueError):
            continue
    if len(boot) < 20:
        raise LocalizedError("err.heck_fit")
    rows = []
    for k in ESTIMATORS:
        se = float(np.std([b[k] for b in boot], ddof=1))
        rows.append((k, point[k], se, point[k] - Z95 * se, point[k] + Z95 * se))
    return SelectionResult(pd.DataFrame(rows, columns=["estimator", "estimate", "se", "ci_low", "ci_high"]),
                           float(r.mean()), len(boot))


# ---------------------------------------------------------------- world
@dataclass(frozen=True)
class SelectionWorldConfig:
    """Randomized D; response depends on D, X, the excluded W (strength `exclusion`) and v;
    u = rho v + sqrt(1 - rho^2) e. errors = "normal" (Heckman's model) or "skewed" (v standardized
    chi-square(2), u depends on v through (v^2 - 1)/sqrt(8) as well; u keeps variance 1)."""
    n: int = 2000
    effect: float = 1.0
    rho: float = 0.6
    exclusion: float = 1.0           # g3, coefficient of W in response
    response_shift: float = 0.5      # g1, effect of D on response
    errors: str = "normal"
    seed: int = 0


def selection_world(cfg: SelectionWorldConfig):
    """(y, d, x, w, r, b)."""
    if cfg.n < 100 or not -0.95 <= cfg.rho <= 0.95 or cfg.errors not in ("normal", "skewed"):
        raise LocalizedError("err.heck_config")
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n
    d = rng.permutation(np.r_[np.ones(n // 2), np.zeros(n - n // 2)])
    x, w, e = rng.standard_normal((3, n))
    if cfg.errors == "normal":
        v = rng.standard_normal(n)
        u = cfg.rho * v + np.sqrt(1 - cfg.rho ** 2) * e
    else:
        v = (rng.chisquare(2, n) - 2) / 2
        s = v + (v ** 2 - 1) / np.sqrt(8)                 # mean 0, variance 2 + 2 E[v^3] / sqrt(8)
        u = cfg.rho * s / np.sqrt(2 + 4 / np.sqrt(8)) + np.sqrt(1 - cfg.rho ** 2) * e
    y = 0.5 + cfg.effect * d + 0.5 * x + u
    r = (0.2 + cfg.response_shift * d + 0.5 * x + cfg.exclusion * w + v > 0).astype(int)
    return y, d, x, w, r, float(cfg.effect)


def selection_study(cfg: SelectionWorldConfig, reps: int = 200, draws: int = 100) -> pd.DataFrame:
    """Bias, SD, RMSE and 95% coverage of each estimator of b over fresh samples."""
    err = {k: [] for k in ESTIMATORS}
    cov = {k: [] for k in ESTIMATORS}
    for rep in range(reps):
        y, d, x, w, r, b = selection_world(SelectionWorldConfig(**{**cfg.__dict__, "seed": cfg.seed + rep + 1}))
        try:
            res = selection_estimates(y, d, x, w, r, draws=draws, seed=rep)
        except LocalizedError:
            continue
        for _, row in res.table.iterrows():
            err[row["estimator"]].append(row["estimate"] - b)
            cov[row["estimator"]].append(row["ci_low"] <= b <= row["ci_high"])
    return pd.DataFrame([{"estimator": k, "bias": float(np.mean(v)), "sd": float(np.std(v, ddof=1)),
                          "rmse": float(np.sqrt(np.mean(np.square(v)))), "coverage": float(np.mean(cov[k]))}
                         for k, v in err.items()])
