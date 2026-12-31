"""
Stable balancing weights for the ATT (course lecture 7; Zubizarreta 2015; Chattopadhyay, Hase &
Zubizarreta 2020).

The lecture: "set covariate balance as an objective and optimize with respect
to it, under limits on the dispersion of the weights: this helps the
stability and accuracy of the estimates". Stable balancing weights (SBW) for
the control units solve

    min_w  sum_i (w_i - 1/N0)^2
    s.t.   |sum_i w_i z_ik| <= delta   for every covariate k,
           sum_i w_i = 1,  w_i >= 0,

with z_ik = (X_ik - mean of X_k among the treated) / SD of X_k: the weighted
control mean of each covariate must be within delta standard deviations of
the treated mean. delta = 0 asks for exact mean balance (the constraints of
entropy balancing, Hainmueller 2012, with a variance instead of an entropy
objective); a positive delta trades a little imbalance for more even
weights, i.e. a larger effective sample size.

The problem is a quadratic program; its dual has 2K + 1 variables
(mu for the sum, alpha, beta >= 0 for the two sides of each balance
constraint) and the primal solution is w = max(0, 1/N0 - mu - Z (alpha - beta)).
The dual is maximized by L-BFGS-B. If the treated means lie outside what the
controls can reach within delta, no weights exist and the estimator is not
reported.

Estimator: mean of Y among the treated minus the weighted control mean. As in
the lecture, the weights are estimated, so the standard error is a
nonparametric bootstrap that re-solves the weights in each draw.
Compared with inverse probability weighting with a logit propensity (odds
e/(1 - e) for the controls) and entropy balancing.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import optimize, stats

from causal_lab.estimators.weighting import entropy_weights
from causal_lab.utils.i18n import LocalizedError

Z95 = float(stats.norm.ppf(0.975))
FEASIBILITY_TOL = 1e-5


def _standardized(xc: np.ndarray, target: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return (xc - target) / scale


def sbw_weights(x_control, target, delta: float = 0.0, scale=None) -> np.ndarray | None:
    """Stable balancing weights (sum 1) of the controls, or None if infeasible."""
    x_control = np.atleast_2d(np.asarray(x_control, float))
    n0, k = x_control.shape
    if scale is None:
        scale = x_control.std(axis=0)
    scale = np.where(np.asarray(scale) > 0, scale, 1.0)
    z = _standardized(x_control, np.asarray(target, float), scale)
    u = 1.0 / n0

    def w_of(theta):
        mu, a, b = theta[0], theta[1:k + 1], theta[k + 1:]
        return np.maximum(0.0, u - mu - z @ (a - b))

    def neg_dual(theta):
        mu, a, b = theta[0], theta[1:k + 1], theta[k + 1:]
        w = w_of(theta)
        zw = z.T @ w
        g = 0.5 * np.sum((w - u) ** 2) + mu * (w.sum() - 1) + (a - b) @ zw - delta * np.sum(a + b)
        grad = np.concatenate([[w.sum() - 1], zw - delta, -zw - delta])
        return -g, -grad

    bounds = [(None, None)] + [(0, None)] * (2 * k)
    res = optimize.minimize(neg_dual, np.zeros(2 * k + 1), jac=True, method="L-BFGS-B", bounds=bounds,
                            options={"maxiter": 5000, "ftol": 1e-15, "gtol": 1e-12})
    w = w_of(res.x)
    if w.sum() <= 0:
        return None
    w = w / w.sum()
    if np.max(np.abs(z.T @ w)) > delta + FEASIBILITY_TOL:
        return None
    return w


def _logit_ps(d, x, iters: int = 100) -> np.ndarray:
    z = np.column_stack([np.ones(len(d)), x])
    b = np.zeros(z.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(z @ b)))
        step = np.linalg.solve((z * (p * (1 - p))[:, None]).T @ z + 1e-10 * np.eye(len(b)), z.T @ (d - p))
        b += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return 1 / (1 + np.exp(-(z @ b)))


def ess(w: np.ndarray) -> float:
    return float(w.sum() ** 2 / np.sum(w ** 2))


def _weights(method: str, d, x, delta_small: float, delta_large: float):
    t, c = d == 1, d == 0
    target, scale = x[t].mean(axis=0), x[t].std(axis=0)
    if method == "ipw":
        ps = _logit_ps(d, x)
        w = ps[c] / (1 - ps[c])
        return w / w.sum()
    if method == "entropy":
        return entropy_weights(x[c], target)
    delta = {"sbw_exact": 0.0, "sbw_small": delta_small, "sbw_large": delta_large}[method]
    return sbw_weights(x[c], target, delta, scale)


METHODS = ("ipw", "entropy", "sbw_exact", "sbw_small", "sbw_large")


@dataclass(frozen=True)
class BalanceResult:
    table: pd.DataFrame       # method, estimate, se, ci_low, ci_high, ess, max_weight, max_imbalance
    naive: float
    n_control: int


def balancing_estimates(y, d, x, delta_small: float = 0.02, delta_large: float = 0.1, draws: int = 200,
                        seed: int = 0) -> BalanceResult:
    y, x = np.asarray(y, float), np.atleast_2d(np.asarray(x, float))
    if x.shape[0] != len(y):
        x = x.T
    d = np.asarray(d, int)
    t, c = d == 1, d == 0
    if t.sum() < 10 or c.sum() < 10 or not 0 <= delta_small <= delta_large:
        raise LocalizedError("err.sbw_config")
    scale = x[t].std(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    rng = np.random.default_rng(seed)
    idx = [rng.integers(0, len(y), len(y)) for _ in range(draws)]
    rows = []
    for m in METHODS:
        w = _weights(m, d, x, delta_small, delta_large)
        if w is None:
            rows.append((m, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan))
            continue
        est = float(y[t].mean() - w @ y[c])
        imb = float(np.max(np.abs((w @ x[c] - x[t].mean(axis=0)) / scale)))
        boot = []
        for i in idx:
            di, xi, yi = d[i], x[i], y[i]
            if di.sum() < 5 or (1 - di).sum() < 5:
                continue
            wi = _weights(m, di, xi, delta_small, delta_large)
            if wi is not None:
                boot.append(yi[di == 1].mean() - wi @ yi[di == 0])
        se = float(np.std(boot, ddof=1)) if len(boot) > 10 else np.nan
        rows.append((m, est, se, est - Z95 * se, est + Z95 * se, ess(w), float(w.max()), imb))
    table = pd.DataFrame(rows, columns=["method", "estimate", "se", "ci_low", "ci_high", "ess", "max_weight",
                                        "max_imbalance"])
    return BalanceResult(table, float(y[t].mean() - y[c].mean()), int(c.sum()))


# ---------------------------------------------------------------- world
@dataclass(frozen=True)
class BalanceWorldConfig:
    """Five normal covariates; treatment by a logit whose slope `selection` sets the overlap;
    outcome linear in X plus `nonlinearity` (x1^2 - 1); constant effect."""
    n: int = 1000
    selection: float = 0.6
    nonlinearity: float = 0.0
    effect: float = 1.0
    seed: int = 0


def balance_world(cfg: BalanceWorldConfig):
    """(y, d, x, att)."""
    if cfg.n < 100 or cfg.selection < 0:
        raise LocalizedError("err.sbw_config")
    rng = np.random.default_rng(cfg.seed)
    x = rng.standard_normal((cfg.n, 5))
    lin = cfg.selection * (x[:, 0] + 0.5 * x[:, 1] - 0.5 * x[:, 2]) - 0.5
    d = (rng.uniform(size=cfg.n) < 1 / (1 + np.exp(-lin))).astype(int)
    y = x @ np.array([1.0, 1.0, 0.5, 0.5, 0.0]) + cfg.nonlinearity * (x[:, 0] ** 2 - 1) + cfg.effect * d \
        + rng.standard_normal(cfg.n)
    return y, d, x, float(cfg.effect)


def balance_study(cfg: BalanceWorldConfig, reps: int = 200, draws: int = 100, delta_small: float = 0.02,
                  delta_large: float = 0.1) -> pd.DataFrame:
    """Bias, SD, RMSE, bootstrap coverage, mean ESS and mean largest weight per method."""
    acc = {m: {"err": [], "cov": [], "ess": [], "maxw": []} for m in METHODS}
    for rep in range(reps):
        y, d, x, tau = balance_world(BalanceWorldConfig(**{**cfg.__dict__, "seed": cfg.seed + rep + 1}))
        r = balancing_estimates(y, d, x, delta_small, delta_large, draws=draws, seed=rep)
        for _, row in r.table.iterrows():
            if np.isnan(row["estimate"]):
                continue
            a = acc[row["method"]]
            a["err"].append(row["estimate"] - tau)
            a["cov"].append(row["ci_low"] <= tau <= row["ci_high"])
            a["ess"].append(row["ess"])
            a["maxw"].append(row["max_weight"])
    return pd.DataFrame([{"method": m, "bias": float(np.mean(a["err"])), "sd": float(np.std(a["err"], ddof=1)),
                          "rmse": float(np.sqrt(np.mean(np.square(a["err"])))), "coverage": float(np.mean(a["cov"])),
                          "ess": float(np.mean(a["ess"])), "max_weight": float(np.mean(a["maxw"])),
                          "solved": len(a["err"]) / reps} for m, a in acc.items()])
