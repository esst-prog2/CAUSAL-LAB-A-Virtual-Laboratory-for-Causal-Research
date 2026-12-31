"""
Causal mediation analysis (course lecture 20, slides 26-33).

Binary treatment T, mediator M (continuous or binary), outcome Y,
pre-treatment covariates X, optionally post-treatment confounders Z of the
mediator-outcome relation. Estimands (Imai, Keele & Yamamoto 2010):

    total effect   tau      = E[Y(1, M(1)) - Y(0, M(0))]
    ACME(t)        delta(t) = E[Y(t, M(1)) - Y(t, M(0))]   (natural indirect effect)
    ANDE(t)        zeta(t)  = E[Y(1, M(t)) - Y(0, M(t))]   (natural direct effect)
    ACDE(m)        xi(m)    = E[Y(1, m) - Y(0, m)]          (controlled direct effect)

with tau = delta(t) + zeta(1 - t).

Natural effects, under sequential ignorability (T ignorable given X; M
ignorable given T and X; no post-treatment confounder), by the plug-in
formula of the lecture (slides 30, 32) with a linear outcome model with a
T x M interaction,
    Y = b0 + bT T + bM M + bTM T M + bX X + e,
and a mediator model E[M | T, X] (linear for a continuous M, logit for a
binary one):
    delta(t) = (bM + t bTM) * mean_i (E[M | 1, X_i] - E[M | 0, X_i]),
    zeta(t)  = bT + bTM * mean_i E[M | t, X_i].
With a linear mediator model and no interaction this is the product of
coefficients a_T b_M of Baron & Kenny (1986); its delta-method (Sobel)
standard error is reported too.

Controlled direct effect, by sequential g-estimation (Acharya, Blackwell &
Sen 2016; slide 31), which allows post-treatment confounders Z under "no
interaction" of M with Z: regress Y on (T, M, T M, X, Z) to get the effect
of M at each treatment level, remove it ("demediate":
Y - (gamma_M + gamma_TM T)(M - m)), and regress the demediated outcome on
(T, X). m is the median of M unless given.

Inference: nonparametric bootstrap of the observations (BOOT_DRAWS draws,
seed 0), percentile intervals, for every quantity at once.

Sensitivity (Imai, Keele & Yamamoto 2010, Theorem 2), for the model without
interaction: if the errors of the mediator and outcome equations have
correlation rho (an unmeasured confounder of M and Y), the ACME is
    delta(rho) = a_T (sigma_1 / sigma_2) [rho~ - rho sqrt((1 - rho~^2) / (1 - rho^2))],
sigma_1 the residual SD of Y on (T, X), sigma_2 that of M on (T, X), rho~ the
correlation of the two residuals; delta(0) = a_T b_M, and the ACME is zero at
rho = rho~ (continuous mediator only).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from causal_lab.utils.i18n import LocalizedError

BOOT_DRAWS = 1000
BOOT_SEED = 0
RHO_GRID = np.round(np.linspace(-0.9, 0.9, 37), 4)
ESTIMANDS = ("total", "acme_1", "acme_0", "ande_1", "ande_0", "acde", "prop_mediated", "acme_product")


def _ols(y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    return beta, y - x @ beta


def _logit(m: np.ndarray, x: np.ndarray, iters: int = 100) -> np.ndarray:
    beta = np.zeros(x.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-x @ beta))
        w = np.clip(p * (1 - p), 1e-10, None)
        step = np.linalg.solve(x.T @ (x * w[:, None]), x.T @ (m - p))
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return beta


def _point(t, m, y, x, z, binary_m: bool, m_ref: float) -> dict:
    n = len(y)
    ones = np.ones((n, 1))
    design_m = np.column_stack([ones, t, x])
    if binary_m:
        g = _logit(m, design_m)
        mean_m = lambda tt: 1 / (1 + np.exp(-(np.column_stack([ones, np.full(n, tt), x]) @ g)))
    else:
        g, _ = _ols(m, design_m)
        mean_m = lambda tt: np.column_stack([ones, np.full(n, tt), x]) @ g
    m1, m0 = mean_m(1.0), mean_m(0.0)
    b, _ = _ols(y, np.column_stack([ones, t, m, t * m, x]))
    b_t, b_m, b_tm = b[1], b[2], b[3]
    shift = float(np.mean(m1 - m0))
    out = {"acme_1": (b_m + b_tm) * shift, "acme_0": b_m * shift,
           "ande_1": b_t + b_tm * float(m1.mean()), "ande_0": b_t + b_tm * float(m0.mean())}
    out["total"] = out["acme_1"] + out["ande_0"]
    out["prop_mediated"] = (out["acme_0"] + out["acme_1"]) / 2 / out["total"] if out["total"] != 0 else np.nan
    # Baron & Kenny without interaction: a_T * b_M.
    b0, _ = _ols(y, np.column_stack([ones, t, m, x]))
    out["acme_product"] = (g[1] if not binary_m else shift) * b0[2]
    # ACDE(m) by sequential g-estimation, with post-treatment confounders Z.
    gamma, _ = _ols(y, np.column_stack([ones, t, m, t * m, x, z]))
    demediated = y - (gamma[2] + gamma[3] * t) * (m - m_ref)
    out["acde"] = float(_ols(demediated, np.column_stack([ones, t, x]))[0][1])
    return {k: float(v) for k, v in out.items()}


@dataclass
class MediationResult:
    table: pd.DataFrame            # estimand, estimate, se, ci_low, ci_high, p_value
    sobel_se: float | None         # delta-method SE of a_T b_M (continuous mediator)
    sensitivity: pd.DataFrame | None   # rho, acme, ci_low, ci_high (continuous mediator)
    rho_zero: float | None         # rho at which the ACME (no interaction) is zero
    n: int
    binary_mediator: bool
    draws: int


def mediation(df: pd.DataFrame, outcome: str, treatment: str, mediator: str,
              covariates: list[str] | None = None, post_treatment: list[str] | None = None,
              m_ref: float | None = None, draws: int = BOOT_DRAWS, seed: int = BOOT_SEED) -> MediationResult:
    covariates, post_treatment = list(covariates or []), list(post_treatment or [])
    data = df[[outcome, treatment, mediator] + covariates + post_treatment].dropna()
    t = data[treatment].to_numpy(float)
    if not set(np.unique(t)) <= {0.0, 1.0} or len(np.unique(t)) < 2:
        raise LocalizedError("err.mediation_binary_treatment", column=treatment)
    m = data[mediator].to_numpy(float)
    y = data[outcome].to_numpy(float)
    x = data[covariates].to_numpy(float).reshape(len(data), -1)
    z = data[post_treatment].to_numpy(float).reshape(len(data), -1)
    binary_m = set(np.unique(m)) <= {0.0, 1.0}
    if len(np.unique(m)) < 2:
        raise LocalizedError("err.mediation_constant_mediator", column=mediator)
    m_ref = float(np.median(m)) if m_ref is None else float(m_ref)
    n = len(y)
    point = _point(t, m, y, x, z, binary_m, m_ref)

    rng = np.random.default_rng(seed)
    boot = []
    while len(boot) < draws:
        i = rng.integers(0, n, n)
        if len(np.unique(t[i])) < 2 or len(np.unique(m[i])) < 2:
            continue
        boot.append(_point(t[i], m[i], y[i], x[i], z[i], binary_m, m_ref))
    rows = []
    for key in ESTIMANDS:
        values = np.array([b[key] for b in boot])
        values = values[np.isfinite(values)]
        se = float(np.std(values, ddof=1))
        lo, hi = np.quantile(values, [0.025, 0.975])
        # Percentile p-value: twice the smaller tail share beyond zero.
        p = float(min(1.0, 2 * min(np.mean(values <= 0), np.mean(values >= 0))))
        rows.append(dict(estimand=key, estimate=point[key], se=se, ci_low=float(lo), ci_high=float(hi), p_value=p))
    table = pd.DataFrame(rows)

    sobel_se = sensitivity = rho_zero = None
    if not binary_m:
        sobel_se = sobel(t, m, y, x)
        sensitivity, rho_zero = _sensitivity(t, m, y, x, rng, draws)
    return MediationResult(table, sobel_se, sensitivity, rho_zero, n, binary_m, len(boot))


def sobel(t, m, y, x, ml: bool = False) -> float:
    """Delta-method SE of a_T b_M (Sobel 1982), OLS variances with n - k
    degrees of freedom; ml=True divides by n instead, as lavaan's ML fit."""
    n = len(y)
    ones = np.ones((n, 1))
    dm, dy = np.column_stack([ones, t, x]), np.column_stack([ones, t, m, x])
    g, e_m = _ols(m, dm)
    b, e_y = _ols(y, dy)
    var_g = np.linalg.inv(dm.T @ dm)[1, 1] * (e_m @ e_m) / (n if ml else n - dm.shape[1])
    var_b = np.linalg.inv(dy.T @ dy)[2, 2] * (e_y @ e_y) / (n if ml else n - dy.shape[1])
    return float(np.sqrt(g[1] ** 2 * var_b + b[2] ** 2 * var_g))


def acme_at_rho(t, m, y, x, rho: np.ndarray) -> tuple[np.ndarray, float]:
    """ACME(rho) of the model without interaction, and rho~."""
    ones = np.ones((len(y), 1))
    design = np.column_stack([ones, t, x])
    g, e_m = _ols(m, design)
    _, e_y = _ols(y, design)
    sigma_1, sigma_2 = np.std(e_y), np.std(e_m)
    rho_t = float(np.corrcoef(e_y, e_m)[0, 1])
    rho = np.asarray(rho, float)
    acme = g[1] * sigma_1 / sigma_2 * (rho_t - rho * np.sqrt((1 - rho_t ** 2) / (1 - rho ** 2)))
    return acme, rho_t


def _sensitivity(t, m, y, x, rng, draws) -> tuple[pd.DataFrame, float]:
    acme, rho_t = acme_at_rho(t, m, y, x, RHO_GRID)
    n = len(y)
    boot = np.array([acme_at_rho(t[i], m[i], y[i], x[i], RHO_GRID)[0]
                     for i in (rng.integers(0, n, n) for _ in range(draws))])
    lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
    return pd.DataFrame({"rho": RHO_GRID, "acme": acme, "ci_low": lo, "ci_high": hi}), rho_t
