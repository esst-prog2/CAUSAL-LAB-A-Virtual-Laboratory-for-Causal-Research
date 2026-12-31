"""
Shift-share (Bartik) instruments (course lecture 10).

Location i's exposure combines its industry shares s_ij (lagged, summing to
one) with national industry shocks g_j: the instrument is z_i = sum_j s_ij g_j
(Autor, Dorn & Hanson 2013 use Chinese imports into other high-income
countries as the shocks). The 2SLS regression of the outcome change y_i on
the endogenous exposure x_i, with a constant, uses z_i as the instrument.

Identification (Borusyak, Hull & Jaravel 2022): with many shocks that are as
good as randomly assigned relative to the industries' unobservables, the
estimate is the shock-level IV regression of the share-weighted averages of
residualized outcomes and exposures,
    beta = sum_j s_j g~_j y_j / sum_j s_j g~_j x_j,  s_j = sum_i s_ij,
    y_j = sum_i s_ij y~_i / s_j,
with g~_j the shocks centred at their s_j-weighted mean (equal to the 2SLS
estimate exactly; checked by the tests).

Inference (Adao, Kolesar & Morales 2019): locations with similar shares share
industry-level unobservables, so their residuals are correlated and
location-level robust SEs are too small. The exposure-robust SE treats the
shocks as the source of variation:
    se^2 = sum_j g~_j^2 (sum_i s_ij e_i)^2 / (sum_i z~_i x_i)^2,
which is BHJ's shock-level heteroskedasticity-robust SE. In the simulated
world the shares and the industry unobservables are held fixed and the shocks
are redrawn, the thought experiment of AKM and BHJ.

Rotemberg weights (Goldsmith-Pinkham, Sorkin & Swift 2020) show which
industries drive the estimate: beta = sum_j a_j beta_j with
a_j = g~_j sum_i s_ij x~_i / sum_i z~_i x~_i and beta_j the just-identified IV
estimate using industry j's share as the instrument.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm

from causal_lab.estimators.common import Z_95
from causal_lab.utils.i18n import LocalizedError


@dataclass(frozen=True)
class ShiftShareResult:
    estimates: pd.DataFrame       # estimator, estimate, se, ci_low, ci_high
    rotemberg: pd.DataFrame       # industry, weight, beta_j, shock, share
    first_stage_f: float
    n_locations: int
    n_industries: int


def shift_share_iv(y, x, shares, shocks, top: int = 5) -> ShiftShareResult:
    y, x = np.asarray(y, float), np.asarray(x, float)
    s, g = np.asarray(shares, float), np.asarray(shocks, float)
    n, j = s.shape
    if len(y) != n or len(x) != n or len(g) != j or j < 3:
        raise LocalizedError("err.ssiv_shapes")
    if not np.allclose(s.sum(axis=1), 1, atol=1e-6) or (s < 0).any():
        raise LocalizedError("err.ssiv_shares")
    z = s @ g
    yt, xt, zt = y - y.mean(), x - x.mean(), z - z.mean()
    if abs(zt @ xt) < 1e-12:
        raise LocalizedError("err.ssiv_weak")
    beta = float(zt @ yt / (zt @ xt))
    e = yt - beta * xt
    # location-level robust (HC1) SE of the just-identified IV with a constant
    hc = float(np.sqrt(n / (n - 2) * np.sum(zt ** 2 * e ** 2)) / abs(zt @ xt))
    sj = s.sum(axis=0)
    gt = g - np.average(g, weights=sj)
    r = s.T @ e
    akm = float(np.sqrt(np.sum(gt ** 2 * r ** 2)) / abs(zt @ xt))
    ols = sm.OLS(y, sm.add_constant(x)).fit(cov_type="HC1")
    fs = sm.OLS(x, sm.add_constant(z)).fit(cov_type="HC1")
    rows = [("ols", float(ols.params[1]), float(ols.bse[1])), ("tsls_robust", beta, hc), ("tsls_akm", beta, akm)]
    est = pd.DataFrame(rows, columns=["estimator", "estimate", "se"])
    est["ci_low"], est["ci_high"] = est["estimate"] - Z_95 * est["se"], est["estimate"] + Z_95 * est["se"]

    sx = s.T @ xt
    alpha = gt * sx / (zt @ xt)
    with np.errstate(divide="ignore", invalid="ignore"):
        bj = (s.T @ yt) / sx
    order = np.argsort(-np.abs(alpha))[:top]
    rot = pd.DataFrame({"industry": order, "weight": alpha[order], "beta_j": bj[order], "shock": g[order],
                        "share": sj[order] / n})
    return ShiftShareResult(est, rot, float(fs.tvalues[1] ** 2), n, j)


def shock_level_estimate(y, x, shares, shocks) -> float:
    """The BHJ shock-level IV regression (for the equivalence check)."""
    s, g = np.asarray(shares, float), np.asarray(shocks, float)
    y, x = np.asarray(y, float), np.asarray(x, float)
    sj = s.sum(axis=0)
    ybar, xbar = s.T @ (y - y.mean()) / sj, s.T @ (x - x.mean()) / sj
    gt = g - np.average(g, weights=sj)
    return float(np.sum(sj * gt * ybar) / np.sum(sj * gt * xbar))


# ---------------------------------------------------------------- world
@dataclass(frozen=True)
class ShiftShareWorldConfig:
    locations: int = 300
    industries: int = 40
    concentration: float = 0.3      # Dirichlet parameter of the shares: small = specialized locations
    effect: float = -1.0            # effect of exposure on the outcome
    endogeneity: float = 1.0        # local demand drives both exposure and the outcome
    industry_noise: float = 1.0     # SD of industry-level unobservables in the outcome (correlated residuals)
    shock_confounding: float = 0.0  # correlation of the shocks with those unobservables (violates exogeneity)
    design_seed: int = 7            # the shares and the industry unobservables, held fixed across draws
    seed: int = 42                  # the shocks and the local noise (the design-based source of randomness)


def shift_share_world(cfg: ShiftShareWorldConfig) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict]:
    if cfg.locations < 10 or cfg.industries < 3 or cfg.concentration <= 0:
        raise LocalizedError("err.ssiv_shapes")
    fixed = np.random.default_rng(cfg.design_seed)
    size = fixed.gamma(1.0, 1.0, cfg.industries)                 # industries differ in national size
    shares = fixed.dirichlet(cfg.concentration * size / size.mean(), cfg.locations)
    nu = fixed.standard_normal(cfg.industries)
    rng = np.random.default_rng(cfg.seed)
    rho = float(np.clip(cfg.shock_confounding, -1, 1))
    shocks = rho * nu + np.sqrt(1 - rho ** 2) * rng.standard_normal(cfg.industries)
    u = rng.standard_normal(cfg.locations)
    x = shares @ shocks + 0.5 * u + 0.3 * rng.standard_normal(cfg.locations)
    y = cfg.effect * x + cfg.endogeneity * u + cfg.industry_noise * (shares @ nu) + rng.standard_normal(cfg.locations)
    df = pd.DataFrame({"y": y, "x": x, "z": shares @ shocks})
    return df, shares, shocks, dict(effect=cfg.effect)
