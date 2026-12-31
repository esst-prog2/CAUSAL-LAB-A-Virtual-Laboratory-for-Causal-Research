"""
Power of a difference-in-differences design (course lecture 12; Burlig,
Preonas & Woerman 2020; Weiss 2026).

Balanced panel of N units (N1 treated, N0 control), m pre and r post periods,
one event. Outcomes Y_it = a_i + l_t + tau D_it + e_it, with e_it stationary
AR(1) within unit: Var(e_it) = sigma^2, Corr(e_it, e_is) = rho^|t-s|. In a
balanced panel with a single event, the TWFE coefficient equals the
difference across groups of the unit-level contrasts
    Delta_i = mean of post-period outcomes - mean of pre-period outcomes,
so its variance is exactly
    Var(tau_hat) = a' Sigma a (1/N1 + 1/N0),  a = (-1/m, ..., -1/m, 1/r, ..., 1/r),
with Sigma the AR(1) covariance of one unit's errors. The minimum detectable
effect at level alpha and power 1 - beta is (z_{1-alpha/2} + z_{1-beta}) SE.
Serial correlation changes a' Sigma a: positive rho makes more periods worth
less (the effective sample size is the number of units), which is why a power
calculation that treats unit-periods as independent can be far off
(Burlig, Preonas & Woerman 2020).

The simulation draws the panel's unit contrasts (exactly what TWFE uses: unit
and period effects cancel) and reports the rejection rate and the coverage of
three intervals: TWFE with unit-clustered CR1 SEs and normal critical values,
the same SE with t(N - 1) critical values, and a block bootstrap that
resamples units within each group (Weiss: block bootstrap helps coverage, but
power stays low with few units).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from causal_lab.utils.i18n import LocalizedError

METHODS = ("cr1_normal", "cr1_t", "block_bootstrap")


@dataclass(frozen=True)
class DidPowerConfig:
    units: int = 50
    treated_share: float = 0.5
    pre_periods: int = 5
    post_periods: int = 5
    sd: float = 1.0          # SD of the idiosyncratic error (after unit and period effects)
    rho: float = 0.5         # AR(1) coefficient of the errors within unit
    effect: float = 0.3
    alpha: float = 0.05
    power: float = 0.8
    sims: int = 500
    boot: int = 199
    seed: int = 42


def _check(cfg: DidPowerConfig) -> tuple[int, int]:
    n1 = int(round(cfg.units * cfg.treated_share))
    n0 = cfg.units - n1
    if (n1 < 2 or n0 < 2 or cfg.pre_periods < 1 or cfg.post_periods < 1 or cfg.sd <= 0
            or not -1 < cfg.rho < 1):
        raise LocalizedError("err.dpow_design")
    if not 0 < cfg.alpha < 1 or not 0 < cfg.power < 1:
        raise LocalizedError("err.dpow_levels")
    return n1, n0


def _contrast(m: int, r: int) -> np.ndarray:
    return np.r_[np.full(m, -1 / m), np.full(r, 1 / r)]


def contrast_variance(m: int, r: int, sd: float, rho: float) -> float:
    """a' Sigma a for one unit."""
    t = np.arange(m + r)
    sigma = sd ** 2 * rho ** np.abs(t[:, None] - t[None, :])
    a = _contrast(m, r)
    return float(a @ sigma @ a)


def analytic_se(cfg: DidPowerConfig, rho: float | None = None) -> float:
    n1, n0 = _check(cfg)
    rho = cfg.rho if rho is None else rho
    return float(np.sqrt(contrast_variance(cfg.pre_periods, cfg.post_periods, cfg.sd, rho) * (1 / n1 + 1 / n0)))


def power_at(effect, se: float, alpha: float) -> np.ndarray:
    z = stats.norm.ppf(1 - alpha / 2)
    e = np.asarray(effect, float) / se
    return stats.norm.cdf(e - z) + stats.norm.cdf(-e - z)


def mde(se: float, alpha: float, power: float) -> float:
    return float((stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)) * se)


def design_table(cfg: DidPowerConfig, units=(20, 50, 100, 200, 500), periods=(2, 4, 10, 20)) -> pd.DataFrame:
    """MDE by number of units and total periods (split evenly pre/post), under rho and under independence."""
    rows = []
    for n in units:
        for t in periods:
            c = DidPowerConfig(**{**cfg.__dict__, "units": n, "pre_periods": t // 2, "post_periods": t - t // 2})
            rows.append((n, t, mde(analytic_se(c), c.alpha, c.power), mde(analytic_se(c, 0.0), c.alpha, c.power)))
    return pd.DataFrame(rows, columns=["units", "periods", "mde", "mde_independent"])


def twfe_cr1_se(delta: np.ndarray, treated: np.ndarray, periods: int) -> np.ndarray:
    """Unit-clustered CR1 SE of the TWFE coefficient, from the unit contrasts (last axis = units).

    The cluster scores of the balanced single-event TWFE regression are proportional to the
    within-group deviations of Delta_i, so CR0 = sum_g sum_{i in g} u_i^2 / N_g^2 (times the
    squared ratio of the contrast scaling, which is one here); CR1 multiplies by
    G/(G-1) (NT-1)/(NT-K) with K = N + T regressors, as in statsmodels and Stata.
    """
    n = delta.shape[-1]
    v = 0.0
    for g in (True, False):
        d = delta[..., treated == g]
        u = d - d.mean(axis=-1, keepdims=True)
        v = v + (u ** 2).sum(axis=-1) / d.shape[-1] ** 2
    nt = n * periods
    return np.sqrt(v * n / (n - 1) * (nt - 1) / (nt - n - periods))


@dataclass(frozen=True)
class DidPowerResult:
    analytic: pd.DataFrame      # quantity, value
    simulation: pd.DataFrame    # method, size, power, coverage, mean_se
    sd_estimate: float          # SD of the estimates across simulated panels
    n_treated: int
    n_control: int


def simulate(cfg: DidPowerConfig) -> DidPowerResult:
    n1, n0 = _check(cfg)
    if cfg.sims < 20 or cfg.boot < 19:
        raise LocalizedError("err.dpow_sims")
    m, r = cfg.pre_periods, cfg.post_periods
    t_all = m + r
    rng = np.random.default_rng(cfg.seed)
    treated = np.r_[np.ones(n1, bool), np.zeros(n0, bool)]
    a = _contrast(m, r)
    out = {}
    for label, tau in (("null", 0.0), ("alt", cfg.effect)):
        z = rng.standard_normal((cfg.sims, cfg.units, t_all))
        e = np.empty_like(z)
        e[..., 0] = cfg.sd * z[..., 0]
        k = cfg.sd * np.sqrt(1 - cfg.rho ** 2)
        for t in range(1, t_all):
            e[..., t] = cfg.rho * e[..., t - 1] + k * z[..., t]
        delta = e @ a + tau * treated
        est = delta[:, treated].mean(axis=1) - delta[:, ~treated].mean(axis=1)
        se = twfe_cr1_se(delta, treated, t_all)
        # block bootstrap: resample units within each group
        b1 = delta[:, treated][np.arange(cfg.sims)[:, None, None], rng.integers(0, n1, (cfg.sims, cfg.boot, n1))]
        b0 = delta[:, ~treated][np.arange(cfg.sims)[:, None, None], rng.integers(0, n0, (cfg.sims, cfg.boot, n0))]
        bse = (b1.mean(axis=2) - b0.mean(axis=2)).std(axis=1, ddof=1)
        crit = {"cr1_normal": stats.norm.ppf(1 - cfg.alpha / 2), "cr1_t": stats.t.ppf(1 - cfg.alpha / 2, cfg.units - 1),
                "block_bootstrap": stats.norm.ppf(1 - cfg.alpha / 2)}
        ses = {"cr1_normal": se, "cr1_t": se, "block_bootstrap": bse}
        out[label] = (est, ses, crit, tau)
    rows = []
    for meth in METHODS:
        est0, ses0, crit, _ = out["null"]
        est1, ses1, _, tau = out["alt"]
        size = float(np.mean(np.abs(est0) > crit[meth] * ses0[meth]))
        pw = float(np.mean(np.abs(est1) > crit[meth] * ses1[meth]))
        cov = float(np.mean(np.abs(est1 - tau) <= crit[meth] * ses1[meth]))
        rows.append((meth, size, pw, cov, float(np.mean(ses1[meth]))))
    se_a = analytic_se(cfg)
    analytic = pd.DataFrame([("se", se_a), ("se_independent", analytic_se(cfg, 0.0)),
                             ("mde", mde(se_a, cfg.alpha, cfg.power)),
                             ("mde_independent", mde(analytic_se(cfg, 0.0), cfg.alpha, cfg.power)),
                             ("power", float(power_at(cfg.effect, se_a, cfg.alpha))),
                             ("power_independent", float(power_at(cfg.effect, analytic_se(cfg, 0.0), cfg.alpha)))],
                            columns=["quantity", "value"])
    sim = pd.DataFrame(rows, columns=["method", "size", "power", "coverage", "mean_se"])
    return DidPowerResult(analytic, sim, float(np.std(out["alt"][0], ddof=1)), n1, n0)
