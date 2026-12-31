"""
The intermediate outcome test of a mechanism (course lectures 20 and 24).

Common practice: estimate the effect of a randomized T on a binary mediator M,
gamma = E[M(1) - M(0)], and read gamma-hat = 0 as "M is not a mechanism". The
lecture shows why this can fail. Split the units by their mediator response:

    pi_up   = Pr[M(1) = 1, M(0) = 0]   T moves M up,
    pi_down = Pr[M(1) = 0, M(0) = 1]   T moves M down,

so gamma = pi_up - pi_down. With Y(t, m) and no T x M interaction, the true
average causal mediation effect is

    ACME = pi_up * E[Y(t,1) - Y(t,0) | up] - pi_down * E[Y(t,1) - Y(t,0) | down].

gamma = 0 does not make it zero: if pi_up = pi_down > 0 and M acts in opposite
directions in the two groups, the effects add up instead of cancelling.
The product formula ACME = gamma * beta, with beta the M -> Y effect, needs an
effect-homogeneity restriction: the same M -> Y effect for the units T moves up
and the units T moves down (then ACME = gamma * kappa); with beta measured by
randomizing M in everyone, kappa must also equal the average effect of the
units T does not move.

Simulated world: four mediator strata (up, down, always, never) with their own
M -> Y effects kappa_up, kappa_down, kappa_other; Y(t, m) = a + theta t +
kappa_s m + e. Two experiments of n units each: one randomizes T (gamma-hat and
the intermediate test), one randomizes M at T = 0 (beta-hat). Standard errors
are those of differences in means; the product's by the delta method with
independent samples.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from causal_lab.estimators.common import Z_95
from causal_lab.utils.i18n import LocalizedError

Z = Z_95


@dataclass(frozen=True)
class MediatorWorldConfig:
    n: int = 2000
    pi_up: float = 0.3
    pi_down: float = 0.3
    pi_always: float = 0.2
    kappa_up: float = 1.0
    kappa_down: float = -1.0
    kappa_other: float = 0.0
    theta: float = 0.5
    sd: float = 1.0
    seed: int = 0


SCENARIOS = {
    "cancel": {"pi_up": 0.3, "pi_down": 0.3, "kappa_up": 1.0, "kappa_down": -1.0, "kappa_other": 0.0},
    "homogeneous": {"pi_up": 0.4, "pi_down": 0.1, "kappa_up": 1.0, "kappa_down": 1.0, "kappa_other": 1.0},
    "compliers_differ": {"pi_up": 0.4, "pi_down": 0.0, "kappa_up": 2.0, "kappa_down": 0.0, "kappa_other": 0.5},
    "inactive": {"pi_up": 0.4, "pi_down": 0.1, "kappa_up": 0.0, "kappa_down": 0.0, "kappa_other": 0.0},
}


def _check(cfg: MediatorWorldConfig) -> None:
    shares = (cfg.pi_up, cfg.pi_down, cfg.pi_always)
    if cfg.n < 20 or min(shares) < 0 or sum(shares) > 1 + 1e-12 or cfg.sd < 0:
        raise LocalizedError("err.iot_config")


def truth(cfg: MediatorWorldConfig) -> dict:
    """gamma, the population M -> Y effect beta, the true ACME and the product."""
    _check(cfg)
    pi_other = 1 - cfg.pi_up - cfg.pi_down
    gamma = cfg.pi_up - cfg.pi_down
    beta = cfg.pi_up * cfg.kappa_up + cfg.pi_down * cfg.kappa_down + pi_other * cfg.kappa_other
    acme = cfg.pi_up * cfg.kappa_up - cfg.pi_down * cfg.kappa_down
    return {"gamma": gamma, "beta": beta, "acme": acme, "product": gamma * beta}


def _units(cfg: MediatorWorldConfig, rng: np.random.Generator):
    """Stratum (0 up, 1 down, 2 always, 3 never), unit effect a_i, noise."""
    p = np.array([cfg.pi_up, cfg.pi_down, cfg.pi_always, 1 - cfg.pi_up - cfg.pi_down - cfg.pi_always])
    s = rng.choice(4, size=cfg.n, p=np.clip(p, 0, None) / np.clip(p, 0, None).sum())
    m0 = np.isin(s, (1, 2)).astype(float)
    m1 = np.isin(s, (0, 2)).astype(float)
    kappa = np.array([cfg.kappa_up, cfg.kappa_down, cfg.kappa_other, cfg.kappa_other])[s]
    return m0, m1, kappa, rng.normal(0, 1, cfg.n) + rng.normal(0, cfg.sd, cfg.n)


def _diff(y: np.ndarray, z: np.ndarray) -> tuple[float, float]:
    a, b = y[z == 1], y[z == 0]
    return float(a.mean() - b.mean()), float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))


def experiments(cfg: MediatorWorldConfig) -> dict:
    """One draw of the two experiments: gamma-hat with its test, beta-hat, the product."""
    _check(cfg)
    rng = np.random.default_rng(cfg.seed)
    m0, m1, kappa, a = _units(cfg, rng)
    t = rng.permutation(np.arange(cfg.n) % 2)
    m = np.where(t == 1, m1, m0)
    gamma, se_g = _diff(m, t)
    total, se_t = _diff(a + cfg.theta * t + kappa * m, t)
    m0b, m1b, kappa_b, a_b = _units(cfg, rng)
    mz = rng.permutation(np.arange(cfg.n) % 2).astype(float)          # M randomized, T held at 0
    beta, se_b = _diff(a_b + kappa_b * mz, mz)
    product = gamma * beta
    se_p = float(np.sqrt(beta ** 2 * se_g ** 2 + gamma ** 2 * se_b ** 2))
    return {"gamma": gamma, "gamma_se": se_g, "gamma_p": float(2 * _norm_sf(abs(gamma) / se_g)) if se_g > 0 else np.nan,
            "beta": beta, "beta_se": se_b, "product": product, "product_se": se_p,
            "total": total, "total_se": se_t}


def _norm_sf(z: float) -> float:
    from scipy.stats import norm
    return float(norm.sf(z))


def study(cfg: MediatorWorldConfig, reps: int = 500) -> pd.DataFrame:
    """Per scenario: the truth, the rejection rate of the intermediate test
    (gamma = 0 at 5%), the mean product and the coverage of its interval for
    the true ACME."""
    rows = []
    for name, change in SCENARIOS.items():
        c = replace(cfg, **change)
        tr = truth(c)
        rej, prod, cover = [], [], []
        for r in range(reps):
            e = experiments(replace(c, seed=cfg.seed + 7919 * r + 1))
            rej.append(e["gamma_p"] < 0.05)
            prod.append(e["product"])
            cover.append(abs(e["product"] - tr["acme"]) <= Z * e["product_se"])
        rows.append({"scenario": name, "gamma": tr["gamma"], "acme": tr["acme"], "product_truth": tr["product"],
                     "reject_gamma": float(np.mean(rej)), "mean_product": float(np.mean(prod)),
                     "coverage": float(np.mean(cover))})
    return pd.DataFrame(rows)
