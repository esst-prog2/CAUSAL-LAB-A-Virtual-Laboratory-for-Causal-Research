"""
Statistical power and the minimum detectable effect of a randomized
experiment (course lectures 18 and 19).

Difference in means under complete randomization of N units, a share p
treated, outcome SDs sigma_1 (treated) and sigma_0 (control):

    Var = (sigma_1^2 / p + sigma_0^2 / (1 - p)) / N
    MDE = (z_{1 - alpha/2} + z_{power}) sqrt(Var)        (2.8 sqrt(Var) at 5%, 80%)
    N   = (z_{1 - alpha/2} + z_{power})^2 (sigma_1^2 / p + sigma_0^2 / (1 - p)) / MDE^2

Design levers, each a factor on the variance:
    covariates or blocks explaining a share R^2 of the outcome variance:  (1 - R^2)
    clusters of m units with intra-cluster correlation ICC:               1 + (m - 1) ICC
    compliance rate C (share of compliers): the ITT keeps its MDE, the LATE's
    MDE is the ITT's divided by C, so it needs 1 / C^2 times the units.

Neyman allocation: the p minimizing the variance is sigma_1 / (sigma_1 + sigma_0).
Power to detect an effect tau with standard error s (two-sided):
    Phi(|tau| / s - z_{1 - alpha/2}) + Phi(-|tau| / s - z_{1 - alpha/2}).

The minimally meaningful effect is a substantive choice, made before the data
(lecture 18, slide 13): power computed afterwards at the estimated effect says
nothing new about the study.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from causal_lab.utils.i18n import LocalizedError


def multiplier(alpha: float = 0.05, power: float = 0.8) -> float:
    """z_{1 - alpha/2} + z_{power}: 2.80 at 5% and 80%."""
    return float(stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power))


def design_factor(r2: float = 0.0, cluster_size: float = 1.0, icc: float = 0.0) -> float:
    if not 0 <= r2 < 1 or cluster_size < 1 or not 0 <= icc <= 1:
        raise LocalizedError("err.power_inputs")
    return (1 - r2) * (1 + (cluster_size - 1) * icc)


def _unit_variance(sd1: float, sd0: float, p: float) -> float:
    if not 0 < p < 1 or sd1 < 0 or sd0 < 0:
        raise LocalizedError("err.power_inputs")
    return sd1 ** 2 / p + sd0 ** 2 / (1 - p)


def mde(n: int, sd1: float, sd0: float, p: float = 0.5, alpha: float = 0.05, power: float = 0.8,
        r2: float = 0.0, cluster_size: float = 1.0, icc: float = 0.0, compliance: float = 1.0) -> float:
    """Minimum detectable effect of the LATE (the ITT when compliance = 1)."""
    if n <= 0 or not 0 < compliance <= 1:
        raise LocalizedError("err.power_inputs")
    se = np.sqrt(_unit_variance(sd1, sd0, p) * design_factor(r2, cluster_size, icc) / n)
    return float(multiplier(alpha, power) * se / compliance)


def sample_size(effect: float, sd1: float, sd0: float, p: float = 0.5, alpha: float = 0.05, power: float = 0.8,
                r2: float = 0.0, cluster_size: float = 1.0, icc: float = 0.0, compliance: float = 1.0) -> int:
    """Units needed to detect `effect` (rounded up)."""
    if effect == 0 or not 0 < compliance <= 1:
        raise LocalizedError("err.power_inputs")
    n = (multiplier(alpha, power) / (abs(effect) * compliance)) ** 2 * _unit_variance(sd1, sd0, p) \
        * design_factor(r2, cluster_size, icc)
    return int(np.ceil(n - 1e-9))


def neyman_allocation(sd1: float, sd0: float) -> float:
    return float(sd1 / (sd1 + sd0)) if sd1 + sd0 > 0 else 0.5


def power_of(effect: float, se: float, alpha: float = 0.05) -> float:
    z = stats.norm.ppf(1 - alpha / 2)
    return float(stats.norm.cdf(abs(effect) / se - z) + stats.norm.cdf(-abs(effect) / se - z))
