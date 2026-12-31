"""
Selection into administrative data (course lecture 23; Knox, Lowe & Mummolo
2020).

Encounters between officers and civilians. D = 1 if the civilian belongs to
a minority, M = 1 if the officer stops them, Y = 1 if force is used. Police
records contain only stops (M = 1), and M is itself affected by D, so
comparing force across races within the records conditions on a
post-treatment variable (a collider with the officer's suspicion U).

Principal strata by (M(0), M(1)): always-stop (1, 1), never-stop (0, 0),
racial stops (0, 1); anti-white stops (1, 0) are ruled out (mediator
monotonicity). Mandatory reporting: Y(d, 0) = 0. D is as good as random
(here unconditionally). rho = Pr[M(0) = 0 | D = 1, M = 1] is the share of
recorded minority stops that would not have happened to a white civilian.

From these assumptions (the derivation is this module's, checked on the
simulated truth; to be compared with Knox et al.'s propositions):

* the recorded white stops are all always-stop encounters, so
  m0 = E[Y | D = 0, M = 1] = E[Y(0, 1) | always-stop];
* the recorded minority stops mix always-stop (share 1 - rho) and racial
  stops (rho), so the effect among recorded minority stops is
      ATT_M=1 = E[Y(1, M(1)) - Y(0, M(0)) | D = 1, M = 1] = m1 - (1 - rho) m0,
  point identified once rho is known; the naive m1 - m0 understates it by
  rho m0;
* the effect among recorded white stops, ATC_M=1 = E[Y(1, 1) | AS] - m0,
  needs E[Y(1, 1) | AS], which the records mix with racial stops. Relative
  non-severity (always-stop encounters at least as forceful as racial stops)
  gives E[Y(1, 1) | AS] between m1 and min(1, m1 / (1 - rho)), hence bounds
  on ATC_M=1 and on ATE_M=1 = pi1 ATT_M=1 + (1 - pi1) ATC_M=1, pi1 = Pr[D = 1 | M = 1].

rho is not in the records. It can come from outside (benchmark stop rates):
with the population of encounters, rho = 1 - Pr[M = 1 | D = 0] / Pr[M = 1 | D = 1].
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from causal_lab.estimators.common import Z_95
from causal_lab.utils.i18n import LocalizedError


@dataclass(frozen=True)
class AdminConfig:
    encounters: int = 100_000
    minority_share: float = 0.4
    stop_rate: float = 0.2              # Pr[M(0) = 1]: always-stop share
    racial_stop_rate: float = 0.1       # Pr[M(0) = 0, M(1) = 1]: racial-stop share
    force_as_white: float = 0.30        # Pr[force | always-stop, white]
    force_as_minority: float = 0.36     # Pr[force | always-stop, minority]
    force_racial: float = 0.12          # Pr[force | racial stop, minority]
    seed: int = 42


def _check(cfg: AdminConfig) -> None:
    probs = (cfg.minority_share, cfg.stop_rate, cfg.force_as_white, cfg.force_as_minority, cfg.force_racial)
    if cfg.encounters < 1000 or not all(0 < p < 1 for p in probs) or cfg.racial_stop_rate < 0 \
            or cfg.stop_rate + cfg.racial_stop_rate >= 1:
        raise LocalizedError("err.admin_design")


def _draw(cfg: AdminConfig, n: int, rng) -> pd.DataFrame:
    d = (rng.random(n) < cfg.minority_share).astype(float)
    u = rng.random(n)                                          # officer suspicion
    m0 = u > 1 - cfg.stop_rate
    m1 = u > 1 - cfg.stop_rate - cfg.racial_stop_rate
    v = rng.random(n)
    y_as0, y_as1 = v < cfg.force_as_white, v < cfg.force_as_minority   # same v: Y(1,1) >= Y(0,1) by unit
    y_rs1 = v < cfg.force_racial
    y0 = np.where(m0, y_as0, False)                            # Y(0, M(0))
    y1 = np.where(m0, y_as1, np.where(m1, y_rs1, False))       # Y(1, M(1))
    m = np.where(d == 1, m1, m0)
    y = np.where(d == 1, y1, y0)
    return pd.DataFrame({"d": d, "m": m.astype(float), "y": y.astype(float), "m0": m0, "m1": m1,
                         "y_0": y0.astype(float), "y_1": y1.astype(float)})


def admin_world(cfg: AdminConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The population of encounters (with potential outcomes) and the records (stops only: d, y)."""
    _check(cfg)
    pop = _draw(cfg, cfg.encounters, np.random.default_rng(cfg.seed))
    return pop, pop.loc[pop["m"] == 1, ["d", "y"]].reset_index(drop=True)


TRUTH_DRAWS = 4_000_000


def admin_truth(cfg: AdminConfig) -> dict:
    """rho and the effects among recorded stops, on 4 million encounters."""
    _check(cfg)
    # the draws of _draw, without its 4-million-row data frame (about 750 MB at its peak)
    rng = np.random.default_rng(12345)
    n = TRUTH_DRAWS
    treated = rng.random(n) < cfg.minority_share
    u = rng.random(n)
    m0 = u > 1 - cfg.stop_rate
    m1 = u > 1 - cfg.stop_rate - cfg.racial_stop_rate
    del u
    v = rng.random(n)
    eff = np.where(m0, v < cfg.force_as_minority, np.where(m1, v < cfg.force_racial, False)).astype(float) \
        - np.where(m0, v < cfg.force_as_white, False).astype(float)
    del v
    rec = np.where(treated, m1, m0)
    return dict(rho=cfg.racial_stop_rate / (cfg.stop_rate + cfg.racial_stop_rate),
                att=float(eff[rec & treated].mean()), atc=float(eff[rec & ~treated].mean()),
                ate=float(eff[rec].mean()))


def _mean_se(v: np.ndarray) -> tuple[float, float]:
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))


def admin_estimates(records: pd.DataFrame, rhos=(0.0, 0.1, 0.2, 0.33, 0.5)) -> tuple[dict, pd.DataFrame]:
    """Naive estimate and, for each assumed rho, ATT_M=1 (point) and bounds on ATC_M=1 and ATE_M=1."""
    if not {"d", "y"} <= set(records.columns):
        raise LocalizedError("err.admin_inputs")
    y1, y0 = records.loc[records["d"] == 1, "y"].to_numpy(float), records.loc[records["d"] == 0, "y"].to_numpy(float)
    if len(y1) < 10 or len(y0) < 10:
        raise LocalizedError("err.admin_inputs")
    m1, s1 = _mean_se(y1)
    m0, s0 = _mean_se(y0)
    pi1 = len(y1) / (len(y1) + len(y0))
    naive = dict(estimate=m1 - m0, se=float(np.hypot(s1, s0)), m1=m1, m0=m0, pi1=pi1)
    naive["ci_low"], naive["ci_high"] = naive["estimate"] - Z_95 * naive["se"], naive["estimate"] + Z_95 * naive["se"]
    rows = []
    for rho in rhos:
        if not 0 <= rho < 1:
            raise LocalizedError("err.admin_inputs")
        att = m1 - (1 - rho) * m0
        att_se = float(np.hypot(s1, (1 - rho) * s0))
        hi_as = min(1.0, m1 / (1 - rho))
        atc_lo, atc_hi = m1 - m0, hi_as - m0
        rows.append(dict(rho=rho, att=att, att_se=att_se, att_ci_low=att - Z_95 * att_se,
                         att_ci_high=att + Z_95 * att_se, atc_low=atc_lo, atc_high=atc_hi,
                         ate_low=pi1 * att + (1 - pi1) * atc_lo, ate_high=pi1 * att + (1 - pi1) * atc_hi))
    return naive, pd.DataFrame(rows)


def rho_from_benchmark(population: pd.DataFrame) -> float:
    """rho = 1 - Pr[M = 1 | D = 0] / Pr[M = 1 | D = 1], from data on all encounters (not in the records)."""
    p1, p0 = population.loc[population["d"] == 1, "m"].mean(), population.loc[population["d"] == 0, "m"].mean()
    return float(1 - p0 / p1) if p1 > 0 else float("nan")
