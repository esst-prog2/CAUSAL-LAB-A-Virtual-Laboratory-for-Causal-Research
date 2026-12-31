"""
Bracketing in difference-in-differences (course lecture 12; Ye, Keele,
Hasegawa & Small 2024).

When parallel trends with any single control group is doubtful, two control
groups a and b whose untreated trends lie on either side of the treated
group's give bounds. With
    tau(g) = E[dY | treated] - E[dY | G = g],    dY = mean post - mean pre,
the monotone (bracketing) trends assumption
    min{trend(a), trend(b)} <= trend(treated, untreated) <= max{trend(a), trend(b)}
gives min{tau(a), tau(b)} <= ATT <= max{tau(a), tau(b)}. Ye et al. motivate
the pair by a confounder the groups are exposed to in opposite directions
(here a common shock f_t: Y = alpha_i + lambda_g f_t + ATT D + e, so
tau(g) = ATT + (lambda_trt - lambda_g) (f_post - f_pre) and the bracket holds
whenever lambda_trt lies between lambda_a and lambda_b).

Inference: each tau(g) is a difference in means of unit-level changes with the
usual two-sample SE. The interval [min_g (tau_hat(g) - 1.96 se_g),
max_g (tau_hat(g) + 1.96 se_g)] covers the whole identified set with
probability at least 95% (each end fails with probability at most 2.5%); it
is conservative, and Ye et al. give a tighter procedure.

Pre-periods allow a check: for each pair of consecutive pre-treatment periods
the placebo DiDs against a and against b should have opposite signs (the
treated trend between the two). Passing it lends plausibility, not proof.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from causal_lab.estimators.common import Z_95
from causal_lab.utils.i18n import LocalizedError

GROUPS = ("treated", "a", "b")


def _changes(df: pd.DataFrame, pre: list, post: list) -> pd.DataFrame:
    wide = df.pivot_table(index=["unit", "group"], columns="period", values="Y").reset_index()
    wide["dY"] = wide[post].mean(axis=1) - wide[pre].mean(axis=1)
    return wide[["unit", "group", "dY"]]


def _did(changes: pd.DataFrame, g: str) -> tuple[float, float]:
    t = changes.loc[changes["group"] == "treated", "dY"]
    c = changes.loc[changes["group"] == g, "dY"]
    if len(t) < 2 or len(c) < 2:
        raise LocalizedError("err.bracket_groups")
    return float(t.mean() - c.mean()), float(np.sqrt(t.var(ddof=1) / len(t) + c.var(ddof=1) / len(c)))


@dataclass(frozen=True)
class BracketResult:
    estimates: pd.DataFrame      # control group, estimate, se, ci_low, ci_high
    bounds: tuple[float, float]
    ci: tuple[float, float]
    pre_checks: pd.DataFrame     # period, did_a, did_b, between


def bracketing(df: pd.DataFrame, treatment_period) -> BracketResult:
    """df: columns unit, group in {treated, a, b}, period, Y (a balanced panel)."""
    if not set(GROUPS) <= set(df["group"]):
        raise LocalizedError("err.bracket_groups")
    periods = sorted(df["period"].unique())
    pre = [p for p in periods if p < treatment_period]
    post = [p for p in periods if p >= treatment_period]
    if not pre or not post:
        raise LocalizedError("err.bracket_periods")
    ch = _changes(df, pre, post)
    rows = []
    for g in ("a", "b"):
        est, se = _did(ch, g)
        rows.append(dict(control=g, estimate=est, se=se, ci_low=est - Z_95 * se, ci_high=est + Z_95 * se))
    est = pd.DataFrame(rows)
    checks = []
    for p0, p1 in zip(pre[:-1], pre[1:]):
        c = _changes(df, [p0], [p1])
        da, db = _did(c, "a")[0], _did(c, "b")[0]
        checks.append(dict(period=p1, did_a=da, did_b=db, between=bool(da * db <= 0)))
    return BracketResult(est, (float(est["estimate"].min()), float(est["estimate"].max())),
                         (float(est["ci_low"].min()), float(est["ci_high"].max())), pd.DataFrame(checks))


# ---------------------------------------------------------------- world
@dataclass(frozen=True)
class BracketWorldConfig:
    units: int = 100              # per group
    periods: int = 6
    treatment_period: int = 4     # periods 0 .. periods - 1
    effect: float = 1.0
    exposure_treated: float = 0.3
    exposure_a: float = 1.0       # pro-cyclical control group
    exposure_b: float = -0.5      # counter-cyclical control group
    shock_sd: float = 1.0         # SD of the steps of the common shock
    seed: int = 42


def bracket_world(cfg: BracketWorldConfig) -> tuple[pd.DataFrame, dict]:
    if cfg.units < 2 or not 1 <= cfg.treatment_period < cfg.periods:
        raise LocalizedError("err.bracket_periods")
    rng = np.random.default_rng(cfg.seed)
    f = np.cumsum(rng.normal(0, cfg.shock_sd, cfg.periods))
    exposure = dict(treated=cfg.exposure_treated, a=cfg.exposure_a, b=cfg.exposure_b)
    rows = []
    for gi, g in enumerate(GROUPS):
        alpha = rng.normal(gi, 1, cfg.units)
        for p in range(cfg.periods):
            d = float(g == "treated" and p >= cfg.treatment_period)
            y = alpha + exposure[g] * f[p] + cfg.effect * d + rng.standard_normal(cfg.units)
            rows.append(pd.DataFrame({"unit": [f"{g}{i}" for i in range(cfg.units)], "group": g, "period": p, "Y": y}))
    df = pd.concat(rows, ignore_index=True)
    shift = f[cfg.treatment_period:].mean() - f[:cfg.treatment_period].mean()
    lo, hi = sorted((cfg.exposure_a, cfg.exposure_b))
    truth = dict(att=cfg.effect, shock_change=float(shift),
                 tau_a=cfg.effect + (cfg.exposure_treated - cfg.exposure_a) * shift,
                 tau_b=cfg.effect + (cfg.exposure_treated - cfg.exposure_b) * shift,
                 brackets=bool(lo <= cfg.exposure_treated <= hi))
    return df, truth
