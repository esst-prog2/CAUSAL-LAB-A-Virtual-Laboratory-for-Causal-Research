"""
What the TWFE coefficient is made of: Goodman-Bacon (2021), equation 15
(course lectures 13 and 24).

The Bacon decomposition (estimators/bacon.py) writes the TWFE coefficient as
a weighted average of 2x2 DiDs. Writing each unit's outcome as its untreated
outcome plus its treatment effect, Y = Y(0) + tau * D, splits every 2x2 into
three parts, and the weighted sum of each part gives Goodman-Bacon's

    beta_TWFE = VWATT + VWCT - DeltaATT

    VWATT     variance-weighted average treatment effect: the treated group's
              own effect in each 2x2, averaged over the post window (the
              treated group is untreated in every pre window);
    VWCT      variance-weighted common trends: each 2x2 DiD computed on Y(0)
              alone. It is zero when parallel trends hold exactly;
    DeltaATT  the change in the control group's effect between the windows
              of each later-vs-earlier 2x2. Already-treated controls carry
              their own effect; if it grows, the forbidden comparison
              subtracts the growth.

The identity is exact in any sample (the gap is returned and tested), but it
needs Y(0) for every unit and period: a simulation knows it, real data never
does. That is why this module sits next to a simulated staggered world.

Two lessons follow. With an effect that is constant over time, DeltaATT = 0
and TWFE = VWATT + VWCT, but VWATT still weights the cohorts by the variance
of their treatment, not by their size: it is not the ATT when effects differ
across cohorts. With an effect that grows after adoption, DeltaATT > 0 and
TWFE falls below VWATT; it can change sign.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from causal_lab.estimators.bacon import KINDS, _did, _within, comparison_specs
from causal_lab.estimators.staggered_did import _wide
from causal_lab.utils.i18n import LocalizedError

PARTS = ("vwatt", "vwct", "delta_att")


@dataclass
class BaconAttResult:
    twfe: float
    vwatt: float
    vwct: float
    delta_att: float
    att: float                        # sample ATT: mean effect over the treated cells
    by_kind: pd.DataFrame             # kind, weight, vwatt, vwct, delta_att (weighted sums)
    identity_gap: float               # |vwatt + vwct - delta_att - twfe|
    n_units: int


def _change(m: np.ndarray, rows: np.ndarray, pre: np.ndarray, post: np.ndarray) -> float:
    return float(m[np.ix_(rows, post)].mean() - m[np.ix_(rows, pre)].mean())


def decompose(df: pd.DataFrame, y0_col: str = "Y0", outcome_col: str = "Y", treatment_col: str = "D",
              unit_col: str = "unit", time_col: str = "period") -> BaconAttResult:
    """VWATT, VWCT and DeltaATT of a balanced staggered panel with a known Y(0)."""
    if y0_col not in df.columns:
        raise LocalizedError("err.batt_no_y0", column=y0_col)
    data = df[[unit_col, time_col, outcome_col, treatment_col, y0_col]].dropna()
    y, periods, first, _ = _wide(data, outcome_col, unit_col, time_col, treatment_col)
    y0_wide = data.pivot_table(index=unit_col, columns=time_col, values=y0_col)
    y_wide = data.pivot_table(index=unit_col, columns=time_col, values=outcome_col)
    y0 = y0_wide.loc[y_wide.index[y_wide.notna().all(axis=1)]].to_numpy(float)
    if y0.shape != y.shape or np.isnan(y0).any():
        raise LocalizedError("err.cs_unbalanced")
    if not np.isfinite(first).any():
        raise LocalizedError("err.no_variation", column=treatment_col)
    d = (periods[None, :] >= first[:, None]).astype(float)
    dt = _within(d)
    twfe = float(np.sum(dt * _within(y)) / np.sum(dt ** 2))
    tau = y - y0
    specs, _ = comparison_specs(periods, first)
    rows = []
    for kind, _t, _c, rt, rc, pre, post, w in specs:
        rows.append((kind, w, w * _change(tau, rt, pre, post), w * _did(y0, rt, rc, pre, post),
                     w * _change(tau, rc, pre, post)))
    parts = pd.DataFrame(rows, columns=["kind", "weight", *PARTS])
    by_kind = parts.groupby("kind")[["weight", *PARTS]].sum()
    by_kind = by_kind.reindex([k for k in KINDS if k in by_kind.index]).reset_index()
    vwatt, vwct, delta = (float(parts[p].sum()) for p in PARTS)
    att = float(tau[d == 1].mean())
    return BaconAttResult(twfe=twfe, vwatt=vwatt, vwct=vwct, delta_att=delta, att=att, by_kind=by_kind,
                          identity_gap=abs(vwatt + vwct - delta - twfe), n_units=y.shape[0])


@dataclass(frozen=True)
class StaggerWorldConfig:
    """A staggered panel: a never-treated group and two adoption cohorts.

    Y(0) = unit effect + period effect + trend_gap * t for the early cohort
    + noise; the effect of cohort g in period t >= g is
    effect_g + growth * (t - g), with effect_early = effect and
    effect_late = effect * late_ratio."""
    n_units: int = 90
    periods: int = 10
    early: int = 4
    late: int = 7
    effect: float = 1.0
    late_ratio: float = 1.0
    growth: float = 0.0
    trend_gap: float = 0.0
    noise: float = 0.5
    seed: int = 0


def stagger_world(config: StaggerWorldConfig) -> pd.DataFrame:
    if config.n_units < 6 or config.periods < 3 or not 1 < config.early < config.late < config.periods:
        raise LocalizedError("err.batt_config")
    rng = np.random.default_rng(config.seed)
    unit = np.arange(config.n_units)
    cohort = np.array([np.inf, config.early, config.late])[unit % 3]
    period = np.arange(1, config.periods + 1)
    u, t = np.meshgrid(unit, period, indexing="ij")
    g = cohort[u]
    y0 = (rng.normal(0, 1, config.n_units)[u] + 0.3 * t + config.trend_gap * t * (g == config.early)
          + rng.normal(0, config.noise, u.shape))
    treated = t >= g
    base = np.where(g == config.early, config.effect, config.effect * config.late_ratio)
    tau = np.where(treated, base + config.growth * (t - np.where(np.isfinite(g), g, 0)), 0.0)
    return pd.DataFrame({"unit": u.ravel(), "period": t.ravel(), "D": treated.ravel().astype(int),
                         "Y0": y0.ravel(), "Y": (y0 + tau).ravel()})


_NEUTRAL = {"late_ratio": 1.0, "growth": 0.0, "trend_gap": 0.0}
SCENARIOS = {
    "static": {},
    "heterogeneous": {"late_ratio": 3.0},
    "dynamic": {"growth": 0.5},
    "trend": {"trend_gap": 0.2},
}


def scenario_table(config: StaggerWorldConfig) -> pd.DataFrame:
    """The four textbook cases on the same draws: constant effects, effects
    that differ by cohort, effects that grow after adoption, and a parallel
    trends violation for the early cohort."""
    rows = []
    for name, change in SCENARIOS.items():
        fields = {k: v for k, v in config.__dict__.items()}
        fields.update(_NEUTRAL)
        fields.update(change)
        r = decompose(stagger_world(StaggerWorldConfig(**fields)))
        rows.append({"scenario": name, "twfe": r.twfe, "vwatt": r.vwatt, "vwct": r.vwct,
                     "delta_att": r.delta_att, "att": r.att, "gap": r.identity_gap})
    return pd.DataFrame(rows)
