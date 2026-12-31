"""
Robustness Engine (CAUSAL LAB spec, Section 21).

v0.1 implements a first, concrete subset of the full robustness
battery described in the spec:

    - alternative pre-treatment time windows
    - leave-one-unit-out (drop each treated unit and re-estimate)
    - alternative comparison-group definition (drop adjacent /
      potentially spilled-over control units)

Each check re-runs the actual DiD estimator on a modified sample and
reports the resulting ATT, so nothing here is approximated or
invented — it is the same estimator from estimators.did applied to
different, well-defined subsamples.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from causal_lab.estimators.did import estimate_did
from causal_lab.robustness_engine.neighbourhood import adjacent_control_ids
from causal_lab.utils.i18n import LocalizedError, Msg


@dataclass
class RobustnessRow:
    specification: Msg          # str() gives the English label
    att: float
    se: float
    n_obs: int
    note: Msg | str = ""
    # The DiD's own 95% interval (Student t, G - 1 df); NaN where the row is
    # not a single estimate (leave-one-out shows a range).
    ci_low: float = float("nan")
    ci_high: float = float("nan")


def run_robustness_battery(df: pd.DataFrame, treatment_period: int, *, ids_encode_neighbourhood: bool,
                            outcome_col: str = "Y", unit_col: str = "unit",
                            time_col: str = "period", treatment_col: str = "D",
                            treated_unit_col: str = "treated_unit") -> list[RobustnessRow]:
    """`ids_encode_neighbourhood` must be stated explicitly, as for the stress
    test: the adjacent-controls row is only added where it is True."""
    rows: list[RobustnessRow] = []

    # 1. Baseline specification.
    baseline = estimate_did(df, outcome_col, treatment_col, unit_col, time_col)
    rows.append(RobustnessRow(Msg("robustness.baseline"), baseline.att, baseline.se, baseline.n_obs,
                              ci_low=baseline.ci_low, ci_high=baseline.ci_high))

    # 2. Alternative time windows symmetric around the treatment date.
    for window in (3, 5):
        sub = df[(df[time_col] >= treatment_period - window)
                 & (df[time_col] < treatment_period + window)]
        if sub[time_col].nunique() < 2 or sub[treatment_col].nunique() < 2:
            continue
        res = estimate_did(sub, outcome_col, treatment_col, unit_col, time_col)
        rows.append(RobustnessRow(Msg("robustness.window", w=window), res.att, res.se, res.n_obs,
                                  ci_low=res.ci_low, ci_high=res.ci_high))

    # 3. Leave-one-treated-unit-out.
    treated_units = sorted(df.loc[df[treated_unit_col] == 1, unit_col].unique())
    loo_atts = []
    for u in treated_units[: min(10, len(treated_units))]:  # cap for performance
        sub = df[df[unit_col] != u]
        try:
            res = estimate_did(sub, outcome_col, treatment_col, unit_col, time_col)
            loo_atts.append(res.att)
        except LocalizedError:      # dropping this unit leaves no treatment variation
            continue
    if loo_atts:
        rows.append(RobustnessRow(
            Msg("robustness.loo"),
            att=sum(loo_atts) / len(loo_atts),
            se=float("nan"),  # a range of point estimates, not a sampling SE
            n_obs=len(loo_atts),
            note=Msg("robustness.loo_note", lo=min(loo_atts), hi=max(loo_atts), n=len(loo_atts)),
        ))

    # 4. Drop control units directly adjacent to a treated unit
    #    (a control-group definition robust to local spillovers).
    #    Only where unit ids encode a neighbourhood (the Virtual World).
    adjacent_controls = adjacent_control_ids(df, unit_col, treated_unit_col) if ids_encode_neighbourhood else set()
    if adjacent_controls:
        sub = df[~df[unit_col].isin(adjacent_controls)]
        res = estimate_did(sub, outcome_col, treatment_col, unit_col, time_col)
        rows.append(RobustnessRow(
            Msg("robustness.adjacent"), res.att, res.se, res.n_obs,
            note=Msg("robustness.adjacent_note", n=len(adjacent_controls)),
            ci_low=res.ci_low, ci_high=res.ci_high,
        ))

    return rows
