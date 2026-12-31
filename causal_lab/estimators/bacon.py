"""
Goodman-Bacon (2021) decomposition of the two-way fixed effects DiD
coefficient under staggered adoption (course lecture 13).

With a balanced panel and a binary treatment that never switches off, the
TWFE coefficient on D equals a weighted average of every 2x2 DiD that can be
built from two timing groups (Goodman-Bacon 2021, Theorem 1):

    treated vs never treated   timing group k against the never-treated units,
                               over all periods;
    earlier vs later           k (treated first) against l (treated later),
                               before l is treated: a clean comparison;
    later vs earlier           l against k, after k is treated: k's outcomes,
                               already affected by its treatment, serve as
                               controls. This is the "forbidden comparison": if
                               k's effect changes over time, it biases the
                               estimate, and can even reverse its sign.

Units treated from the first period form a timing group like the others
(treated share 1): they only ever serve as already-treated controls.

The weights are those of Goodman-Bacon (2021), equations 10a-10c: the squared
share of the units in the 2x2, times the variance of group membership within
it, times the variance of treatment within it, divided by the variance of the
residualised treatment V^D. They are non-negative and sum to one, and the
weighted sum of the 2x2 estimates equals the TWFE coefficient exactly; the gap
is returned with every result (`identity_gap`) and tested.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from causal_lab.estimators.staggered_did import _wide
from causal_lab.utils.i18n import LocalizedError

KINDS = ("treated_vs_never", "earlier_vs_later", "later_vs_earlier")


@dataclass
class BaconResult:
    twfe: float                       # the TWFE coefficient, computed directly
    comparisons: pd.DataFrame         # kind, treated, control, estimate, weight
    by_kind: pd.DataFrame             # kind, weight, estimate (weighted mean within the kind)
    identity_gap: float               # |sum(weight * estimate) - twfe|
    n_units: int
    n_dropped: int


def _did(y: np.ndarray, treated: np.ndarray, control: np.ndarray, pre: np.ndarray, post: np.ndarray) -> float:
    """2x2 DiD of period means: the change from pre to post for the treated
    rows minus the change for the control rows."""
    def change(rows):
        return y[np.ix_(rows, post)].mean() - y[np.ix_(rows, pre)].mean()
    return float(change(treated) - change(control))


def _within(m: np.ndarray) -> np.ndarray:
    """Two-way within transformation of a balanced unit x period matrix."""
    return m - m.mean(axis=1, keepdims=True) - m.mean(axis=0, keepdims=True) + m.mean()


def comparison_specs(periods: np.ndarray, first: np.ndarray) -> tuple[list[tuple], float]:
    """Every 2x2 of Goodman-Bacon (2021) with its rows, windows and weight.

    Returns (specs, v_d): each spec is (kind, treated group, control group,
    treated rows, control rows, pre-period mask, post-period mask, weight).
    `bacon_decomposition` and `bacon_att.decompose` share these windows."""
    n_units = len(first)
    timings = sorted(g for g in set(first.tolist()) if np.isfinite(g))
    if not timings:
        raise LocalizedError("err.no_variation", column="D")
    d = (periods[None, :] >= first[:, None]).astype(float)        # absorbing: treated from `first` on
    v_d = float(np.mean(_within(d) ** 2))
    if v_d <= 0:
        raise LocalizedError("err.no_variation", column="D")
    groups = {g: np.flatnonzero(first == g) for g in timings}
    never = np.flatnonzero(~np.isfinite(first))
    share = {g: len(rows) / n_units for g, rows in groups.items()}
    dbar = {g: float(np.mean(periods >= g)) for g in timings}       # share of periods treated
    specs = []
    if len(never):
        n_u = len(never) / n_units
        for g in timings:
            if dbar[g] >= 1:
                continue                                           # treated throughout: no pre-period
            n_ku = share[g] / (share[g] + n_u)
            w = (share[g] + n_u) ** 2 * n_ku * (1 - n_ku) * dbar[g] * (1 - dbar[g]) / v_d
            specs.append(("treated_vs_never", g, np.inf, groups[g], never, periods < g, periods >= g, w))
    for i, k in enumerate(timings):
        for l in timings[i + 1:]:                                   # k treated before l
            n_kl = share[k] / (share[k] + share[l])
            base = (share[k] + share[l]) ** 2 * n_kl * (1 - n_kl)
            if dbar[k] < 1:                                        # k has a pre-period: k vs l, before l
                w = base * (1 - dbar[l]) ** 2 * ((dbar[k] - dbar[l]) / (1 - dbar[l])) \
                    * ((1 - dbar[k]) / (1 - dbar[l])) / v_d
                window = periods < l
                specs.append(("earlier_vs_later", k, l, groups[k], groups[l],
                              (periods < k) & window, (periods >= k) & window, w))
            w = base * dbar[k] ** 2 * (dbar[l] / dbar[k]) * ((dbar[k] - dbar[l]) / dbar[k]) / v_d
            window = periods >= k
            specs.append(("later_vs_earlier", l, k, groups[l], groups[k],
                          (periods < l) & window, (periods >= l) & window, w))
    return [s for s in specs if s[-1] > 0], v_d


def bacon_decomposition(df: pd.DataFrame, outcome_col: str = "Y", treatment_col: str = "D",
                        unit_col: str = "unit", time_col: str = "period") -> BaconResult:
    data = df[[unit_col, time_col, outcome_col, treatment_col]].dropna()
    y, periods, first, n_dropped = _wide(data, outcome_col, unit_col, time_col, treatment_col)
    n_units = y.shape[0]
    if not np.isfinite(first).any():
        raise LocalizedError("err.no_variation", column=treatment_col)
    d = (periods[None, :] >= first[:, None]).astype(float)
    dt = _within(d)
    if float(np.mean(dt ** 2)) <= 0:
        raise LocalizedError("err.no_variation", column=treatment_col)
    twfe = float(np.sum(dt * _within(y)) / np.sum(dt ** 2))
    specs, _ = comparison_specs(periods, first)
    rows = [(kind, t, c, _did(y, rt, rc, pre, post), w) for kind, t, c, rt, rc, pre, post, w in specs]

    comparisons = pd.DataFrame(rows, columns=["kind", "treated", "control", "estimate", "weight"])
    gap = abs(float((comparisons["weight"] * comparisons["estimate"]).sum()) - twfe)
    present = [k for k in KINDS if k in set(comparisons["kind"])]
    summed = (comparisons.assign(product=comparisons["weight"] * comparisons["estimate"])
              .groupby("kind")[["weight", "product"]].sum().reindex(present))
    by_kind = pd.DataFrame({"kind": present, "weight": summed["weight"].to_numpy(),
                            "estimate": (summed["product"] / summed["weight"]).to_numpy()})
    return BaconResult(twfe=twfe, comparisons=comparisons, by_kind=by_kind, identity_gap=gap,
                       n_units=n_units, n_dropped=n_dropped)
