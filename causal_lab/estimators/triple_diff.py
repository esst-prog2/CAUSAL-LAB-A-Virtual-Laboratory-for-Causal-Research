"""
Triple differences (course lecture 12, slide 35).

A policy in some states S targets a subgroup G (say, girls) and not a subgroup
B (boys). Two difference-in-differences are possible, each with its own threat:

    across states, on G only:   DiD(G: S vs other states)
        biased if the treated states' outcomes drift for other reasons;
    within the treated states:  DiD(S: G vs B)
        biased if G's trend differs from B's for other reasons.

The triple difference subtracts the G-vs-B difference in trends of the
untreated states from that of the treated states:

    DDD = [DiD(G vs B) in S] - [DiD(G vs B) in the other states],

the coefficient on G x S x Post in the saturated regression

    Y = b0 + b1 G + b2 S + b3 G S + l0 Post + l1 G Post + l2 S Post + tau G S Post + e.

It requires that, without the policy, the G-vs-B trend difference is the same
in every state; a state-specific drift common to G and B, or a group-specific
trend common to all states, is removed.

Each unit (a state x subgroup cell or an individual) is reduced to its mean
outcome before and after the treatment date; with dY = post - pre, the DDD is
the coefficient on G x S in the OLS of dY on 1, G, S and G x S, which equals
tau above. Standard errors are clustered by state (the level of treatment
assignment), CR1, with a Student t with (number of states - 1) degrees of
freedom; the two simple DiDs are estimated the same way.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from causal_lab.estimators.common import estimate_row
from causal_lab.utils.i18n import LocalizedError, Msg


def _collapse(df: pd.DataFrame, treatment_period: int, outcome_col: str, unit_col: str, time_col: str,
              state_col: str, group_col: str, treated_state_col: str) -> pd.DataFrame:
    post = df[time_col] >= treatment_period
    g = df.groupby(unit_col)
    out = pd.DataFrame({"pre": df[~post].groupby(unit_col)[outcome_col].mean(),
                        "post": df[post].groupby(unit_col)[outcome_col].mean(),
                        "state": g[state_col].first(), "G": g[group_col].first().astype(int),
                        "S": g[treated_state_col].first().astype(int)}).dropna()
    out["dY"] = out["post"] - out["pre"]
    return out


def _clustered(y: np.ndarray, design: np.ndarray, clusters: np.ndarray, coef: int) -> tuple[float, float, float, float, float, int]:
    """OLS coefficient `coef`, its CR1 SE by cluster, t(G-1) interval and p."""
    fit = sm.OLS(y, design).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(clusters)[0]},
                                use_t=True)
    n_clusters = len(np.unique(clusters))
    est, se = float(fit.params[coef]), float(fit.bse[coef])
    q = stats.t.ppf(0.975, n_clusters - 1)
    p = float(2 * stats.t.sf(abs(est / se), n_clusters - 1))
    return est, se, est - q * se, est + q * se, p, n_clusters


def triple_difference(df: pd.DataFrame, treatment_period: int, outcome_col: str = "Y", unit_col: str = "unit",
                      time_col: str = "period", state_col: str = "state", group_col: str = "G",
                      treated_state_col: str = "S") -> dict:
    data = _collapse(df, treatment_period, outcome_col, unit_col, time_col, state_col, group_col, treated_state_col)
    cells = data.groupby(["G", "S"]).size()
    if len(cells) < 4:
        raise LocalizedError("err.ddd_cells")
    if data.loc[data["S"] == 1, "state"].nunique() < 2 or data.loc[data["S"] == 0, "state"].nunique() < 2:
        raise LocalizedError("err.ddd_states")
    dy, g, s, state = data["dY"].to_numpy(float), data["G"].to_numpy(int), data["S"].to_numpy(int), data["state"].to_numpy()
    ones = np.ones(len(dy))
    rows = []
    ddd = _clustered(dy, np.column_stack([ones, g, s, g * s]), state, 3)
    targeted = g == 1
    across = _clustered(dy[targeted], np.column_stack([ones[targeted], s[targeted]]), state[targeted], 1)
    inside = s == 1
    within = _clustered(dy[inside], np.column_stack([ones[inside], g[inside]]), state[inside], 1)
    for key, (est, se, lo, hi, p, _) in (("est.ddd_across_states", across), ("est.ddd_within_states", within),
                                          ("est.ddd", ddd)):
        rows.append(estimate_row("att", Msg(key), est, se, lo, hi, p, n=len(dy)))
    return dict(rows=rows, n_units=len(dy), n_states=ddd[5], collapsed=data)
