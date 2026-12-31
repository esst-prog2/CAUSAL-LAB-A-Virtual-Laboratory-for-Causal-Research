"""
Event-study (leads-and-lags) estimator (CAUSAL LAB spec, Section 14 —
"Dynamic analysis").

Estimates a separate treatment-effect coefficient for each period
relative to the treatment date:

    Y_it = alpha_i + gamma_t + sum_k (beta_k * 1[t - T0_i = k]) + eps_it

with one leave-out period (k = -1, the period right before
treatment) as the reference category. The pre-treatment coefficients
(k < -1) provide an informal, visual test of the parallel-trends
assumption: they should be statistically indistinguishable from zero
if the design is valid.

Standard errors follow the DiD's convention (estimators.did): clustered by unit,
unit dummies not counted in the small-sample factor, Student t with G - 1 degrees
of freedom. With two periods the one coefficient then has the DiD's exact SE.

With staggered adoption and effects that change over time, these coefficients
share the contamination of two-way fixed effects: use the event study of
estimators.staggered_did there.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from causal_lab.estimators.did import _nested_factor, drop_singletons, nested_fe_factor, twfe_cluster_block


@dataclass
class EventStudyResult:
    coefficients: pd.DataFrame   # columns: rel_period, estimate, se, ci_low, ci_high
    reference_period: int
    n_obs: int
    # Clustered covariance of the estimated coefficients (reference period excluded),
    # indexed by rel_period on both axes: the input of the sensitivity analysis
    # of estimators.honest_did.
    vcov: pd.DataFrame | None = None
    n_clusters: int = 0
    binned: bool = False         # some relative periods lay beyond the window and were lumped into its ends
    # Joint test that every pre-treatment coefficient (k < reference) is zero:
    # cluster-robust Wald statistic / q against F(q, G - 1), as Stata's `test`
    # after clustered regression. Not rejecting it does not show that trends are
    # parallel (low power, and a pretest changes the inference after it: Roth 2022).
    pretrend_f: float = float("nan")
    pretrend_df: tuple[int, int] = (0, 0)
    pretrend_p: float = float("nan")
    # Equivalence (course lecture 12; Hartman & Hidalgo 2018, Bilinski & Hatfield
    # 2026, Dette & Schumann 2024): the smallest bound c for which "every
    # pre-treatment coefficient lies within (-c, c)" is shown at the 5% level,
    # by the intersection-union test of two one-sided t-tests per coefficient:
    #     c* = max_k (|b_k| + t_{0.95, G-1} se_k).
    # The test reverses the null (H0: some |b_k| >= c), so a small c* is
    # evidence that pre-trends are small; it keeps its size and is conservative
    # next to Dette & Schumann's bootstrap test of the maximum.
    equivalence_bound: float = float("nan")


def equivalence_bound(estimates: np.ndarray, ses: np.ndarray, n_clusters: int, alpha: float = 0.05) -> float:
    """c* of the intersection-union equivalence test of the pre-trend
    coefficients, Student t with G - 1 degrees of freedom."""
    if len(estimates) == 0:
        return float("nan")
    q = stats.t.ppf(1 - alpha, max(n_clusters - 1, 1))
    return float(np.max(np.abs(estimates) + q * np.asarray(ses)))


def estimate_event_study(df: pd.DataFrame, outcome_col: str = "Y",
                          unit_col: str = "unit", time_col: str = "period",
                          treated_unit_col: str = "treated_unit",
                          adoption_period_col: str | None = None,
                          fixed_treatment_period: int | None = None,
                          reference_period: int = -1,
                          window: int = 6) -> EventStudyResult:
    """Estimate dynamic (leads/lags) treatment effects.

    Units not in the treated group act as the comparison group for
    all relative-period coefficients. For staggered adoption designs,
    `adoption_period_col` can supply a per-unit adoption period; otherwise
    `fixed_treatment_period` applies to every treated unit.
    """
    data = drop_singletons(df.dropna(subset=[outcome_col, unit_col, time_col]), unit_col, time_col).copy()

    if adoption_period_col and adoption_period_col in data.columns:
        adoption = data[adoption_period_col]
    elif fixed_treatment_period is not None:
        adoption = fixed_treatment_period
    else:
        # Infer adoption period as the first period where treated_now/D == 1
        treat_col = "treated_now" if "treated_now" in data.columns else "D"
        adoption_map = (
            data.loc[data[treat_col] == 1]
            .groupby(unit_col)[time_col].min()
        )
        adoption = data[unit_col].map(adoption_map)

    data["rel_period"] = np.where(
        data[treated_unit_col] == 1,
        data[time_col] - adoption,
        np.nan,
    )
    binned = bool(((data["rel_period"] < -window) | (data["rel_period"] > window)).any())
    data["rel_period"] = data["rel_period"].clip(lower=-window, upper=window)

    # Comparison units (never treated) share the reference category with
    # the treated units' omitted period k = reference_period. Giving them
    # their own "control" level would make that dummy collinear with the
    # unit fixed effects.
    data["rel_bucket"] = data["rel_period"].apply(
        lambda x: "ref" if pd.isna(x) else f"k{int(x):+d}"
    )
    data.loc[data["rel_bucket"] == f"k{reference_period:+d}", "rel_bucket"] = "ref"

    data[unit_col] = data[unit_col].astype("category")
    data[time_col] = data[time_col].astype("category")

    params, vcov, n_obs = _fit_buckets(data, outcome_col, unit_col, time_col)
    crit = float(stats.t.ppf(0.975, max(data[unit_col].nunique() - 1, 1)))
    order = sorted(params)
    rows = []
    for k in order:
        coef, se = params[k], float(np.sqrt(vcov.loc[k, k]))
        rows.append(dict(rel_period=k, estimate=coef, se=se, ci_low=coef - crit * se, ci_high=coef + crit * se))

    leads = [k for k in order if k < reference_period]
    n_clusters = int(data[unit_col].nunique())
    pretrend = joint_wald_f(np.array([params[k] for k in leads]), vcov.loc[leads, leads].to_numpy(),
                            n_clusters) if leads else (float("nan"), (0, 0), float("nan"))

    lead_rows = [r for r in rows if r["rel_period"] < reference_period]
    c_star = equivalence_bound(np.array([r["estimate"] for r in lead_rows]), np.array([r["se"] for r in lead_rows]),
                               n_clusters)
    rows.append(dict(rel_period=reference_period, estimate=0.0, se=0.0,
                      ci_low=0.0, ci_high=0.0))
    coef_df = pd.DataFrame(rows).sort_values("rel_period").reset_index(drop=True)

    return EventStudyResult(
        coefficients=coef_df,
        reference_period=reference_period,
        n_obs=n_obs,
        vcov=vcov,
        n_clusters=n_clusters,
        binned=binned,
        pretrend_f=pretrend[0], pretrend_df=pretrend[1], pretrend_p=pretrend[2],
        equivalence_bound=c_star,
    )


def _fit_buckets(data: pd.DataFrame, outcome_col: str, unit_col: str,
                 time_col: str) -> tuple[dict[int, float], pd.DataFrame, int]:
    """Coefficients on the relative-period dummies of the two-way fixed
    effects regression, and their unit-clustered covariance with the unit
    dummies left out of the small-sample factor. Computed by Frisch-Waugh-
    Lovell (estimators.did.twfe_cluster_block), which gives statsmodels'
    numbers without its dense design of one dummy per unit; when the dummies
    are collinear with the period effects, statsmodels' own fit is used so the
    pseudo-inverse solution stays the one it reports."""
    levels = sorted((b for b in data["rel_bucket"].unique() if b != "ref"), key=lambda b: int(b.replace("k", "")))
    ks = [int(b.replace("k", "")) for b in levels]
    dummies = (data["rel_bucket"].to_numpy()[:, None] == np.array(levels, dtype=object)[None, :]).astype(float)
    unit = pd.factorize(data[unit_col])[0]
    coef, vcov, n, k, full_rank = twfe_cluster_block(
        data[outcome_col].to_numpy(float), dummies, unit,
        pd.factorize(data[time_col], sort=True)[0], unit)
    if full_rank:
        factor = _nested_factor(data, n, k, unit_col, unit_col)
        v = pd.DataFrame(vcov * factor ** 2, index=ks, columns=ks)
        return dict(zip(ks, map(float, coef))), v, n

    formula = f"{outcome_col} ~ C(rel_bucket, Treatment('ref')) + C({unit_col}) + C({time_col})"
    fitted = smf.ols(formula, data=data).fit(cov_type="cluster", cov_kwds={"groups": data[unit_col]})
    factor = nested_fe_factor(data, fitted, unit_col, unit_col)
    names: dict[int, str] = {}
    for name in fitted.params.index:
        if "rel_bucket" not in name:
            continue
        try:
            names[int(name.split("[T.")[-1].rstrip("]").replace("k", ""))] = name
        except ValueError:
            continue
    order = sorted(names)
    v = fitted.cov_params().loc[[names[j] for j in order], [names[j] for j in order]] * factor ** 2
    v.index = v.columns = order
    return {j: float(fitted.params[names[j]]) for j in order}, v, int(fitted.nobs)


def joint_wald_f(b: np.ndarray, v: np.ndarray, n_clusters: int) -> tuple[float, tuple[int, int], float]:
    """(F, (q, G - 1), p) for H0: b = 0, with F = b' V^-1 b / q. A singular V
    (more leads than clusters can identify) uses its pseudo-inverse and the
    numerator degrees of freedom drop to its rank."""
    q = int(np.linalg.matrix_rank(v))
    if q == 0 or n_clusters < 2:
        return float("nan"), (0, 0), float("nan")
    f = float(b @ np.linalg.pinv(v) @ b) / q
    dof = (q, n_clusters - 1)
    return f, dof, float(stats.f.sf(f, *dof))
