"""
Randomized Controlled Trial estimator.

Under random assignment the average treatment effect (ATE) is
identified by the difference in mean outcomes between treated and
control units. When baseline covariates are available, the
regression-adjusted estimator of Lin (2013),

    Y_i = a + tau * D_i + (X_i - mean(X))' b + D_i * (X_i - mean(X))' c + e_i,

keeps the same estimand and is never less precise asymptotically.
Both use HC2 heteroskedasticity-robust standard errors.

A balance table (standardized mean differences) checks whether the
randomization actually produced comparable groups.

Fisher's exact test of the sharp null H0: Y_i(1) = Y_i(0) for every unit.
Under it all potential outcomes are known (each unit's observed outcome is
both), so the statistic can be recomputed for every assignment the design
could have drawn: all C(N, N1) ways of choosing N1 treated units under
complete randomization (Imbens & Rubin 2015, ch. 5). The p-value is the share
of assignments whose statistic is at least as extreme as the one observed,
exact in finite samples. Two statistics: the difference in means, and the
difference in mean ranks, which Imbens & Rubin show is often more powerful
with outliers. Beyond MAX_EXACT assignments, FISHER_DRAWS random assignments
(seed 0) estimate the p-value, (1 + count) / (1 + draws). The sharp null is a
stronger statement than the weak null (ATE = 0) that the HC2 t-test checks:
rejecting the weak null rejects the sharp one, not the other way round. The
test assumes complete randomization with N1 fixed; it ignores the covariates.
"""
from __future__ import annotations

from itertools import combinations
from math import comb

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from causal_lab.estimators.common import (MethodResult, estimate_row, format_summary, normal_inference,
                               require_binary, standardized_difference)
from causal_lab.estimators.bounds import lee_bounds
from causal_lab.estimators.multiple_testing import family_table
from causal_lab.estimators.summary_index import summary_indices
from causal_lab.utils.i18n import LocalizedError, Msg

IMBALANCE_THRESHOLD = 0.1
MAX_EXACT = 200_000           # assignments enumerated exactly up to this count
FISHER_DRAWS = 10_000
FISHER_SEED = 0


def _assignment_sums(values: np.ndarray, n_treated: int, exact: bool, rng: np.random.Generator) -> np.ndarray:
    """Sum of `values` over the treated units, for every assignment (exact) or
    for FISHER_DRAWS random ones."""
    n = len(values)
    if exact:
        idx = np.fromiter((i for c in combinations(range(n), n_treated) for i in c), dtype=np.int64)
        return values[idx.reshape(-1, n_treated)].sum(axis=1)
    # A uniform random subset per row of keys. The rows are drawn in blocks (the generator
    # fills them in order, so they are the same numbers): the FISHER_DRAWS x n keys and
    # their argpartition took about 3.2 GB at 20,000 units.
    out = np.empty(FISHER_DRAWS)
    block = max(1, int(2e6 // max(1, n)))
    for start in range(0, FISHER_DRAWS, block):
        keys = rng.random((min(block, FISHER_DRAWS - start), n))
        chosen = np.argpartition(keys, n_treated - 1, axis=1)[:, :n_treated]
        out[start:start + len(keys)] = values[chosen].sum(axis=1)
    return out


def fisher_exact_test(y, d) -> dict:
    """Randomization test of the sharp null of no effect for any unit, by the
    difference in means and by the difference in mean ranks."""
    y, d = np.asarray(y, float), np.asarray(d, int)
    n, n1 = len(y), int(d.sum())
    n0 = n - n1
    n_assignments = comb(n, n1)
    exact = n_assignments <= MAX_EXACT
    out = dict(exact=exact, n_assignments=n_assignments, draws=None if exact else FISHER_DRAWS)
    for name, values in (("means", y), ("ranks", stats.rankdata(y))):
        total = values.sum()
        diff = lambda s: s / n1 - (total - s) / n0
        observed = float(diff(values[d == 1].sum()))
        sims = diff(_assignment_sums(values, n1, exact, np.random.default_rng(FISHER_SEED)))
        tol = 1e-12 * max(1.0, abs(observed))
        two = np.sum(np.abs(sims) >= abs(observed) - tol)
        one = np.sum(sims >= observed - tol) if observed >= 0 else np.sum(sims <= observed + tol)
        if exact:
            p_two, p_one = two / len(sims), one / len(sims)
        else:                         # the observed assignment counts as one draw
            p_two, p_one = (1 + two) / (1 + len(sims)), (1 + one) / (1 + len(sims))
        out[name] = dict(statistic=observed, p_value=float(p_two), p_one_sided=float(p_one))
    return out


def _ols_effect(y, design: pd.DataFrame) -> tuple[float, float]:
    fitted = sm.OLS(y, sm.add_constant(design, has_constant="add")).fit(cov_type="HC2")
    return float(fitted.params["D"]), float(fitted.bse["D"])


def estimate_rct(df: pd.DataFrame, outcome_col: str = "Y", treatment_col: str = "D",
                 covariate_cols: list[str] | None = None,
                 other_outcome_cols: list[str] | None = None) -> MethodResult:
    covariate_cols = list(covariate_cols or [])
    require_binary(df[treatment_col], treatment_col)
    # Missing outcomes (attrition): Lee (2009) bounds on the effect for the
    # always-observed, from every unit whose treatment is known.
    with_d = df[[outcome_col, treatment_col]].dropna(subset=[treatment_col])
    lee = None
    if with_d[outcome_col].isna().any():
        lee = lee_bounds(with_d[outcome_col].to_numpy(float), with_d[treatment_col].to_numpy(int))
    data = df[[outcome_col, treatment_col] + covariate_cols].dropna()
    y = data[outcome_col].astype(float)
    d = data[treatment_col].astype(int).rename("D")
    treated, control = data[d == 1], data[d == 0]
    if len(treated) < 1 or len(control) < 1:          # e.g. a covariate missing everywhere
        raise LocalizedError("err.rct_complete_arms", treated=len(treated), control=len(control),
                             rows=len(df), complete=len(data))

    diff_means, diff_se = _ols_effect(y, d.to_frame())

    balance_rows = []
    for c in covariate_cols:
        smd = standardized_difference(treated[c], control[c])
        balance_rows.append(dict(covariate=c, mean_treated=float(treated[c].mean()),
                                 mean_control=float(control[c].mean()), std_diff=smd,
                                 imbalanced=abs(smd) > IMBALANCE_THRESHOLD))
    balance = pd.DataFrame(balance_rows)

    n = len(data)
    rows = [estimate_row("ate", Msg("est.diff_means_hc2"), diff_means, diff_se, n=n)]
    warnings: list[str] = []
    if lee is not None:
        warnings.append(Msg("warn.rct_attrition", missing=lee["n_missing"], p1=lee["p1"], p0=lee["p0"]))
    if covariate_cols:
        x = data[covariate_cols]

        def lin(center) -> tuple[float, float]:
            """Lin's interacted regression with the covariates centred at `center`:
            the coefficient on D is the effect averaged over that covariate profile."""
            xc = x - center
            return _ols_effect(y, pd.concat([d, xc, xc.mul(d, axis=0).add_prefix("D_x_")], axis=1))

        estimate, se = lin(x.mean())
        ancova, ancova_se = _ols_effect(y, pd.concat([d, x], axis=1))
        att, att_se = lin(x[d == 1].mean())
        atc, atc_se = lin(x[d == 0].mean())
        rows += [estimate_row("ate", Msg("est.ancova_hc2"), ancova, ancova_se, n=n),
                 estimate_row("ate", Msg("est.lin_hc2"), estimate, se, n=n),
                 estimate_row("att", Msg("est.lin_hc2"), att, att_se, n=n),
                 estimate_row("atc", Msg("est.lin_hc2"), atc, atc_se, n=n)]
        imbalanced = balance.loc[balance["imbalanced"], "covariate"].tolist()
        if imbalanced:
            warnings.append(Msg("warn.rct_imbalance", covariates=", ".join(imbalanced),
                                threshold=IMBALANCE_THRESHOLD))
    else:
        estimate, se = diff_means, diff_se

    ci_low, ci_high, p_value = normal_inference(estimate, se)
    fisher = fisher_exact_test(y, d) if min(int((d == 1).sum()), int((d == 0).sum())) >= 1 else None
    if fisher is not None:
        rows += [estimate_row("sharp_null", Msg("est.fisher_means"), fisher["means"]["statistic"],
                              p_value=fisher["means"]["p_value"], n=n),
                 estimate_row("sharp_null", Msg("est.fisher_ranks"), fisher["ranks"]["statistic"],
                              p_value=fisher["ranks"]["p_value"], n=n)]
    result = MethodResult(
        method="Randomized Controlled Trial", key="rct",
        estimand=Msg("estimand.ate"),
        estimate=estimate, se=se, ci_low=ci_low, ci_high=ci_high, p_value=p_value,
        n_obs=len(data),
        details=dict(
            difference_in_means=diff_means, difference_in_means_se=diff_se,
            covariate_adjusted=bool(covariate_cols),
            n_treated=int((d == 1).sum()), n_control=int((d == 0).sum()),
            balance=balance, fisher=fisher, estimates=rows, lee=lee,
            sd_treated=float(treated[outcome_col].std(ddof=1)), sd_control=float(control[outcome_col].std(ddof=1)),
        ),
        warnings=warnings,
    )
    extra = [Msg("summary.rct.diff", value=diff_means, se=diff_se)]
    if covariate_cols:
        extra.append(Msg("summary.rct.lin", covariates=", ".join(covariate_cols)))
    if fisher is not None:
        extra.append(fisher_message(fisher))
    family = None
    if other_outcome_cols:
        names = [outcome_col] + list(other_outcome_cols)
        fam = df[names + [treatment_col]].dropna()
        family = family_table(fam[names].to_numpy(float), fam[treatment_col].to_numpy(int), names)
        result.details["multiple_testing"] = family
        try:
            result.details["summary_indices"] = summary_indices(fam, names, treatment_col)
        except (LocalizedError, np.linalg.LinAlgError):     # e.g. an anchor unrelated to D
            result.details["summary_indices"] = None
        extra.append(Msg("summary.rct.family", m=len(names), holm=sum(r["p_holm"] <= 0.05 for r in family),
                         rw=sum(r["p_romano_wolf"] <= 0.05 for r in family), bh=sum(r["p_bh"] <= 0.05 for r in family),
                         raw=sum(r["p_raw"] <= 0.05 for r in family)))
    if lee is not None:
        extra.append(Msg("summary.rct.lee", low=lee["low"], high=lee["high"], ci_low=lee["ci_low"],
                         ci_high=lee["ci_high"], missing=lee["n_missing"], q=lee["q"]))
    result.summary_text = format_summary(result, extra)
    return result


def fisher_message(fisher: dict) -> Msg:
    """The summary line of a Fisher test result."""
    common = dict(p=fisher["means"]["p_value"], p1=fisher["means"]["p_one_sided"], p_rank=fisher["ranks"]["p_value"])
    if fisher["exact"]:
        return Msg("summary.rct.fisher_exact", n=fisher["n_assignments"], **common)
    return Msg("summary.rct.fisher_draws", draws=fisher["draws"], **common)
