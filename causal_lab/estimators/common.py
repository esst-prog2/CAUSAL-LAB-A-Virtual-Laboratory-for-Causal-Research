"""
Shared result type for the Causal Methods estimators (RCT, Matching,
IV, RDD, Synthetic Control, DML).

Every estimator returns a `MethodResult` so the Causal Methods page can
render any of them with the same metric row and warning list; anything
method-specific (balance tables, effect paths, sensitivity tables)
lives in `details`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from causal_lab.utils.i18n import LocalizedError, Msg

Z_95 = float(stats.norm.ppf(0.975))


@dataclass
class MethodResult:
    method: str
    estimand: Msg | str
    estimate: float
    se: float | None
    ci_low: float | None
    ci_high: float | None
    p_value: float | None
    n_obs: int
    details: dict = field(default_factory=dict)
    warnings: list[Msg] = field(default_factory=list)
    summary_text: str = ""
    key: str = ""                     # locale key suffix: method.<key>
    summary_lines: list[Msg] = field(default_factory=list)   # translatable summary


def normal_inference(estimate: float, se: float) -> tuple[float, float, float]:
    """95% normal-approximation CI and two-sided p-value."""
    if not np.isfinite(se) or se <= 0:
        return float("nan"), float("nan"), float("nan")
    z = estimate / se
    p_value = float(2 * stats.norm.sf(abs(z)))
    return estimate - Z_95 * se, estimate + Z_95 * se, p_value


def estimate_row(estimand: str, estimator: Msg, estimate: float, se: float | None = None,
                 ci_low: float | None = None, ci_high: float | None = None, p_value: float | None = None,
                 n: int | None = None) -> dict:
    """One line of a method's full estimation table (details["estimates"]).

    `estimand` is a short key (ate, att, atc, late, ...; locale tbl.estimand.*),
    `estimator` a translatable label. Without an interval, a normal 95% CI and
    p-value are computed from `se`; a row may also carry a p-value alone (a
    randomization test) or an interval alone (Anderson-Rubin)."""
    if se is not None and ci_low is None and np.isfinite(se) and se > 0:
        ci_low, ci_high, p_normal = normal_inference(estimate, se)
        p_value = p_normal if p_value is None else p_value
    f = lambda v: None if v is None else float(v)
    return dict(estimand=estimand, estimator=estimator, estimate=f(estimate), se=f(se), ci_low=f(ci_low),
                ci_high=f(ci_high), p_value=f(p_value), n=None if n is None else int(n))


def format_summary(result: MethodResult, extra_lines: list[Msg] | None = None) -> str:
    """Store the translatable summary lines on `result` and return their
    English text."""
    lines = [Msg("summary.headline", method=Msg(f"method.{result.key}"), estimand=result.estimand,
                 value=result.estimate)]
    if result.se is not None:
        lines.append(Msg("summary.inference", se=result.se, lo=result.ci_low, hi=result.ci_high,
                         p=result.p_value))
    elif result.p_value is not None:
        lines.append(Msg("summary.permutation_p", p=result.p_value))
    lines.append(Msg("summary.n", n=result.n_obs))
    lines.extend(extra_lines or [])
    result.summary_lines = lines
    return "\n".join(lines)


def require_binary(series, name: str) -> None:
    """Raise ValueError unless `series` is coded 0/1 with both values present."""
    values = set(np.unique(series.dropna()))
    if not values <= {0, 1} or len(values) < 2:
        raise LocalizedError("err.treatment_not_binary", column=name, values=sorted(values)[:10])


def redundant_columns(x: np.ndarray, names: list[str]) -> list[str]:
    """Columns that are constant or a linear combination of the earlier ones
    (with an intercept): a logit or a Mahalanobis metric on them is singular."""
    kept = np.ones((len(x), 1))
    redundant = []
    for j, name in enumerate(names):
        trial = np.column_stack([kept, x[:, j]])
        scale = np.abs(trial).max(axis=0)
        if np.linalg.matrix_rank(trial / np.where(scale > 0, scale, 1.0)) < trial.shape[1]:
            redundant.append(name)
        else:
            kept = trial
    return redundant


def require_non_redundant(x: np.ndarray, names: list[str]) -> None:
    redundant = redundant_columns(x, names)
    if redundant:
        raise LocalizedError("err.redundant_covariates", columns=", ".join(redundant))


def standardized_difference(x_treated, x_control, sd: float | None = None) -> float:
    """Standardized mean difference: by `sd` if given, else by the pooled
    standard deviation of the two groups."""
    if sd is None:
        sd = np.sqrt((np.var(x_treated, ddof=1) + np.var(x_control, ddof=1)) / 2)
    if not sd > 0:
        return 0.0
    return float((np.mean(x_treated) - np.mean(x_control)) / sd)
