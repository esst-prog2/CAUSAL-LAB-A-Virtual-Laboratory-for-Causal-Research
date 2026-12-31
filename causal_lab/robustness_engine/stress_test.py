"""
"Break My Design" stress-test module (CAUSAL LAB spec, Section 19).

Runs a battery of diagnostic checks against a fitted DiD design on
actual (real or simulated) panel data, and produces a PASS / WARNING /
N/A verdict for each threat, plus a qualitative summary of the checks aimed
at the identifying assumption (`summary_of_checks`).

There is no overall score. The "Identification Strength" of earlier versions
(100 x passes / computable checks) was removed on 2026-11-07, because it did not
measure identification: spike/identification_score_check_results.md shows it at
91.7 where the DiD is biased by 21%, against 91.5 with no threat at all, and at
72.5 where the bias is 320% of the effect. It also counted serial correlation,
which clustering already handles, and effect heterogeneity, under which the DiD
still estimates an ATT. `identification_strength` remains only because the
calibration spikes and their stored results use it.

A check that cannot be computed on the data (too few periods or units,
no neighbourhood structure) returns N/A. N/A is shown as such: a lack of
evidence is not evidence of failure (user decision, hw6 review 3).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import sparse, stats

from causal_lab.estimators.did import (_nested_factor, nested_fe_factor, twfe_cluster_block, twfe_residuals,
                           two_way_within as _two_way_within)
from causal_lab.robustness_engine.neighbourhood import adjacent_control_ids
from causal_lab.utils.i18n import Msg

PASS, WARNING, NOT_APPLICABLE = "PASS", "WARNING", "N/A"
# What the checks say about the identifying assumption, taken together.
WARNING_RAISED, NO_WARNING, INSUFFICIENT = "warning", "no_warning", "insufficient"
# The checks aimed at the DiD's identifying assumption. Serial Correlation concerns
# the standard errors, and Heterogeneous Effects what a single ATT summarises.
IDENTIFYING_CHECKS = ("Parallel Trends", "Anticipation", "Spillovers")

# Failures of the regression itself on degenerate data (singular design,
# no residual degrees of freedom). The check is then not computable: N/A,
# with the error shown. Any other exception is a bug and is not hidden.
NUMERICAL_ERRORS = (ValueError, np.linalg.LinAlgError, ZeroDivisionError)

# Locale key suffix of each check's display name (check.<slug>).
CHECK_SLUGS = {
    "Parallel Trends": "parallel_trends", "Anticipation": "anticipation", "Spillovers": "spillovers",
    "Serial Correlation": "serial_correlation", "Heterogeneous Effects": "heterogeneous_effects",
}


@dataclass
class CheckResult:
    name: str
    verdict: str          # PASS, WARNING or NOT_APPLICABLE ("N/A")
    message: Msg          # translatable explanation; str(message) is English
    statistic: float | None = None
    p_value: float | None = None
    assessment: str | None = None   # plain-language verdict, e.g. "plausible"

    @property
    def slug(self) -> str:
        return CHECK_SLUGS[self.name]


def parallel_trends_assessment(p_value: float) -> str:
    """Plain-language parallel-trends verdict from the pre-trend p-value."""
    if p_value >= 0.10:
        return "plausible"
    if p_value >= 0.01:
        return "questionable"
    return "violated"


@dataclass
class StressTestReport:
    checks: list[CheckResult] = field(default_factory=list)
    summary: str = INSUFFICIENT                    # warning | no_warning | insufficient
    n_computable: int = 0


# Parallel Trends inference: wild cluster restricted bootstrap of the clustered
# Wald statistic (Cameron, Gelbach & Miller 2008; MacKinnon & Webb 2017), with
# Rademacher weights. The asymptotic F test of the q = 9 leads of a default
# Virtual World (100 units, 30 treated) warned on 18% of 1,000 clean worlds at
# the 10% level; this bootstrap on 11% (2026-10-25).
PT_BOOTSTRAP_DRAWS = 999
PT_BOOTSTRAP_SEED = 0
# Rademacher p-values are multiples of 1/2^G and at least 2/2^G (a draw and its
# opposite give the same statistic): with 4 units or fewer the test cannot
# reach the 10% level, so it is reported as N/A rather than as a PASS.
PT_MIN_UNITS = 5


def _wild_bootstrap_wald_p(y: np.ndarray, leads: np.ndarray, unit_codes: np.ndarray,
                           period_codes: np.ndarray) -> float:
    """p-value of H0: all lead coefficients are zero, in Y = unit FE + period FE
    + leads + e with unit-clustered variance, by the wild cluster restricted
    bootstrap. Any constant small-sample factor of the variance cancels."""
    n, n_units = len(y), int(unit_codes.max()) + 1
    rows = np.arange(n)
    unit_ind = sparse.csr_matrix((np.ones(n), (rows, unit_codes)), shape=(n, n_units))
    period_ind = sparse.csr_matrix((np.ones(n), (rows, period_codes)), shape=(n, int(period_codes.max()) + 1))
    x = _two_way_within(leads, unit_ind, period_ind)
    xtx = x.T @ x

    def wald(y_within: np.ndarray) -> np.ndarray:
        """Clustered Wald statistic for each column of y_within (n x m)."""
        t = x.T @ y_within                                         # q x m
        e = y_within - x @ np.linalg.solve(xtx, t)
        # Cluster scores x_i e_i summed by unit, every draw at once (G x m x q),
        # then meat = S'S per draw as a batched product.
        q, m = x.shape[1], e.shape[1]
        products = (e[:, :, None] * x[:, None, :]).reshape(len(e), m * q)
        scores = (unit_ind.T @ products).reshape(-1, m, q)
        meat = scores.transpose(1, 2, 0) @ scores.transpose(1, 0, 2)
        # W = b' V^-1 b with V = xtx^-1 meat xtx^-1 and b = xtx^-1 t, so W = t' meat^-1 t.
        return np.einsum("jm,mj->m", t, np.linalg.solve(meat, t.T[:, :, None])[:, :, 0])

    # Under H0 the fitted part is the fixed effects only; its residual is y_within.
    y_within = _two_way_within(y[:, None], unit_ind, period_ind)
    observed = float(wald(y_within)[0])
    exhaustive = 2 ** n_units <= PT_BOOTSTRAP_DRAWS + 1
    if exhaustive:      # every sign pattern: the exact bootstrap distribution
        signs = 1.0 - 2.0 * ((np.arange(2 ** n_units)[:, None] >> np.arange(n_units)) & 1)
    else:
        rng = np.random.default_rng(PT_BOOTSTRAP_SEED)
        signs = rng.choice([-1.0, 1.0], size=(PT_BOOTSTRAP_DRAWS, n_units))
    chunk = max(1, int(4e6 // (n * x.shape[1])))
    exceed = 0
    for start in range(0, len(signs), chunk):
        draws = y_within * signs[start:start + chunk].T[unit_codes]
        exceed += int(np.sum(wald(_two_way_within(draws, unit_ind, period_ind)) >= observed * (1 - 1e-9)))
    return exceed / len(signs) if exhaustive else (1 + exceed) / (len(signs) + 1)


def _check_parallel_trends(df: pd.DataFrame, outcome_col, unit_col, time_col,
                            treated_unit_col, treatment_period) -> CheckResult:
    pre = df[(df[time_col] < treatment_period) & df[outcome_col].notna()]
    if pre[time_col].nunique() < 2 or pre[treated_unit_col].nunique() < 2:
        return CheckResult("Parallel Trends", NOT_APPLICABLE, Msg("stress.pt.not_enough"))
    if pre[unit_col].nunique() < PT_MIN_UNITS:
        return CheckResult("Parallel Trends", NOT_APPLICABLE,
                           Msg("stress.pt.too_few_units", n=pre[unit_col].nunique(), minimum=PT_MIN_UNITS))
    # Treated-group x pre-period interactions, omitting the last
    # pre-treatment period as the reference (including every period
    # would be collinear with the unit fixed effects).
    pre_periods = sorted(pre[time_col].unique())
    treated = (pre[treated_unit_col] == 1).to_numpy()
    leads = np.column_stack([treated & (pre[time_col] == p).to_numpy() for p in pre_periods[:-1]]).astype(float)
    try:
        p_value = _wild_bootstrap_wald_p(pre[outcome_col].to_numpy(float), leads,
                                         pd.factorize(pre[unit_col])[0], pd.factorize(pre[time_col])[0])
        assessment = parallel_trends_assessment(p_value)
        if p_value < 0.10:
            return CheckResult("Parallel Trends", "WARNING", Msg(f"stress.pt.{assessment}", p=p_value),
                               p_value=p_value, assessment=assessment)
        return CheckResult("Parallel Trends", "PASS", Msg("stress.pt.plausible", p=p_value),
                           p_value=p_value, assessment=assessment)
    except NUMERICAL_ERRORS as exc:
        return CheckResult("Parallel Trends", NOT_APPLICABLE, Msg("stress.error", error=str(exc)))


def _check_serial_correlation(df: pd.DataFrame, outcome_col, unit_col, time_col,
                               treatment_col) -> CheckResult:
    # A first-order autocorrelation of fixed-effects residuals needs at
    # least three periods: with two, the within residuals of each unit are
    # exactly opposite, and the -1/(T-1) correction turns that into rho = 1.
    if df[time_col].nunique() < 3:
        return CheckResult("Serial Correlation", NOT_APPLICABLE, Msg("stress.serial.not_enough"))
    # Rows the regression cannot use are left out, as statsmodels would drop them.
    data = (df.dropna(subset=[outcome_col, treatment_col, unit_col, time_col])
            .sort_values([unit_col, time_col]).reset_index(drop=True))
    units, periods = data[unit_col], data[time_col]
    # Residuals of Y on D and unit and period dummies, by Frisch-Waugh-Lovell
    # (estimators.did.twfe_residuals) rather than a dense regression with one
    # dummy per unit: the same projection.
    try:
        resid = twfe_residuals(data[outcome_col].to_numpy(float), data[[treatment_col]].to_numpy(float),
                               pd.factorize(units)[0], pd.factorize(periods, sort=True)[0])
    except NUMERICAL_ERRORS as exc:
        return CheckResult("Serial Correlation", NOT_APPLICABLE, Msg("stress.error", error=str(exc)))

    # Durbin-Watson computed *within* units only: consecutive rows
    # belonging to different units must not be differenced.
    same_unit = units.values[1:] == units.values[:-1]
    diffs = np.diff(resid)[same_unit]
    dw = float(np.sum(diffs ** 2) / np.sum(resid ** 2))

    # Unit fixed effects mechanically induce a negative residual
    # autocorrelation: with serially uncorrelated errors, the within-demeaned
    # errors have correlation -1/(T-1) (Wooldridge 2010, ch. 10). Correct for
    # it before judging the first-order autocorrelation. (This is not the
    # Nickell (1981) bias, which concerns a lagged dependent variable.)
    n_periods = periods.nunique()
    rho = (1 - dw / 2) + 1 / max(1, n_periods - 1)
    if rho > 0.2:
        return CheckResult("Serial Correlation", "WARNING", Msg("stress.serial.warning", dw=dw, rho=rho),
                           statistic=dw)
    return CheckResult("Serial Correlation", "PASS", Msg("stress.serial.pass", dw=dw, rho=rho), statistic=dw)


def _check_anticipation(df: pd.DataFrame, outcome_col, unit_col, time_col,
                         treated_unit_col, treatment_period) -> CheckResult:
    lead_period, before_lead = treatment_period - 1, treatment_period - 2
    pre = df[df[time_col].isin([lead_period, before_lead])]
    if pre.empty or pre[time_col].nunique() < 2:
        return CheckResult("Anticipation", NOT_APPLICABLE, Msg("stress.anticipation.not_enough"))
    # First difference between the last two pre-treatment periods, per
    # unit: this removes unit fixed effects, so the test compares how
    # treated and control units *changed* just before treatment.
    wide = pre.pivot_table(index=unit_col, columns=time_col, values=outcome_col)
    groups = pre.groupby(unit_col)[treated_unit_col].max()
    fd = pd.DataFrame({"change": wide[lead_period] - wide[before_lead], "treated": groups}).dropna()
    if fd["treated"].nunique() < 2:
        return CheckResult("Anticipation", NOT_APPLICABLE, Msg("stress.anticipation.not_enough"))
    try:
        fitted = smf.ols("change ~ treated", data=fd).fit(cov_type="HC1")
        p_value = float(fitted.pvalues["treated"])
        if p_value < 0.10:
            return CheckResult("Anticipation", "WARNING", Msg("stress.anticipation.warning", p=p_value),
                               p_value=p_value)
        return CheckResult("Anticipation", "PASS", Msg("stress.anticipation.pass", p=p_value), p_value=p_value)
    except NUMERICAL_ERRORS as exc:
        return CheckResult("Anticipation", NOT_APPLICABLE, Msg("stress.error", error=str(exc)))


def _check_spillovers(df: pd.DataFrame, outcome_col, unit_col, time_col,
                      treated_unit_col, treatment_period, ids_encode_neighbourhood: bool) -> CheckResult:
    """Compare control units adjacent to a treated unit (unit id
    distance 1, the neighbourhood structure of the Virtual World) with
    the remaining controls, before vs. after treatment. Only meaningful
    when unit ids encode a neighbourhood; otherwise N/A."""
    if not ids_encode_neighbourhood:
        return CheckResult("Spillovers", NOT_APPLICABLE, Msg("stress.spillovers.no_neighbourhood"))
    if not pd.api.types.is_numeric_dtype(df[unit_col]):
        return CheckResult("Spillovers", NOT_APPLICABLE, Msg("stress.spillovers.non_numeric"))
    adjacent = adjacent_control_ids(df, unit_col, treated_unit_col)
    controls = df[df[treated_unit_col] == 0].copy()
    controls["adjacent"] = controls[unit_col].isin(adjacent).astype(int)
    n_adjacent = controls.loc[controls["adjacent"] == 1, unit_col].nunique()
    n_far = controls.loc[controls["adjacent"] == 0, unit_col].nunique()
    if n_adjacent < 2 or n_far < 2:
        return CheckResult("Spillovers", NOT_APPLICABLE, Msg("stress.spillovers.too_few"))

    controls["adj_post"] = controls["adjacent"] * (controls[time_col] >= treatment_period).astype(int)
    controls = controls.dropna(subset=[outcome_col])
    try:
        effect, se = _adjacent_effect(controls, outcome_col, unit_col, time_col)
        p_value = float(2 * stats.norm.sf(abs(effect / se)))
    except NUMERICAL_ERRORS as exc:
        return CheckResult("Spillovers", NOT_APPLICABLE, Msg("stress.error", error=str(exc)))
    if p_value < 0.10:
        return CheckResult("Spillovers", "WARNING",
                           Msg("stress.spillovers.warning", n=n_adjacent, effect=effect, p=p_value),
                           statistic=effect, p_value=p_value)
    return CheckResult("Spillovers", "PASS", Msg("stress.spillovers.pass", effect=effect, p=p_value),
                       statistic=effect, p_value=p_value)


def _adjacent_effect(controls: pd.DataFrame, outcome_col, unit_col, time_col) -> tuple[float, float]:
    """Coefficient on adj_post in Y ~ adj_post + unit + period dummies and its
    unit-clustered SE with the DiD's small-sample correction (unit dummies not
    counted in K), by Frisch-Waugh-Lovell as the DiD; statsmodels' dense fit
    when the design is collinear, so its pseudo-inverse solution is kept."""
    unit = pd.factorize(controls[unit_col])[0]
    coef, vcov, n, k, full_rank = twfe_cluster_block(
        controls[outcome_col].to_numpy(float), controls[["adj_post"]].to_numpy(float), unit,
        pd.factorize(controls[time_col], sort=True)[0], unit)
    if full_rank:
        return float(coef[0]), float(np.sqrt(vcov[0, 0])) * _nested_factor(controls, n, k, unit_col, unit_col)
    data = controls.copy()
    data[unit_col] = data[unit_col].astype("category")
    data[time_col] = data[time_col].astype("category")
    fitted = smf.ols(f"{outcome_col} ~ adj_post + C({unit_col}) + C({time_col})",
                     data=data).fit(cov_type="cluster", cov_kwds={"groups": data[unit_col]})
    return (float(fitted.params["adj_post"]),
            float(fitted.bse["adj_post"]) * nested_fe_factor(data, fitted, unit_col, unit_col))


def _check_heterogeneous_effects(df: pd.DataFrame, outcome_col, unit_col, time_col,
                                  treated_unit_col, treatment_period) -> CheckResult:
    """Compare the dispersion of unit-level pre/post changes among
    treated units with that among control units. Under a homogeneous
    effect both only reflect noise, so a significantly larger variance
    for treated units signals effect heterogeneity."""
    post = df[time_col] >= treatment_period
    pre_means = df[~post].groupby(unit_col)[outcome_col].mean()
    post_means = df[post].groupby(unit_col)[outcome_col].mean()
    changes = (post_means - pre_means).dropna()
    group = df.groupby(unit_col)[treated_unit_col].max().reindex(changes.index)
    treated_changes = changes[group == 1]
    control_changes = changes[group == 0]
    if len(treated_changes) < 3 or len(control_changes) < 3:
        return CheckResult("Heterogeneous Effects", NOT_APPLICABLE, Msg("stress.heterogeneity.too_few"))
    var_ratio = float(treated_changes.var() / control_changes.var())
    p_value = float(stats.f.sf(var_ratio, len(treated_changes) - 1, len(control_changes) - 1))
    if p_value < 0.10:
        return CheckResult("Heterogeneous Effects", "WARNING",
                           Msg("stress.heterogeneity.warning", ratio=var_ratio, p=p_value),
                           statistic=var_ratio, p_value=p_value)
    return CheckResult("Heterogeneous Effects", "PASS",
                       Msg("stress.heterogeneity.pass", ratio=var_ratio, p=p_value),
                       statistic=var_ratio, p_value=p_value)


def summary_of_checks(verdicts: list[str]) -> str:
    """From the verdicts of the checks aimed at the identifying assumption. "no_warning"
    is not evidence of validity: such checks can miss serious violations."""
    if WARNING in verdicts:
        return WARNING_RAISED
    return NO_WARNING if PASS in verdicts else INSUFFICIENT


def identification_strength(checks: list[CheckResult]) -> float | None:
    """Removed from the app (see the module docstring); kept for the calibration spikes.
    100 * PASS / (checks that are not N/A); None when every check is N/A."""
    computable = [c for c in checks if c.verdict != NOT_APPLICABLE]
    if not computable:
        return None
    return 100 * sum(c.verdict == PASS for c in computable) / len(computable)


def run_stress_test(df: pd.DataFrame, treatment_period: int, *, ids_encode_neighbourhood: bool,
                     outcome_col: str = "Y", unit_col: str = "unit", time_col: str = "period",
                     treatment_col: str = "D", treated_unit_col: str = "treated_unit") -> StressTestReport:
    """Run the five checks. `ids_encode_neighbourhood` must be stated
    explicitly: True only when consecutive unit ids are neighbours (the
    Virtual World); on uploaded or real data the Spillovers check is N/A."""
    checks = [
        _check_parallel_trends(df, outcome_col, unit_col, time_col, treated_unit_col, treatment_period),
        _check_anticipation(df, outcome_col, unit_col, time_col, treated_unit_col, treatment_period),
        _check_spillovers(df, outcome_col, unit_col, time_col, treated_unit_col, treatment_period,
                          ids_encode_neighbourhood),
        _check_serial_correlation(df, outcome_col, unit_col, time_col, treatment_col),
        _check_heterogeneous_effects(df, outcome_col, unit_col, time_col, treated_unit_col, treatment_period),
    ]
    n_computable = sum(c.verdict != NOT_APPLICABLE for c in checks)
    summary = summary_of_checks([c.verdict for c in checks if c.name in IDENTIFYING_CHECKS])
    return StressTestReport(checks=checks, summary=summary, n_computable=n_computable)
