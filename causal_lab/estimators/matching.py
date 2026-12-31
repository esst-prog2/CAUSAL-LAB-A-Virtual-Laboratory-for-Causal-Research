"""
Matching estimator of the average treatment effect on the treated
(ATT), under selection on observables: conditional on the covariates X,
treatment is as good as random.

1. Covariate matching (Abadie & Imbens 2006, 2011): each treated unit is
   matched, with replacement, to the control closest in Mahalanobis
   distance on X. The bias from inexact matches is removed with a
   regression of Y on X among the matched controls, weighted by how often
   each is used (as in R Matching and Stata nnmatch):

       Y0hat_i = Y_j(i) + mu0(X_i) - mu0(X_j(i))

   Standard error: the Abadie-Imbens variance for the ATT,

       V = 1/N1^2 * [ sum_treated (Y_i - Y0hat_i - tau)^2
                      + sum_controls K_i (K_i - 1) sigma2_i ],

   with K_i the number of times control i is used and sigma2_i
   estimated by matching each control to its nearest other control.
   Matching on the covariates themselves (a known metric) is the setting
   for which this variance is derived; matching on an *estimated*
   propensity score makes it conservative (Abadie & Imbens 2016). On 500
   Matching virtual worlds it gives 95.8% coverage for a nominal 95%.
   The bootstrap is not used: it is invalid for nearest-neighbour
   matching (Abadie & Imbens 2008).
2. The propensity score p(X) (logit) is still estimated, for the overlap
   diagnostic and for inverse probability weighting (Hajek weights
   p / (1 - p) on controls; bootstrap SE, valid for this smooth
   estimator).
3. Overlap weights (ATO), entropy balancing (ATT) and coarsened exact
   matching (ATT of the treated kept) complete the table (lecture 7; see
   estimators/weighting.py). The first two have bootstrap SEs that
   re-estimate the weights in each resample; CEM has the stratified
   variance.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.neighbors import NearestNeighbors
from statsmodels.tools.sm_exceptions import PerfectSeparationError

from causal_lab.estimators.common import (MethodResult, estimate_row, format_summary, normal_inference,
                               require_binary, require_non_redundant, standardized_difference)
from causal_lab.estimators.bounds import manski_bounds
from causal_lab.estimators.dml import aipw
from causal_lab.estimators.weighting import ato as overlap_ato, cem_att, cem_weights, entropy_att, overlap_weights
from causal_lab.utils.i18n import LocalizedError, Msg

N_BOOTSTRAP = 200


def _propensity(data: pd.DataFrame, treatment_col: str, covariate_cols: list[str]) -> np.ndarray:
    x = sm.add_constant(data[covariate_cols].astype(float), has_constant="add")
    fitted = sm.Logit(data[treatment_col].astype(int), x).fit(disp=0, maxiter=200)
    return np.clip(fitted.predict(x).to_numpy(), 1e-6, 1 - 1e-6)


def _ipw_att(y: np.ndarray, d: np.ndarray, ps: np.ndarray) -> float:
    w = ps / (1 - ps)
    return float(y[d == 1].mean() - np.sum(w[d == 0] * y[d == 0]) / np.sum(w[d == 0]))


def _ipw_ate(y: np.ndarray, d: np.ndarray, ps: np.ndarray) -> float:
    """Normalised (Hajek) inverse-probability weighting: 1/p on the treated,
    1/(1 - p) on the controls, each weighted mean taken separately."""
    w1, w0 = 1 / ps[d == 1], 1 / (1 - ps[d == 0])
    return float(np.sum(w1 * y[d == 1]) / np.sum(w1) - np.sum(w0 * y[d == 0]) / np.sum(w0))


def _regression_adjustment(y: np.ndarray, d: np.ndarray, x: np.ndarray, center: np.ndarray) -> tuple[float, float]:
    """OLS of Y on D, X - center and D x (X - center) (separate slopes by arm),
    HC2 SE: the coefficient on D is the effect averaged over the profile
    `center` (the sample mean: ATE; the treated mean: ATT)."""
    xc = x - center
    design = sm.add_constant(np.column_stack([d, xc, xc * d[:, None]]), has_constant="add")
    fit = sm.OLS(y, design).fit(cov_type="HC2")
    return float(fit.params[1]), float(fit.bse[1])


def _parametric_aipw(y: np.ndarray, d: np.ndarray, x: np.ndarray, ps: np.ndarray) -> dict:
    """AIPW for the ATE with the logit propensity and an OLS outcome model in
    each arm (no cross-fitting: the models are parametric). Same score as the
    cross-fitted AIPW of estimators/dml.py; SE from the pseudo-outcomes."""
    design = np.column_stack([np.ones(len(y)), x])
    mu = {}
    for arm in (0, 1):
        beta = np.linalg.lstsq(design[d == arm], y[d == arm], rcond=None)[0]
        mu[arm] = design @ beta
    return aipw(y, d.astype(float), mu[0], mu[1], ps, clip=0.0)


def kish_ess(weights: np.ndarray) -> float:
    """Kish (1965) effective sample size (sum w)^2 / sum w^2: the number of
    equally weighted observations that would give the same precision."""
    weights = np.asarray(weights, dtype=float)
    return float(weights.sum() ** 2 / np.sum(weights ** 2)) if np.any(weights > 0) else 0.0


def _mahalanobis_coordinates(x: np.ndarray) -> np.ndarray:
    """Coordinates in which Euclidean distance is the Mahalanobis distance."""
    cov = np.atleast_2d(np.cov(x, rowvar=False))
    cov += np.eye(len(cov)) * 1e-9 * np.trace(cov)      # guard against singular covariates
    return x @ np.linalg.cholesky(np.linalg.inv(cov))


TIE_TOLERANCE = 1e-5      # R Matching's distance.tolerance: matches this close are ties


def _impute(y, x, z, src, dst):
    """Nearest `dst` unit(s) of each `src` unit (Mahalanobis coordinates z,
    with replacement), and the bias-corrected imputation of its missing
    potential outcome. Ties within TIE_TOLERANCE share the match equally (as R
    Matching with ties = TRUE). The bias correction regresses Y on X among the
    `dst` units used, weighted by use (Abadie & Imbens 2011; R Matching, Stata
    nnmatch). Returns the imputations, K (weighted times each unit is used)
    and K' (sum of squared weights), both of length len(y)."""
    nn = NearestNeighbors(n_neighbors=min(len(dst), 10)).fit(z[dst])
    dist, idx = nn.kneighbors(z[src])
    k, kk = np.zeros(len(y)), np.zeros(len(y))
    y_match, x_match = np.empty(len(src)), np.empty((len(src), x.shape[1]))
    for i in range(len(src)):
        tied = dst[idx[i][dist[i] - dist[i, 0] <= TIE_TOLERANCE]]
        w = 1 / len(tied)
        k[tied] += w
        kk[tied] += w * w
        y_match[i], x_match[i] = y[tied].mean(), x[tied].mean(axis=0)
    used = np.flatnonzero(k > 0)
    root_w = np.sqrt(k[used])
    beta = np.linalg.lstsq(np.column_stack([np.ones(len(used)), x[used]]) * root_w[:, None],
                           y[used] * root_w, rcond=None)[0]
    mu = lambda rows_x: np.column_stack([np.ones(len(rows_x)), rows_x]) @ beta
    return y_match + mu(x[src]) - mu(x_match), k, kk


def _sigma2(y, z, group):
    """Abadie-Imbens conditional variance of each unit of `group`, from its
    nearest other unit of the same group (zero elsewhere)."""
    nn = NearestNeighbors(n_neighbors=2).fit(z[group])
    other = group[nn.kneighbors(z[group], return_distance=False)[:, 1]]
    out = np.zeros(len(y))
    out[group] = (y[group] - y[other]) ** 2 / 2
    return out


def estimate_matching(df: pd.DataFrame, outcome_col: str = "Y", treatment_col: str = "D",
                      covariate_cols: list[str] | None = None, seed: int = 0,
                      n_bootstrap: int | None = None) -> MethodResult:
    """`n_bootstrap` resamples for the IPW standard error (default N_BOOTSTRAP;
    0 skips it, as the Monte Carlo does: it only evaluates the matching ATT)."""
    covariate_cols = list(covariate_cols or [])
    if not covariate_cols:
        raise LocalizedError("err.needs_covariate", method=Msg("method.matching"))
    require_binary(df[treatment_col], treatment_col)
    data = df[[outcome_col, treatment_col] + covariate_cols].dropna().reset_index(drop=True)
    y = data[outcome_col].to_numpy(float)
    d = data[treatment_col].to_numpy(int)
    x = data[covariate_cols].to_numpy(float)
    if (d == 1).sum() < 1 or len(data) < 4:            # e.g. a covariate missing everywhere
        raise LocalizedError("err.rct_complete_arms", treated=int((d == 1).sum()), control=int((d == 0).sum()),
                             rows=len(df), complete=len(data))
    require_non_redundant(x, covariate_cols)

    t_idx, c_idx = np.flatnonzero(d == 1), np.flatnonzero(d == 0)
    if len(c_idx) < 2:
        raise LocalizedError("err.matching_two_controls")

    # 1-NN covariate matching (Mahalanobis), with replacement, in both directions:
    # treated to controls (ATT), controls to treated (ATC), both (ATE).
    z = _mahalanobis_coordinates(x)
    y0_t, k_used, kk_c = _impute(y, x, z, t_idx, c_idx)
    y1_c, k_treated, kk_t = _impute(y, x, z, c_idx, t_idx)
    sigma2 = _sigma2(y, z, c_idx) + _sigma2(y, z, t_idx)
    tau = np.empty(len(y))
    tau[t_idx], tau[c_idx] = y[t_idx] - y0_t, y1_c - y[c_idx]
    n1 = len(t_idx)
    att = float(tau[t_idx].mean())
    se = float(np.sqrt((np.sum((tau[t_idx] - att) ** 2) + np.sum(((k_used ** 2 - kk_c) * sigma2)[c_idx])) / n1 ** 2))
    atc = float(tau[c_idx].mean())
    atc_se = float(np.sqrt((np.sum((tau[c_idx] - atc) ** 2)
                            + np.sum(((k_treated ** 2 - kk_t) * sigma2)[t_idx])) / len(c_idx) ** 2))
    k_all, kk_all = k_used + k_treated, kk_c + kk_t
    ate = float(tau.mean())
    ate_se = float(np.sqrt((np.sum((tau - ate) ** 2) + np.sum((k_all ** 2 + 2 * k_all - kk_all) * sigma2)) / len(y) ** 2))

    # Propensity score: overlap diagnostic and IPW with bootstrap SE.
    ps = _propensity(data, treatment_col, covariate_cols)
    ipw, ipw_ate = _ipw_att(y, d, ps), _ipw_ate(y, d, ps)
    ato = overlap_ato(y, d, ps)
    ebal, ebal_w = entropy_att(y, d, x)
    cem = cem_att(y, d, x)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(N_BOOTSTRAP if n_bootstrap is None else n_bootstrap):
        idx = rng.integers(0, len(y), len(y))
        if d[idx].min() == d[idx].max():
            continue
        try:
            ps_b = _propensity(data.iloc[idx], treatment_col, covariate_cols)
            yb, db = y[idx], d[idx]
            boot.append((_ipw_att(yb, db, ps_b), _ipw_ate(yb, db, ps_b), overlap_ato(yb, db, ps_b),
                         entropy_att(yb, db, x[idx])[0]))
        except (PerfectSeparationError, np.linalg.LinAlgError):   # degenerate resample
            continue
    boot = np.array(boot, dtype=float).reshape(-1, 4)
    has_boot = len(boot) > 1

    def boot_se(col):
        values = boot[:, col][np.isfinite(boot[:, col])]
        return float(np.std(values, ddof=1)) if len(values) > 1 else float("nan")

    ipw_se, ipw_ate_se, ato_se, ebal_se = (boot_se(k) for k in range(4))
    se_or_none = lambda s: s if np.isfinite(s) else None
    ra_ate, ra_ate_se = _regression_adjustment(y, d, x, x.mean(axis=0))
    ra_att, ra_att_se = _regression_adjustment(y, d, x, x[t_idx].mean(axis=0))
    dr = _parametric_aipw(y, d, x, ps)
    n = len(y)
    naive = float(y[t_idx].mean() - y[c_idx].mean())
    rows = [estimate_row("att", Msg("est.nn_matching"), att, se, n=n),
            estimate_row("ate", Msg("est.nn_matching"), ate, ate_se, n=n),
            estimate_row("atc", Msg("est.nn_matching"), atc, atc_se, n=n),
            estimate_row("att", Msg("est.ipw_att"), ipw, ipw_se if has_boot else None, n=n),
            estimate_row("ate", Msg("est.ipw_ate"), ipw_ate, ipw_ate_se if has_boot else None, n=n),
            estimate_row("att", Msg("est.regression_adjustment"), ra_att, ra_att_se, n=n),
            estimate_row("ate", Msg("est.regression_adjustment"), ra_ate, ra_ate_se, n=n),
            estimate_row("ate", Msg("est.aipw_parametric"), dr["estimate"], dr["se"], n=n),
            estimate_row("ato", Msg("est.overlap_weights"), ato, se_or_none(ato_se), n=n)]
    if ebal_w is not None:
        rows.append(estimate_row("att", Msg("est.entropy_balancing"), ebal, se_or_none(ebal_se), n=n))
    if cem["n_treated_kept"]:
        rows.append(estimate_row("att_cem", Msg("est.cem"), cem["estimate"], se_or_none(cem["se"]),
                                 n=cem["n_treated_kept"] + cem["n_control_kept"]))
    rows.append(estimate_row("none", Msg("est.naive_difference"), naive, n=n))

    # Balance before / after matching. Both differences are divided by the same
    # standard deviation, that of the treated group (MatchIt's default for the
    # ATT; Stuart 2010): with the matched sample's own SD, a change in the
    # denominator could make the balance look better or worse than it is.
    # Before 2026-12-14 the pooled SD of each comparison was used.
    def smd(c, weights=None):
        """Treated minus control mean over the treated SD; after matching, the
        controls are weighted by the number of times they are used (ties share)."""
        values = data[c].to_numpy(float)
        sd_treated = float(np.std(values[t_idx], ddof=1)) if len(t_idx) > 1 else 0.0
        if weights is None:
            return standardized_difference(values[t_idx], values[c_idx], sd=sd_treated if sd_treated > 0 else None)
        sd = sd_treated if sd_treated > 0 else np.sqrt((np.var(values[t_idx], ddof=1) + np.var(values[c_idx], ddof=1)) / 2)
        diff = values[t_idx].mean() - np.average(values[c_idx], weights=weights)
        return float(diff / sd) if sd > 0 else 0.0

    def weighted_smd(c, w):
        """Weighted treated minus weighted control mean, over the treated SD."""
        values = data[c].to_numpy(float)
        if w is None or np.sum(w[t_idx]) <= 0 or np.sum(w[c_idx]) <= 0:
            return float("nan")
        sd = float(np.std(values[t_idx], ddof=1)) if len(t_idx) > 1 else 0.0
        diff = np.average(values[t_idx], weights=w[t_idx]) - np.average(values[c_idx], weights=w[c_idx])
        return float(diff / sd) if sd > 0 else 0.0

    w_overlap = overlap_weights(d, ps)
    w_ebal = None
    if ebal_w is not None:
        w_ebal = np.zeros(len(y))
        w_ebal[t_idx], w_ebal[c_idx] = 1.0, ebal_w
    w_cem = cem_weights(d, cem["strata"], cem["kept_strata"]) if cem["n_treated_kept"] else None
    balance = pd.DataFrame([dict(covariate=c, std_diff_before=smd(c), std_diff_after=smd(c, k_used[c_idx]),
                                 std_diff_overlap=weighted_smd(c, w_overlap),
                                 std_diff_entropy=weighted_smd(c, w_ebal), std_diff_cem=weighted_smd(c, w_cem))
                            for c in covariate_cols])

    warnings: list[Msg] = []
    outside = int(np.sum((ps[t_idx] > ps[c_idx].max()) | (ps[t_idx] < ps[c_idx].min())))
    if outside:
        warnings.append(Msg("warn.overlap", n=outside))
    if np.any(np.abs(balance["std_diff_after"]) > 0.1):
        warnings.append(Msg("warn.imbalance_after_matching"))

    ci_low, ci_high, p_value = normal_inference(att, se)
    result = MethodResult(
        method="Matching / Propensity Score", key="matching",
        estimand=Msg("estimand.att"),
        estimate=att, se=se, ci_low=ci_low, ci_high=ci_high, p_value=p_value,
        n_obs=len(data),
        details=dict(
            ipw_att=ipw, ipw_se=ipw_se, ipw_bootstrap_used=len(boot),
            naive_difference=naive, estimates=rows, manski=manski_bounds(y, d),
            ate=dict(estimate=ate, se=ate_se), atc=dict(estimate=atc, se=atc_se),
            ato=dict(estimate=ato, se=ato_se), entropy=dict(estimate=ebal, se=ebal_se, converged=ebal_w is not None),
            cem={k: v for k, v in cem.items() if k not in ("strata", "kept_strata")},
            n_treated=n1, n_control=len(c_idx), n_controls_used=int(np.sum(k_used > 0)),
            # How many controls the comparison effectively rests on: a few controls
            # matched many times, or a few with large IPW weights, mean a noisy ATT.
            ess_matched_controls=kish_ess(k_used), ess_ipw_controls=kish_ess(ps[c_idx] / (1 - ps[c_idx])),
            propensity=pd.DataFrame({"propensity": ps, "treated": d}),
            balance=balance,
            notes=Msg("note.matching_se"),
        ),
        warnings=warnings,
    )
    result.summary_text = format_summary(result, [
        Msg("summary.matching.ipw", att=ipw, se=ipw_se),
        Msg("summary.matching.naive", value=result.details["naive_difference"]),
        Msg("summary.matching.controls", n=result.details["n_controls_used"]),
        Msg("summary.matching.ess", matched=result.details["ess_matched_controls"],
            ipw=result.details["ess_ipw_controls"], n=result.details["n_control"]),
    ])
    return result
