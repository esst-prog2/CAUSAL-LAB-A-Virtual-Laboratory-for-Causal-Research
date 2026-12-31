"""
Two-way fixed effects Difference-in-Differences estimator (CAUSAL LAB
spec, Section 32):

    Y_it = alpha_i + gamma_t + beta * D_it + epsilon_it

`alpha_i` are unit fixed effects, `gamma_t` are period fixed effects,
`D_it` is the treatment indicator, and `beta` is the DiD estimate of
the average treatment effect on the treated (ATT).

Standard errors are clustered at the unit level by default, which is
the standard recommendation for panel DiD designs (Bertrand,
Duflo & Mullainathan, 2004).

Small-sample correction: CR1, G/(G-1) * (N-1)/(N-K). When the unit fixed
effects are nested in the clusters (always true when clustering by unit),
their dummies are not counted in K, as in Stata's xtreg, fe and reghdfe.
Counting them inflates the SE badly on short panels: with two periods,
N/K is close to 2 (hw6 review 3; on Card & Krueger, 1.91 instead of ~1.36).

Inference uses a Student t with G - 1 degrees of freedom, G being the number
of clusters, as Stata's xtreg, fe and R fixest do. With few clusters the normal
interval under-covers: on 500 worlds it covered 87.8% with 10 units, against
91.2% for this one. With few treated clusters neither is reliable (about 85%
with 4 treated units of 40), so the result then carries a warning.

Note: this canonical two-way fixed-effects specification can be biased under
staggered treatment timing combined with treatment effect heterogeneity (see
the diagnosis engine's warning). The heterogeneity-robust alternative is
estimators.staggered_did (Callaway & Sant'Anna 2021).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse, stats

from causal_lab.utils.i18n import LocalizedError, Msg

# Below these, clustered inference is unreliable; the result says so, and
# adds a wild cluster bootstrap p-value.
FEW_CLUSTERS = 30
FEW_CLUSTERS_PER_ARM = 10

# Wild cluster restricted (WCR) bootstrap of the clustered t statistic
# (Cameron, Gelbach & Miller 2008; MacKinnon & Webb 2017), with Webb's
# six-point weights: Rademacher weights give at most 2^G distinct draws, too
# few with a handful of clusters. Fixed seed, so the page shows the same p
# on every rerun.
WILD_DRAWS = 9999
WILD_SEED = 0
WEBB_WEIGHTS = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])


@dataclass
class DiDResult:
    att: float
    se: float
    t_stat: float
    p_value: float
    ci_low: float
    ci_high: float
    n_obs: int
    n_units: int
    n_periods: int
    formula: str
    summary_text: str
    n_clusters: int = 0
    warnings: list[Msg] = field(default_factory=list)
    wild_p: float | None = None        # WCR bootstrap p-value, computed when clusters are few
    wild_draws: int = 0


def estimate_did(df: pd.DataFrame, outcome_col: str = "Y", treatment_col: str = "D",
                  unit_col: str = "unit", time_col: str = "period",
                  cluster_col: str | None = None) -> DiDResult:
    """Estimate a two-way fixed-effects DiD model via OLS with unit and
    period dummies, using cluster-robust standard errors at the unit
    level (or `cluster_col` if provided)."""
    # Only complete rows: statsmodels would drop them from the model but not from the clusters.
    used = list(dict.fromkeys([outcome_col, treatment_col, unit_col, time_col, cluster_col or unit_col]))
    df = drop_singletons(df[used].dropna(), unit_col, time_col)
    if df[treatment_col].nunique() < 2:
        raise LocalizedError("err.did_no_variation", column=treatment_col)
    # A text or boolean treatment would enter the formula as a category and
    # the coefficient named `treatment_col` would not exist (hw6 review 5:
    # the estimate used to come back as NaN without any error).
    if df[treatment_col].dtype == bool:
        df = df.assign(**{treatment_col: df[treatment_col].astype(int)})
    if not pd.api.types.is_numeric_dtype(df[treatment_col]):
        raise LocalizedError("err.did_non_numeric", column=treatment_col)

    data = df.copy()
    data[unit_col] = data[unit_col].astype("category")
    data[time_col] = data[time_col].astype("category")

    formula = f"{outcome_col} ~ {treatment_col} + C({unit_col}) + C({time_col})"
    cluster_var = cluster_col or unit_col
    beta, cr1_se, n_obs, n_params = twfe_cluster(
        data[outcome_col].to_numpy(float), data[treatment_col].to_numpy(float),
        pd.factorize(data[unit_col])[0], pd.factorize(data[time_col], sort=True)[0],
        pd.factorize(data[cluster_var])[0])
    se = cr1_se * _nested_factor(data, n_obs, n_params, unit_col, cluster_var)
    n_clusters = int(data[cluster_var].nunique())
    dof = max(n_clusters - 1, 1)
    t_stat = beta / se
    p_value = 2 * stats.t.sf(abs(t_stat), dof)
    half_width = stats.t.ppf(0.975, dof) * se
    ci = (beta - half_width, beta + half_width)

    summary_text = (
        f"DiD estimate (ATT) = {beta:.4f}\n"
        f"Cluster-robust SE (by {cluster_var}) = {se:.4f}\n"
        f"t = {t_stat:.3f}, p = {p_value:.4f}\n"
        f"95% CI = [{ci[0]:.4f}, {ci[1]:.4f}]"
    )

    warnings = _warnings(data, treatment_col, unit_col, time_col, cluster_var, n_clusters)
    wild_p = None
    if any(w.key == "warn.did_few_clusters" for w in warnings):
        wild_p = wild_cluster_bootstrap_p(data[outcome_col].to_numpy(float), data[treatment_col].to_numpy(float),
                                          pd.factorize(data[unit_col])[0], pd.factorize(data[time_col])[0],
                                          pd.factorize(data[cluster_var])[0])
        wild_p = wild_p if np.isfinite(wild_p) else None
    return DiDResult(
        att=float(beta),
        se=float(se),
        t_stat=float(t_stat),
        p_value=float(p_value),
        ci_low=float(ci[0]),
        ci_high=float(ci[1]),
        n_obs=int(n_obs),
        n_units=data[unit_col].nunique(),
        n_periods=data[time_col].nunique(),
        formula=formula,
        summary_text=summary_text,
        n_clusters=n_clusters,
        warnings=warnings,
        wild_p=wild_p,
        wild_draws=WILD_DRAWS if wild_p is not None else 0,
    )


def two_way_within(m: np.ndarray, unit_ind, period_ind, tol: float = 1e-11,
                   max_iter: int = 10_000) -> np.ndarray:
    """Residuals of every column of `m` on unit and period dummies, by
    alternating projections (exact at convergence, unbalanced panels included;
    one pass for a balanced panel). The *_ind arguments are sparse indicator
    matrices (rows x groups)."""
    m = np.array(m, dtype=float)
    unit_n = np.asarray(unit_ind.sum(axis=0)).ravel()[:, None]
    period_n = np.asarray(period_ind.sum(axis=0)).ravel()[:, None]
    scale = 1.0 + float(np.abs(m).max(initial=0.0))
    for _ in range(max_iter):
        m -= unit_ind @ ((unit_ind.T @ m) / unit_n)
        m -= period_ind @ ((period_ind.T @ m) / period_n)
        if np.abs((unit_ind.T @ m) / unit_n).max(initial=0.0) < tol * scale:
            return m
    raise ValueError("fixed-effects projection did not converge")


def _indicators(codes: np.ndarray):
    n = len(codes)
    return sparse.csr_matrix((np.ones(n), (np.arange(n), codes)), shape=(n, int(codes.max()) + 1))


def wild_cluster_bootstrap_p(y: np.ndarray, d: np.ndarray, unit_codes: np.ndarray, period_codes: np.ndarray,
                             cluster_codes: np.ndarray, draws: int = WILD_DRAWS, seed: int = WILD_SEED,
                             weights: np.ndarray | None = None) -> float:
    """Two-sided p-value of H0: beta = 0 in Y = unit FE + period FE + beta D + e,
    by the wild cluster restricted bootstrap of the clustered t statistic.

    By Frisch-Waugh-Lovell, with M the projection off the fixed effects, the
    restricted residual is u = M y, and a draw y* = (fixed effects part) + u * w_g
    gives beta* = d'(u * w) / d'd and cluster scores s*_g = (C w)_g - beta* D_g,
    with d = M D, C[g, h] = sum_{i in g} d_i (M u_h)_i (u_h: u on cluster h, zero
    elsewhere) and D_g = sum_{i in g} d_i^2. So the G projections M u_h are done
    once and every draw costs a G x G product (the "fast" algorithm of
    Roodman, Nielsen, MacKinnon & Webb 2019). Constant small-sample factors of
    the variance cancel. `weights` (G x draws) replaces the random draws (tests)."""
    unit_ind, period_ind = _indicators(unit_codes), _indicators(period_codes)
    within = two_way_within(np.column_stack([d, y]), unit_ind, period_ind)
    dt, u = within[:, 0], within[:, 1]                # u: residual of the model without D
    dd = float(dt @ dt)
    n_clusters = int(cluster_codes.max()) + 1
    cluster_ind = _indicators(cluster_codes)

    beta = float(dt @ u) / dd
    scores = cluster_ind.T @ (dt * (u - beta * dt))
    if not dd > 0 or not np.sum(scores ** 2) > 0:
        return float("nan")        # e.g. two clusters: the clustered t statistic is not defined
    t_obs = beta * dd / np.sqrt(np.sum(scores ** 2))

    u_by_cluster = cluster_ind.multiply(u[:, None]).toarray()           # N x G
    m_u = two_way_within(u_by_cluster, unit_ind, period_ind)
    c = cluster_ind.T @ (dt[:, None] * m_u)                             # G x G
    d_g = cluster_ind.T @ (dt ** 2)
    a = cluster_ind.T @ (dt * u)                                        # beta* = a'w / dd
    if weights is None:
        weights = np.random.default_rng(seed).choice(WEBB_WEIGHTS, size=(n_clusters, draws))
    beta_star = (a @ weights) / dd
    s_star = c @ weights - d_g[:, None] * beta_star[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        t_star = beta_star * dd / np.sqrt(np.sum(s_star ** 2, axis=0))
    exceed = int(np.sum(np.nan_to_num(np.abs(t_star), nan=np.inf) >= abs(t_obs) * (1 - 1e-12)))
    return (1 + exceed) / (weights.shape[1] + 1)


def _warnings(data: pd.DataFrame, treatment_col, unit_col, time_col, cluster_var, n_clusters: int) -> list[Msg]:
    """What the coefficient and its interval cannot be trusted for on these data."""
    out = []
    treated_clusters = int((data.groupby(cluster_var, observed=True)[treatment_col].max() > 0).sum())
    if n_clusters < FEW_CLUSTERS or min(treated_clusters, n_clusters - treated_clusters) < FEW_CLUSTERS_PER_ARM:
        out.append(Msg("warn.did_few_clusters", clusters=n_clusters, treated=treated_clusters))
    d = data[treatment_col].astype(float)
    if not set(d.unique()) <= {0.0, 1.0}:
        out.append(Msg("warn.did_not_binary"))
        return out
    ordered = data.assign(_d=d).sort_values(time_col, kind="stable")
    switched_off = (ordered.groupby(unit_col, observed=True)["_d"].diff() < 0).groupby(
        ordered[unit_col], observed=True).any()
    if switched_off.any():
        out.append(Msg("warn.did_reversal", n=int(switched_off.sum())))
    return out


def drop_singletons(data: pd.DataFrame, unit_col: str, time_col: str) -> pd.DataFrame:
    """Drop the observations whose unit or period appears only once, repeatedly
    until none is left, as R fixest does by default (and Stata reghdfe). A
    singleton is fitted exactly by its own dummy: it changes no coefficient,
    but it would still count in N and among the clusters and make the clustered
    SE slightly too small. Balanced panels have none, so nothing changes there;
    on Card & Krueger, 26 stores observed once are dropped and the SE then
    equals fixest's (spike/did_fixest_check.py)."""
    while True:
        unit_n = data.groupby(unit_col, observed=True)[unit_col].transform("size")
        time_n = data.groupby(time_col, observed=True)[time_col].transform("size")
        keep = (unit_n > 1) & (time_n > 1)
        if keep.all():
            return data
        data = data[keep]


def twfe_cluster(y: np.ndarray, d: np.ndarray, unit: np.ndarray, time: np.ndarray,
                 cluster: np.ndarray) -> tuple[float, float, int, int]:
    """The one-regressor case of twfe_cluster_block: (beta, CR1 SE, N, K)."""
    coef, vcov, n, k, _ = twfe_cluster_block(y, d[:, None], unit, time, cluster)
    return float(coef[0]), float(np.sqrt(vcov[0, 0])), n, k


def twfe_cluster_block(y: np.ndarray, d: np.ndarray, unit: np.ndarray, time: np.ndarray,
                       cluster: np.ndarray) -> tuple[np.ndarray, np.ndarray, int, int, bool]:
    """Coefficients on the columns of d in OLS of y on d, unit and period
    dummies, and their CR1 cluster-robust covariance as statsmodels computes
    it (cov_type="cluster"),
    without the dense design: by Frisch-Waugh-Lovell, demeaning y, d and the
    period dummies within units leaves the coefficients on d and on the
    periods, the residuals and the d row of (X'X)^-1 X' of the full
    regression unchanged, so the sandwich is the same. Only the
    small-sample factor G / (G - 1) (N - 1) / (N - K) needs K, the rank of
    the full design: the U unit columns (intercept included) plus the rank
    of the demeaned (d, periods) block. Codes are 0-based integers; period 0
    is the reference. Returns the coefficients, their covariance, N, K and
    whether the demeaned (d, periods) block has full column rank
    (when it has not, the pseudo-inverse solution may differ from the full
    regression's, so callers that must match it fall back to that)."""
    n = len(y)
    n_units = int(unit.max()) + 1
    within = _unit_demeaner(unit)
    p = d.shape[1]
    x = _within_design(d, time, within)
    yt = within(y)
    xtx = x.T @ x
    xtx_inv = np.linalg.pinv(xtx)
    coef = xtx_inv @ (x.T @ yt)
    resid = yt - x @ coef
    rank = _column_rank(x, xtx)
    k = n_units + rank
    g = int(cluster.max()) + 1
    scores = np.zeros((g, x.shape[1]))
    np.add.at(scores, cluster, x * resid[:, None])
    v = xtx_inv @ (scores.T @ scores) @ xtx_inv
    correction = g / (g - 1) * (n - 1) / (n - k) if g > 1 and n > k else np.nan
    return coef[:p], v[:p, :p] * correction, n, k, rank == x.shape[1]


def _column_rank(x: np.ndarray, gram: np.ndarray) -> int:
    """np.linalg.matrix_rank(x), without its SVD of the tall n x k matrix when
    the answer is certain: if the smallest eigenvalue of gram = x'x exceeds
    1e-6 times the largest (computed to within about k eps times it), every
    singular value of x exceeds 1e-3 s_max, far above matrix_rank's threshold
    s_max max(n, k) eps, so x has full column rank. Otherwise matrix_rank."""
    if x.shape[1] == 0:
        return 0
    if well_conditioned(gram):
        return x.shape[1]
    return int(np.linalg.matrix_rank(x))


def well_conditioned(gram: np.ndarray) -> bool:
    """Whether the smallest eigenvalue of the Gram matrix x'x exceeds 1e-6
    times the largest, i.e. every singular value of x exceeds 1e-3 s_max:
    x has full column rank and least squares by the normal equations agrees
    with np.linalg.lstsq to rounding (relative error about cond(x)^2 eps)."""
    if gram.shape[0] == 0:
        return False
    eig = np.linalg.eigvalsh(gram)
    return bool(eig[-1] > 0 and eig[0] > 1e-6 * eig[-1])


def _unit_demeaner(unit: np.ndarray):
    """v minus its unit means, for a vector or each column of a matrix."""
    n_units = int(unit.max()) + 1
    counts = np.bincount(unit, minlength=n_units)

    def within(v: np.ndarray) -> np.ndarray:
        if v.ndim == 1:
            return v - (np.bincount(unit, weights=v, minlength=n_units) / counts)[unit]
        sums = np.zeros((n_units, v.shape[1]))
        np.add.at(sums, unit, v)
        return v - (sums / counts[:, None])[unit]
    return within


def _within_design(d: np.ndarray, time: np.ndarray, within) -> np.ndarray:
    """The columns of d and the period dummies (period 0 the reference), demeaned within units."""
    n, n_periods = len(time), int(time.max()) + 1
    periods = np.zeros((n, max(n_periods - 1, 0)))
    later = time > 0
    periods[np.flatnonzero(later), time[later] - 1] = 1.0
    return np.column_stack([within(d), within(periods)])


def twfe_residuals(y: np.ndarray, d: np.ndarray, unit: np.ndarray, time: np.ndarray) -> np.ndarray:
    """Residuals of OLS of y on the columns of d, unit and period dummies, by
    Frisch-Waugh-Lovell (see twfe_cluster_block). Residuals are the projection
    of y off the column space, so they are the full regression's even when
    the design is collinear."""
    within = _unit_demeaner(unit)
    x = _within_design(d, time, within)
    yt = within(y)
    return yt - x @ np.linalg.lstsq(x, yt, rcond=None)[0]


def nested_fe_factor(data: pd.DataFrame, fitted, unit_col: str, cluster_var: str) -> float:
    """Rescale statsmodels' CR1 SE so the unit dummies are not counted in K
    when every unit lies in a single cluster: sqrt((N - K) / (N - K + U - 1)).
    Also used by the stress-test regressions, so every unit-clustered fit in
    the app follows the same convention."""
    return _nested_factor(data, fitted.nobs, len(fitted.params), unit_col, cluster_var)


def _nested_factor(data: pd.DataFrame, n: float, k: int, unit_col: str, cluster_var: str) -> float:
    if data.groupby(unit_col, observed=True)[cluster_var].nunique().max() != 1:
        return 1.0
    n_unit_dummies = data[unit_col].nunique() - 1
    return float(np.sqrt((n - k) / (n - k + n_unit_dummies)))
