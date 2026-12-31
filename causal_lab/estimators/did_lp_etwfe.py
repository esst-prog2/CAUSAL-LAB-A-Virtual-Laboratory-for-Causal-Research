"""
Two more estimators for staggered adoption (course lecture 13, slides 19 and
22): the extended TWFE regression and local-projections DiD. Binary,
absorbing treatment on a balanced panel (the same data as
estimators/staggered_did.py).

Extended TWFE (Wooldridge 2025). Pooled OLS of
    Y_it = a_g(i) + l_t + sum_{g, t >= g} tau_gt 1{G_i = g} 1{t} + e_it
with cohort dummies a_g (the "two-way Mundlak" regression, which gives the same
tau_gt as unit fixed effects on a balanced panel), period dummies and one
dummy per treated cohort x period cell, never-treated and not-yet-treated
observations forming the reference. Without leads, the tau_gt equal the
cell means of the imputation estimator of Borusyak, Jaravel & Spiess (2024)
(checked by the tests). Aggregates weight the cells by cohort size; SEs are
clustered by unit (CR1) through the linear combination of coefficients.
Treated observations in a period with no untreated unit are dropped, as in
the imputation estimator.

LP-DiD (Dube, Girardi, Jorda & Taylor 2025). For each horizon h, the long
difference Y_i,t+h - Y_i,t-1 is regressed on the indicator of a unit newly
treated at t (D_it = 1, D_i,t-1 = 0) and period dummies, on the "clean"
sample of the newly treated and of the units still untreated at t + h
(for a pre-period horizon h <= -2, untreated at t). OLS gives a
variance-weighted average of the cohort effects with positive weights; the
reweighted version, which gives the controls of period t the weight
(newly treated at t) / (clean controls at t), weights every treated unit
equally and equals Callaway & Sant'Anna with not-yet-treated controls
(checked by the tests). SEs are clustered by unit (CR1). The pooled effect
averages the outcome over horizons 0..POOL (Dube et al.'s pooled LP-DiD).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse, stats

from causal_lab.estimators.did import _column_rank, well_conditioned
from causal_lab.estimators.staggered_did import _wide
from causal_lab.utils.i18n import LocalizedError

POOL = 4                       # pooled LP-DiD: horizons 0..POOL


def _cluster_cov(x: np.ndarray, e: np.ndarray, groups: np.ndarray, w: np.ndarray | None = None,
                 gram: np.ndarray | None = None) -> np.ndarray:
    """CR1 cluster-robust covariance of (weighted) OLS coefficients; x dense or
    scipy sparse. gram, if given, is x'x (unweighted, dense). The rank of x
    skips its SVD when x'x is well conditioned (estimators.did._column_rank),
    and the cluster scores are summed by one sparse product."""
    is_sparse = sparse.issparse(x)
    dense = (lambda m: m.toarray()) if is_sparse else (lambda m: m)
    unweighted = w is None
    w = np.ones(len(e)) if w is None else w
    xw = x.multiply(w[:, None]).tocsr() if is_sparse else x * w[:, None]
    if gram is None:
        gram = dense(x.T @ x)
    bread = np.linalg.pinv(gram if unweighted else dense(x.T @ xw))
    codes, inv = np.unique(groups, return_inverse=True)
    members = sparse.csr_matrix((np.ones(len(e)), (inv, np.arange(len(e)))), shape=(len(codes), len(e)))
    scores = dense(members @ (xw.multiply(e[:, None]).tocsr() if is_sparse else xw * e[:, None]))
    k = x.shape[1] if well_conditioned(gram) else _column_rank(dense(x), gram)
    g, n = len(codes), len(e)
    adj = g / (g - 1) * (n - 1) / (n - k)
    return adj * bread @ (scores.T @ scores) @ bread


def _long(df, outcome_col, unit_col, time_col, treatment_col):
    data = df[[unit_col, time_col, outcome_col, treatment_col]].dropna()
    y, periods, first, _ = _wide(data, outcome_col, unit_col, time_col, treatment_col)
    if not np.isfinite(first).any():
        raise LocalizedError("err.no_variation", column=treatment_col)
    return y, periods, first


@dataclass(frozen=True)
class StaggeredExtraResult:
    att: float
    se: float
    ci_low: float
    ci_high: float
    p_value: float
    event_study: pd.DataFrame      # rel_period, estimate, se, ci_low, ci_high
    n_units: int


def _row(est, se, n_clusters):
    crit = stats.t.ppf(0.975, n_clusters - 1)
    p = float(2 * stats.t.sf(abs(est / se), n_clusters - 1)) if se > 0 else float("nan")
    return est, se, est - crit * se, est + crit * se, p


# ---------------------------------------------------------------- ETWFE
def _etwfe_fit(df, outcome_col, treatment_col, unit_col, time_col):
    """The saturated regression: cells (cohort, period), their coefficients tau, CR1 covariance, cohort sizes, n."""
    y, periods, first = _long(df, outcome_col, unit_col, time_col, treatment_col)
    n, t_count = y.shape
    keep_unit = ~(first == periods[0])                          # always-treated units carry no information
    y, first = y[keep_unit], first[keep_unit]
    n = len(first)
    unit = np.repeat(np.arange(n), t_count)
    per = np.tile(periods, n)
    g = np.repeat(first, t_count)
    yy = y.ravel()
    treated = per >= g
    untreated_in = pd.Series(~treated).groupby(per).transform("sum").to_numpy() > 0
    keep = ~treated | untreated_in
    unit, per, g, yy, treated = unit[keep], per[keep], g[keep], yy[keep], treated[keep]
    cohorts = sorted(set(first[np.isfinite(first)]))
    cells = sorted({(gg, tt) for gg, tt in zip(g[treated], per[treated])})
    # The design as a sparse matrix of its dummies, in the column order
    # intercept, cohorts, periods but the first, (cohort, period) cells: on the
    # largest world the dense one was 120,000 x 490 and its copies took about
    # 1.9 GB. Every row has the intercept and at most one dummy of each kind.
    n_rows = len(yy)
    cohort_col = {c: 1 + i for i, c in enumerate(cohorts)}
    period_col = {p: 1 + len(cohorts) + i for i, p in enumerate(periods[1:])}
    cells_idx = 1 + len(cohorts) + len(periods) - 1
    cell_col = {cell: cells_idx + i for i, cell in enumerate(cells)}
    entries = [(np.arange(n_rows), np.zeros(n_rows, dtype=int))]
    for col_of, keys in ((cohort_col, g), (period_col, per)):
        hit = np.array([key in col_of for key in keys], dtype=bool)
        entries.append((np.flatnonzero(hit), np.array([col_of[key] for key in keys[hit]], dtype=int)))
    on = np.flatnonzero(treated)
    entries.append((on, np.array([cell_col[(gg, tt)] for gg, tt in zip(g[on], per[on])], dtype=int)))
    r_idx, c_idx = (np.concatenate(parts) for parts in zip(*entries))
    x = sparse.csr_matrix((np.ones(len(r_idx)), (r_idx, c_idx)), shape=(n_rows, cells_idx + len(cells)))
    # Least squares by the normal equations when x'x is well conditioned (the
    # same coefficients as lstsq to rounding, without the SVD of this large
    # dummy design); lstsq's minimum-norm solution on the dense design otherwise.
    gram = (x.T @ x).toarray()
    if well_conditioned(gram):
        beta = np.linalg.solve(gram, x.T @ yy)
    else:
        beta, *_ = np.linalg.lstsq(x.toarray(), yy, rcond=None)
    e = yy - x @ beta
    v = _cluster_cov(x, e, unit, gram=gram)
    sizes = pd.Series(first).value_counts()
    return cells, beta[cells_idx:], v[cells_idx:, cells_idx:], sizes, n


def etwfe(df: pd.DataFrame, outcome_col: str = "Y", treatment_col: str = "D", unit_col: str = "unit",
          time_col: str = "period") -> StaggeredExtraResult:
    cells, tau, vt, sizes, n = _etwfe_fit(df, outcome_col, treatment_col, unit_col, time_col)
    wts = np.array([sizes[c] for c, _ in cells], float)

    def combine(mask):
        a = np.where(mask, wts, 0.0)
        a = a / a.sum()
        return float(a @ tau), float(np.sqrt(max(a @ vt @ a, 0.0)))

    att, se = combine(np.ones(len(cells), bool))
    rel = np.array([p - c for c, p in cells])
    rows = []
    for r in sorted(set(rel)):
        est, s = combine(rel == r)
        rows.append((int(r), *_row(est, s, n)[:1], s, *_row(est, s, n)[2:4]))
    es = pd.DataFrame(rows, columns=["rel_period", "estimate", "se", "ci_low", "ci_high"])
    return StaggeredExtraResult(*_row(att, se, n), es, n)


# ---------------------------------------------------------------- cohort homogeneity (Lal)
@dataclass(frozen=True)
class HomogeneityResult:
    f: float
    df: tuple[int, int]
    p_value: float
    cells: pd.DataFrame            # cohort, rel_period, estimate, se, common (cohort-size-weighted mean at that horizon)
    n_units: int


def cohort_homogeneity_test(df: pd.DataFrame, outcome_col: str = "Y", treatment_col: str = "D",
                            unit_col: str = "unit", time_col: str = "period") -> HomogeneityResult:
    """F-test that the post-treatment effects are the same for every cohort at each horizon (course lecture 13).

    The saturated regression above estimates one effect per cohort x period cell, tau_gt; writing
    tau_g,g+s = delta_s + gamma_gs, homogeneity across cohorts is gamma_gs = 0 for all g, s: at each horizon s
    reached by at least two cohorts, the differences between each cohort's tau and the first cohort's are zero.
    Wald F with the unit-clustered (CR1) covariance, (q, G - 1) degrees of freedom. A rejection means the TWFE
    weights can mix cohorts with different effects; not rejecting does not prove homogeneity (power).
    Post-treatment horizons only: pre-period deviations are the pre-trend test's job."""
    cells, tau, vt, sizes, n = _etwfe_fit(df, outcome_col, treatment_col, unit_col, time_col)
    se = np.sqrt(np.maximum(np.diag(vt), 0))
    tab = pd.DataFrame({"cohort": [c for c, _ in cells], "rel_period": [int(t - c) for c, t in cells],
                        "estimate": tau, "se": se})
    tab["weight"] = [float(sizes[c]) for c, _ in cells]
    tab["common"] = tab.groupby("rel_period")["estimate"].transform(
        lambda s: np.average(s, weights=tab.loc[s.index, "weight"]))
    rows = []
    for s_rel, grp in tab.groupby("rel_period"):
        idx = grp.index.to_numpy()
        for j in idx[1:]:
            r = np.zeros(len(tau))
            r[j], r[idx[0]] = 1.0, -1.0
            rows.append(r)
    if not rows:
        raise LocalizedError("err.hte_one_cohort")
    R = np.array(rows)
    b, V = R @ tau, R @ vt @ R.T
    q = int(np.linalg.matrix_rank(V))
    f = float(b @ np.linalg.pinv(V) @ b) / q
    dof = (q, n - 1)
    return HomogeneityResult(f, dof, float(stats.f.sf(f, *dof)), tab.drop(columns="weight"), n)


def homogeneity_world(n_units: int = 300, periods: int = 8, cohorts=(4, 6), heterogeneity: float = 0.0,
                      effect: float = 1.0, dynamic: float = 0.2, seed: int = 0) -> pd.DataFrame:
    """A balanced staggered panel: equal shares in each cohort and never treated; the effect at horizon s of
    cohort k (k = 0, 1, ...) is effect + dynamic s + heterogeneity k; unit and period effects, N(0, 1) noise."""
    rng = np.random.default_rng(seed)
    groups = list(cohorts) + [np.inf]
    g = np.array(groups, float)[np.arange(n_units) % len(groups)]
    k = np.array([groups.index(x) if np.isfinite(x) else 0 for x in g])
    a = rng.standard_normal(n_units)
    t = np.arange(1, periods + 1)
    lam = 0.3 * t
    d = (t[None, :] >= g[:, None]).astype(float)
    s = np.where(d == 1, t[None, :] - g[:, None], 0)
    tau = (effect + dynamic * s + heterogeneity * k[:, None]) * d
    y = a[:, None] + lam[None, :] + tau + rng.standard_normal((n_units, periods))
    return pd.DataFrame({"unit": np.repeat(np.arange(n_units), periods), "period": np.tile(t, n_units),
                         "Y": y.ravel(), "D": d.ravel()})


# ---------------------------------------------------------------- LP-DiD
def _lp_regression(y, periods, first, h_out, clean_h, reweight, pool=None):
    """One LP-DiD regression: long differences to horizon h_out (or the mean over horizons 0..pool), newly
    treated vs units untreated through horizon clean_h, period dummies; returns (estimate, se, clusters, n_new)."""
    t_count = y.shape[1]
    stack = []
    for ti in range(1, t_count):
        last = ti + (pool if pool is not None else max(h_out, clean_h))
        if not 0 <= ti + h_out < t_count or last >= t_count:
            continue
        new = first == periods[ti]
        clean = first > periods[max(ti, ti + clean_h)]
        if not new.any() or not clean.any():
            continue
        idx = np.flatnonzero(new | clean)
        lead = y[idx, ti:ti + pool + 1].mean(axis=1) if pool is not None else y[idx, ti + h_out]
        wc = new.sum() / clean.sum() if reweight else 1.0
        stack.append(pd.DataFrame({"dy": lead - y[idx, ti - 1], "d": new[idx].astype(float), "t": periods[ti],
                                   "unit": idx, "w": np.where(new[idx], 1.0, wc)}))
    if not stack:
        return None
    s = pd.concat(stack, ignore_index=True)
    tdum = pd.get_dummies(s["t"], drop_first=True, dtype=float).to_numpy()
    x = np.column_stack([s["d"], np.ones(len(s)), tdum])
    w = s["w"].to_numpy()
    xw = x * w[:, None]
    beta = np.linalg.pinv(x.T @ xw) @ (xw.T @ s["dy"].to_numpy())
    e = s["dy"].to_numpy() - x @ beta
    v = _cluster_cov(x, e, s["unit"].to_numpy(), w)
    return float(beta[0]), float(np.sqrt(v[0, 0])), int(s["unit"].nunique()), int(s["d"].sum())


def lp_did(df: pd.DataFrame, outcome_col: str = "Y", treatment_col: str = "D", unit_col: str = "unit",
           time_col: str = "period", horizons: tuple[int, int] | None = None, reweight: bool = False,
           pool: int | None = None) -> StaggeredExtraResult:
    """Event study over the horizons, and a pooled effect: the mean of Y over horizons 0..pool minus Y_t-1
    (Dube et al.'s pooled LP-DiD), with controls untreated through t + pool."""
    y, periods, first = _long(df, outcome_col, unit_col, time_col, treatment_col)
    n, t_count = y.shape
    lo, hi = horizons if horizons is not None else (-min(3, t_count - 2), t_count - 2)
    rows = []
    for h in range(lo, hi + 1):
        if h == -1:
            continue
        out = _lp_regression(y, periods, first, h, h if h >= 0 else 0, reweight)
        if out is None:
            continue
        est, se, g_count, _ = out
        _, _, low, high, _ = _row(est, se, g_count)
        rows.append((h, est, se, low, high))
    es = pd.DataFrame(rows, columns=["rel_period", "estimate", "se", "ci_low", "ci_high"])
    pool = POOL if pool is None else pool
    pooled = None
    for p in range(min(pool, t_count - 2), -1, -1):          # shorten the window if the panel is too short
        pooled = _lp_regression(y, periods, first, 0, p, reweight, pool=p)
        if pooled is not None:
            break
    if pooled is None:
        raise LocalizedError("err.cs_no_cells")
    est, se, g_count, _ = pooled
    return StaggeredExtraResult(*_row(est, se, g_count), es, n)
