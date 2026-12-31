"""
Partially pooled synthetic control for staggered adoption (course lecture 15;
Ben-Michael, Feller & Rothstein 2022).

J treated units adopt at different periods T_j. Each gets its own synthetic
control gamma_j (weights on the simplex over donors still untreated through
its last horizon), fitted on the L periods before T_j. With the pre-period
residuals e_jl = Y_j,Tj-l - sum_i gamma_ij Y_i,Tj-l, two imbalances matter:

* q_sep, the unit-level fit: sqrt( (1/J) sum_j (1/L) sum_l e_jl^2 );
* q_pool, the fit of the average: sqrt( (1/L) sum_l ((1/J) sum_j e_jl)^2 ),
  which governs the bias of the average effect.

Separate SCM (nu = 0) minimizes q_sep: good unit fits whose errors need not
cancel. Pooled SCM (nu = 1) minimizes q_pool: the average is balanced, unit
fits may be poor. The partially pooled estimator minimizes
    nu (q_pool / q_pool0)^2 + (1 - nu) (q_sep / q_sep0)^2 + lambda sum_j |gamma_j|^2,
with q_pool0, q_sep0 the imbalances of the separate solution (so both terms
start at 1) and, by default, nu = q_pool0 / q_sep0 (the more the separate
fits already cancel, the less pooling is needed). This normalization and
the default nu are this module's reading of the paper (to be confirmed). An
intercept shift (each unit's pre-window mean removed before fitting) turns
the estimator into a weighted DiD; with uniform weights it is a two-period
DiD on the window.

Effects: tau_jk = (Y_j,Tj+k - m_j) - sum_i gamma_ij (Y_i,Tj+k - m_i) for
k = 0..K (m = pre-window means with the intercept, 0 without), ATT_k their
mean over treated units, and the overall effect the mean of ATT_k over
horizons. Standard errors by the jackknife over treated units (refitting
without each one), an approximation of the agent's choice: the paper's own
inference is not reproduced.

Optimization: a few hundred steps of accelerated projected gradient (FISTA)
on the joint problem give a warm start, then a primal active-set method
solves the quadratic program exactly (KKT conditions met to rounding), so
the weights do not depend on an iteration cap.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from causal_lab.estimators.staggered_did import _wide
from causal_lab.utils.i18n import LocalizedError

RIDGE = 1e-4
TRIM = 0.05      # warm-start weights below this share of a unit's largest weight start at zero


@dataclass
class _Problem:
    a: np.ndarray       # J x L target pre-window values
    b: np.ndarray       # J x L x N donor pre-window values (zero for ineligible donors)
    mask: np.ndarray    # J x N eligible donors
    post_t: list        # per unit: target post values (K_j + 1)
    post_d: list        # per unit: (K_j + 1) x N donor post values
    units: list         # treated row indices
    adopt: list         # adoption periods
    L: int
    K: int

    def subset(self, keep) -> "_Problem":
        keep = list(keep)
        return _Problem(self.a[keep], self.b[keep], self.mask[keep], [self.post_t[i] for i in keep],
                        [self.post_d[i] for i in keep], [self.units[i] for i in keep],
                        [self.adopt[i] for i in keep], self.L, self.K)


def _problem(y, periods, first, lags: int, horizons: int, intercept: bool) -> _Problem:
    n_units, t_count = y.shape
    idx_first = np.array([np.searchsorted(periods, f) if np.isfinite(f) else np.inf for f in first])
    treated = [j for j in range(n_units) if np.isfinite(first[j]) and idx_first[j] >= 2]
    if not treated:
        raise LocalizedError("err.psc_inputs")
    L = int(min(lags, min(idx_first[j] for j in treated)))
    if L < 2:
        raise LocalizedError("err.psc_inputs")
    A, B, M, PT, PD, U, AD = [], [], [], [], [], [], []
    for j in treated:
        t0 = int(idx_first[j])
        kmax = min(horizons, t_count - 1 - t0)
        elig = idx_first > t0 + kmax
        if elig.sum() < 2:
            continue
        a, b = y[j, t0 - L:t0].copy(), y[:, t0 - L:t0].T.copy()
        pt, pd_ = y[j, t0:t0 + kmax + 1].copy(), y[:, t0:t0 + kmax + 1].T.copy()
        if intercept:
            ma, mb = a.mean(), b.mean(axis=0)
            a, b, pt, pd_ = a - ma, b - mb, pt - ma, pd_ - mb
        b[:, ~elig], pd_[:, ~elig] = 0.0, 0.0
        A.append(a); B.append(b); M.append(elig); PT.append(pt); PD.append(pd_); U.append(j); AD.append(periods[t0])
    if not U:
        raise LocalizedError("err.psc_no_donors")
    return _Problem(np.array(A), np.array(B), np.array(M), PT, PD, U, AD, L, horizons)


def _project_rows(v: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Row-wise Euclidean projection onto the simplex over each row's eligible entries (Duchi et al. 2008)."""
    v = np.where(mask, v, -1e18)
    u = -np.sort(-v, axis=1)
    css = np.cumsum(u, axis=1) - 1
    idx = np.arange(1, v.shape[1] + 1)
    cond = (u - css / idx > 0) & (u > -1e17)
    rho = v.shape[1] - 1 - np.argmax(cond[:, ::-1], axis=1)
    theta = css[np.arange(len(v)), rho] / (rho + 1)
    return np.where(mask, np.maximum(v - theta[:, None], 0.0), 0.0)


def _resid(pr: _Problem, g: np.ndarray) -> np.ndarray:
    return pr.a - np.einsum("jln,jn->jl", pr.b, g)


def _imbalance(pr: _Problem, g: np.ndarray) -> tuple[float, float]:
    e = _resid(pr, g)
    return float(np.sqrt((e ** 2).mean())), float(np.sqrt((e.mean(axis=0) ** 2).mean()))


def _uniform(pr: _Problem) -> np.ndarray:
    return pr.mask / pr.mask.sum(axis=1, keepdims=True)


def _gradient(pr: _Problem, g: np.ndarray, ws: float, wp: float) -> np.ndarray:
    J, L = pr.a.shape
    e = _resid(pr, g)
    r = 2 * ws / (J * L) * e + 2 * wp / (J * L) * e.mean(axis=0)[None, :]
    return -np.einsum("jln,jl->jn", pr.b, r) + 2 * RIDGE * g


def _fista(pr: _Problem, ws: float, wp: float, iters: int, tol: float) -> np.ndarray:
    J, L = pr.a.shape
    lip = 2 * (ws + wp) / (J * L) * max(np.linalg.norm(b, 2) ** 2 for b in pr.b) + 2 * RIDGE
    step = 1.0 / lip
    g = _uniform(pr)
    z, t = g.copy(), 1.0
    for _ in range(iters):
        new = _project_rows(z - step * _gradient(pr, z, ws, wp), pr.mask)
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        z = new + (t - 1) / t_new * (new - g)
        if np.abs(new - g).max() < tol:
            return new
        g, t = new, t_new
    return g


def _active_set(pr: _Problem, ws: float, wp: float, x: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Exact minimizer by a primal active-set method, from a feasible x.

    The Hessian on the free weights is block diagonal (one block per treated unit, s V_j V_j' + 2 ridge I, inverted
    by Woodbury in L dimensions) plus the rank-L pooled term p V V'. Each block keeps P_j, its inverse restricted to
    weights summing to zero, so a Newton step on the free set costs one L x L solve and only changed blocks are
    refactored. Each pass frees the most violated bound of every block; without pooling (p = 0) the blocks are
    independent and each takes its own step."""
    J, L = pr.a.shape
    s, p = 2 * ws / (J * L), 2 * wp / (J * J * L)
    x = x.copy()
    free = (x > 0) & pr.mask
    idx, P, Q, C = [None] * J, [None] * J, [None] * J, [None] * J

    def factor(j):
        idx[j] = np.flatnonzero(free[j])
        V = pr.b[j][:, idx[j]].T
        if s > 0:
            m_inv = (np.eye(len(V)) - V @ np.linalg.solve(2 * RIDGE / s * np.eye(L) + V.T @ V, V.T)) / (2 * RIDGE)
        else:
            m_inv = np.eye(len(V)) / (2 * RIDGE)
        u = m_inv.sum(axis=1)
        P[j] = m_inv - np.outer(u, u) / u.sum()
        Q[j] = P[j] @ V
        C[j] = V.T @ Q[j]

    for j in range(J):
        factor(j)
    S = sum(C)
    for _ in range(50 * int(pr.mask.sum()) + 1000):
        grad = _gradient(pr, x, ws, wp)
        gf = [grad[j, idx[j]] for j in range(J)]
        w = np.linalg.solve(np.eye(L) + p * S, -sum(Q[j].T @ gf[j] for j in range(J))) if p > 0 else np.zeros(L)
        steps, ratio, hit = [], np.ones(J), [None] * J
        for j in range(J):
            d = -P[j] @ gf[j] - p * (Q[j] @ w)
            steps.append(d)
            neg = d < -1e-15
            if neg.any():
                r = x[j, idx[j][neg]] / -d[neg]
                k = int(np.argmin(r))
                if r[k] < 1.0:
                    ratio[j], hit[j] = r[k], idx[j][np.flatnonzero(neg)[k]]
        if p > 0:                                   # coupled blocks: one common step, at most one bound added
            k = int(np.argmin(ratio))
            alpha = np.full(J, ratio[k])
            hit = [hit[j] if j == k else None for j in range(J)]
        else:
            alpha = ratio
        changed = []
        for j in range(J):
            x[j, idx[j]] = np.maximum(x[j, idx[j]] + alpha[j] * steps[j], 0.0)
            if hit[j] is not None:
                x[j, hit[j]] = 0.0
                free[j, hit[j]] = False
                changed.append(j)
        if not changed:
            grad = _gradient(pr, x, ws, wp)
            mu = np.array([grad[j, idx[j]].sum() / len(idx[j]) for j in range(J)])
            lam = np.where(pr.mask & ~free, grad - mu[:, None], np.inf)
            worst = lam.argmin(axis=1)
            viol = lam[np.arange(J), worst] < -tol
            if not viol.any():
                break
            free[np.flatnonzero(viol), worst[viol]] = True
            changed = list(np.flatnonzero(viol))
        for j in changed:
            S = S - C[j]
            factor(j)
            S = S + C[j]
    return x / x.sum(axis=1, keepdims=True)


def _solve(pr: _Problem, nu: float, c_sep: float, c_pool: float, iters: int = 300, tol: float = 1e-7) -> np.ndarray:
    """Accelerated projected gradient for a warm start, weights under 5% of each unit's largest set to zero, then
    the exact active-set solution."""
    ws, wp = (1 - nu) / c_sep ** 2, nu / c_pool ** 2
    g = _fista(pr, ws, wp, iters, tol)
    g = np.where(g >= TRIM * g.max(axis=1, keepdims=True), g, 0.0)
    return _active_set(pr, ws, wp, g / g.sum(axis=1, keepdims=True))


def _effects(pr: _Problem, g: np.ndarray) -> pd.DataFrame:
    rows = []
    for j in range(len(pr.units)):
        tau = pr.post_t[j] - pr.post_d[j] @ g[j]
        rows += [dict(unit=pr.units[j], k=k, tau=float(v)) for k, v in enumerate(tau)]
    return pd.DataFrame(rows)


def _summary(eff: pd.DataFrame) -> tuple[pd.Series, float]:
    att_k = eff.groupby("k")["tau"].mean()
    return att_k, float(att_k.mean())


@dataclass(frozen=True)
class PooledScResult:
    table: pd.DataFrame        # estimator, nu, att, se, q_sep, q_pool
    event: pd.DataFrame        # estimator, k, estimate, se
    frontier: pd.DataFrame     # nu, q_sep, q_pool
    nu_default: float
    n_treated: int
    lags: int


def _fit(pr, name, nu, c_sep, c_pool):
    return _uniform(pr) if name == "did" else _solve(pr, nu, c_sep, c_pool)


def pooled_sc(df: pd.DataFrame, outcome_col: str = "Y", unit_col: str = "unit", time_col: str = "period",
              treatment_col: str = "D", lags: int = 8, horizons: int = 4, intercept: bool = True,
              nu: float | None = None, jackknife: bool = True, frontier: bool = True) -> PooledScResult:
    """Separate, partially pooled and pooled SCM (and uniform-weight DiD) for staggered adoption."""
    y, periods, first, _ = _wide(df, outcome_col, unit_col, time_col, treatment_col)
    pr = _problem(y, periods, first, lags, horizons, intercept)
    sep0 = _solve(pr, 0.0, 1.0, 1.0)
    c_sep, c_pool = _imbalance(pr, sep0)
    c_sep, c_pool = max(c_sep, 1e-12), max(c_pool, 1e-12)
    nu_def = float(np.clip(c_pool / c_sep, 0, 1)) if nu is None else float(nu)
    nus = {"separate": 0.0, "partial": nu_def, "pooled": 1.0, "did": np.nan}
    fits = {name: (sep0 if name == "separate" else _fit(pr, name, v, c_sep, c_pool)) for name, v in nus.items()}
    rows, ev = [], []
    for name, g in fits.items():
        att_k, att = _summary(_effects(pr, g))
        qs, qp = _imbalance(pr, g)
        se_k, se = pd.Series(np.nan, index=att_k.index), np.nan
        J = len(pr.a)
        if jackknife and J >= 3:
            reps_k, reps = [], []
            for j in range(J):
                sub = pr.subset(i for i in range(J) if i != j)
                gs = _fit(sub, name, nus[name], c_sep, c_pool)
                ak, a = _summary(_effects(sub, gs))
                reps_k.append(ak.reindex(att_k.index)); reps.append(a)
            rk = pd.concat(reps_k, axis=1)
            se_k = np.sqrt((J - 1) / J * ((rk.sub(rk.mean(axis=1), axis=0)) ** 2).sum(axis=1))
            se = float(np.sqrt((J - 1) / J * ((np.array(reps) - np.mean(reps)) ** 2).sum()))
        rows.append(dict(estimator=name, nu=nus[name], att=att, se=se, q_sep=qs, q_pool=qp))
        ev += [dict(estimator=name, k=int(k), estimate=float(v), se=float(se_k[k])) for k, v in att_k.items()]
    grid = np.linspace(0, 1, 6) if frontier else []
    fr = []
    for v in grid:
        qs, qp = _imbalance(pr, _solve(pr, float(v), c_sep, c_pool))
        fr.append(dict(nu=float(v), q_sep=qs, q_pool=qp))
    return PooledScResult(pd.DataFrame(rows), pd.DataFrame(ev), pd.DataFrame(fr), nu_def, len(pr.a), pr.L)


# ------------------------------------------------------------------ world
@dataclass(frozen=True)
class PooledWorldConfig:
    donors: int = 40
    treated: int = 10
    periods: int = 30
    first_adoption: int = 16
    last_adoption: int = 25
    effect: float = 1.0
    dynamic: float = 0.1
    selection: float = 1.0      # shift of the treated units' loading on the trending factor (breaks parallel trends)
    noise: float = 1.0
    seed: int = 42


def pooled_world(cfg: PooledWorldConfig) -> tuple[pd.DataFrame, float]:
    """Factor-model panel with staggered adoption; returns the long panel and the true overall effect (mean over
    horizons 0..4 of the average effect, the estimand of pooled_sc with horizons = 4)."""
    if cfg.donors < 5 or cfg.treated < 2 or not 3 <= cfg.first_adoption <= cfg.last_adoption <= cfg.periods - 1:
        raise LocalizedError("err.psc_design")
    rng = np.random.default_rng(cfg.seed)
    n = cfg.donors + cfg.treated
    t = np.arange(1, cfg.periods + 1)
    f1 = 0.15 * t + np.cumsum(rng.normal(0, 0.3, cfg.periods))           # trending factor
    f2 = np.sin(t / 3.0) + rng.normal(0, 0.3, cfg.periods)
    mu = rng.normal(0, 1, (n, 2))
    mu[cfg.donors:, 0] += cfg.selection
    alpha = rng.normal(0, 1, n)
    adopt = np.full(n, np.inf)
    adopt[cfg.donors:] = np.round(np.linspace(cfg.first_adoption, cfg.last_adoption, cfg.treated))
    d = (t[None, :] >= adopt[:, None]).astype(float)
    k = np.where(d == 1, t[None, :] - adopt[:, None], 0)
    tau = (cfg.effect + cfg.dynamic * k) * d
    y = alpha[:, None] + mu[:, :1] * f1 + mu[:, 1:] * f2 + tau + rng.normal(0, cfg.noise, (n, cfg.periods))
    df = pd.DataFrame({"unit": np.repeat(np.arange(n), cfg.periods), "period": np.tile(t, n),
                       "Y": y.ravel(), "D": d.ravel()})
    ks = np.arange(5)
    return df, float(np.mean(cfg.effect + cfg.dynamic * ks))
