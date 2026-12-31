"""
Clustered inference with few clusters (course lecture 4).

Moulton factor (Moulton 1986). With a regressor constant within clusters,
outcome intra-cluster correlation rho_e and regressor intra-cluster
correlation rho_x, the true variance of the OLS slope over the expected
homoskedastic variance is

    1 + (Var(N_g) / mean(N_g) + mean(N_g) - 1) * rho_x * rho_e.

Variance estimators for a coefficient l'beta of OLS, with clusters g:

    V = l'(X'X)^{-1} [ sum_g X_g' A_g e_g e_g' A_g' X_g ] (X'X)^{-1} l

    CR0: A_g = I;  CR1: CR0 times G/(G-1) * (N-1)/(N-K) (Stata);
    CR2: A_g = (I - H_gg)^{-1/2}, H_gg = X_g (X'X)^{-1} X_g' (Bell & McCaffrey;
         Imbens & Kolesar 2016; Pustejovsky & Tipton 2018), unbiased when the
         errors are homoskedastic and independent.

Degrees of freedom. CR1 is compared with t(G - 1). CR2 is compared with a
t whose degrees of freedom match the first two moments of V under a working
model with i.i.d. errors (Imbens & Kolesar 2016, eq. for the clustered
case): with the N x G matrix whose column g is (I - H)_{., g} A_g X_g (X'X)^{-1} l
and M = its cross-product,

    df_BM = (tr M)^2 / tr(M^2).

With few clusters, or few treated clusters, df_BM falls far below G - 1.

Wild cluster bootstrap-t (Cameron, Gelbach & Miller 2008), restricted
(WCR): impose the null, draw one weight per cluster (Rademacher +-1, or the
six-point Webb weights for very few clusters), rebuild y*, and compare the
CR1 t-statistic with its bootstrap distribution. Coverage of the true
coefficient is one minus the rejection rate of the test at the truth.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from causal_lab.utils.i18n import LocalizedError

WEBB = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])
METHODS = ("iid", "cr1_normal", "cr1_t", "cr2_bm", "wcr_rademacher", "wcr_webb")


def moulton_factor(sizes: np.ndarray, icc_x: float, icc_e: float) -> float:
    sizes = np.asarray(sizes, float)
    nbar = sizes.mean()
    return float(1 + (sizes.var() / nbar + nbar - 1) * icc_x * icc_e)


def _inv_sqrt_psd(m: np.ndarray) -> np.ndarray:
    vals, vecs = np.linalg.eigh(m)
    inv = np.where(vals > 1e-10, 1 / np.sqrt(np.clip(vals, 1e-10, None)), 0.0)
    return (vecs * inv) @ vecs.T


def _cr2_apply(xg: np.ndarray, xtx_inv: np.ndarray, v: np.ndarray) -> np.ndarray:
    """(I - H_gg)^{-1/2} v with H_gg = X_g (X'X)^{-1} X_g', as _inv_sqrt_psd of
    I - H_gg would give (eigenvalues at or below 1e-10 mapped to 0), without the
    n_g x n_g eigen-decomposition: H_gg has rank at most k, so with X_g = QR
    and R (X'X)^{-1} R' = V diag(lam) V', I - H_gg has eigenvalue 1 off the
    span of QV and 1 - lam on it."""
    q, r = np.linalg.qr(xg)
    lam, vecs = np.linalg.eigh(r @ xtx_inv @ r.T)
    keep = 1 - lam
    f = np.where(keep > 1e-10, 1 / np.sqrt(np.clip(keep, 1e-10, None)), 0.0) - 1.0
    u = q @ vecs
    return v + u @ (f * (u.T @ v))


@dataclass(frozen=True)
class ClusterFit:
    estimate: float
    se: dict            # iid, cr0, cr1, cr2
    df: dict            # cr1 (G - 1), cr2_bm
    p: dict             # p-values of H0: coefficient = null, by method
    n: int
    clusters: int


def _codes(groups) -> tuple[np.ndarray, int]:
    _, codes = np.unique(np.asarray(groups), return_inverse=True)
    return codes, int(codes.max()) + 1


def cluster_fit(y: np.ndarray, x: np.ndarray, groups, coef: int = 1, null: float = 0.0,
                bootstrap: int = 0, seed: int = 0) -> ClusterFit:
    """OLS of y on x (x includes the constant) with every variance above for coefficient `coef`."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    codes, g = _codes(groups)
    n, k = x.shape
    if g < 3 or n <= k or len(y) != n:
        raise LocalizedError("err.css_shapes")
    xtx_inv = np.linalg.inv(x.T @ x)
    beta = xtx_inv @ x.T @ y
    e = y - x @ beta
    ell = xtx_inv[:, coef]                                   # (X'X)^{-1} l
    members = [np.flatnonzero(codes == c) for c in range(g)]
    s0 = np.array([float((x[i] @ ell) @ e[i]) for i in members])
    v_cr0 = float(s0 @ s0)
    v_cr1 = v_cr0 * g / (g - 1) * (n - 1) / (n - k)
    v_iid = float(e @ e / (n - k) * xtx_inv[coef, coef])
    gmat = np.zeros((n, g))
    s2 = np.empty(g)
    for c, i in enumerate(members):
        xg = x[i]
        w = _cr2_apply(xg, xtx_inv, xg @ ell)                 # A_g X_g (X'X)^{-1} l  (A_g symmetric)
        s2[c] = w @ e[i]
        col = -x @ (xtx_inv @ (xg.T @ w))                     # (I - H)_{., g} w
        col[i] += w
        gmat[:, c] = col
    v_cr2 = float(s2 @ s2)
    mm = gmat.T @ gmat
    df_bm = float(np.trace(mm) ** 2 / np.sum(mm * mm))
    est = float(beta[coef])
    se = {"iid": np.sqrt(v_iid), "cr0": np.sqrt(v_cr0), "cr1": np.sqrt(v_cr1), "cr2": np.sqrt(v_cr2)}
    t1, t2 = (est - null) / se["cr1"], (est - null) / se["cr2"]
    p = {"iid": float(2 * stats.t.sf(abs((est - null) / se["iid"]), n - k)),
         "cr1_normal": float(2 * stats.norm.sf(abs(t1))),
         "cr1_t": float(2 * stats.t.sf(abs(t1), g - 1)),
         "cr2_bm": float(2 * stats.t.sf(abs(t2), df_bm))}
    if bootstrap:
        rng = np.random.default_rng(seed)
        for name, draw in (("wcr_rademacher", lambda size: rng.choice([-1.0, 1.0], size)),
                           ("wcr_webb", lambda size: rng.choice(WEBB, size))):
            p[name] = _wcr_p(y, x, codes, g, coef, null, xtx_inv, t1, draw(( g, bootstrap)))
    return ClusterFit(est, se, {"cr1": g - 1, "cr2_bm": df_bm}, p, n, g)


def _wcr_p(y, x, codes, g, coef, null, xtx_inv, t_obs, v) -> float:
    """Restricted wild cluster bootstrap-t p-value with weights v (G x B)."""
    n, k = x.shape
    keep = [j for j in range(k) if j != coef]
    xr = x[:, keep]
    yr = y - null * x[:, coef]
    br = np.linalg.lstsq(xr, yr, rcond=None)[0]
    fitted = xr @ br + null * x[:, coef]
    u = yr - xr @ br
    lev = x @ xtx_inv[:, coef]
    # Draws in blocks of at most about 4 million cells: each column is computed
    # on its own, so the result is the same as with every draw at once, without
    # three N x B matrices (2.4 GB at 100,000 observations and 999 draws).
    block = max(1, int(4e6 // n))
    tstar = np.empty(v.shape[1])
    for start in range(0, v.shape[1], block):
        vb = v[:, start:start + block]
        ystar = fitted[:, None] + u[:, None] * vb[codes]      # N x b
        bstar = xtx_inv @ (x.T @ ystar)                       # K x b
        estar = ystar - x @ bstar
        q = lev[:, None] * estar                              # N x b, score contributions
        sg = np.zeros((g, vb.shape[1]))
        np.add.at(sg, codes, q)
        se = np.sqrt((sg ** 2).sum(axis=0) * g / (g - 1) * (n - 1) / (n - k))
        tstar[start:start + vb.shape[1]] = (bstar[coef] - null) / se
    return float(np.mean(np.abs(tstar) >= abs(t_obs)))


# ---------------------------------------------------------------- world
@dataclass(frozen=True)
class ClusterWorldConfig:
    clusters: int = 10
    mean_size: int = 30
    unequal: bool = False          # sizes from a skewed distribution (a few big clusters)
    icc: float = 0.2               # outcome intra-cluster correlation
    treated_share: float = 0.5     # share of clusters treated (treatment constant within clusters)
    treated_noise: float = 1.0     # error SD multiplier in treated clusters
    effect: float = 0.0
    seed: int = 0


def cluster_world(cfg: ClusterWorldConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """(y, X = [1, d], cluster codes, true effect) with a cluster-level treatment."""
    if cfg.clusters < 4 or cfg.mean_size < 2 or not 0 <= cfg.icc < 1 or not 0 < cfg.treated_share < 1:
        raise LocalizedError("err.css_shapes")
    rng = np.random.default_rng(cfg.seed)
    if cfg.unequal:
        sizes = np.maximum(2, np.round(rng.lognormal(0, 1.0, cfg.clusters) / np.exp(0.5) * cfg.mean_size)).astype(int)
    else:
        sizes = np.full(cfg.clusters, cfg.mean_size)
    # at least two treated and two control clusters: with one, its leverage is 1 and no
    # cluster-robust variance can see its cluster effect (CR2 is then undefined)
    n_treated = int(np.clip(round(cfg.treated_share * cfg.clusters), 2, cfg.clusters - 2))
    dg = np.zeros(cfg.clusters)
    dg[rng.choice(cfg.clusters, n_treated, replace=False)] = 1.0
    codes = np.repeat(np.arange(cfg.clusters), sizes)
    d = dg[codes]
    scale = np.where(d == 1, cfg.treated_noise, 1.0)
    u = rng.normal(0, np.sqrt(cfg.icc), cfg.clusters)[codes]
    e = rng.normal(0, np.sqrt(1 - cfg.icc), len(codes))
    y = cfg.effect * d + scale * (u + e)
    return y, np.column_stack([np.ones(len(d)), d]), codes, cfg.effect


def coverage_study(cfg: ClusterWorldConfig, cluster_counts=(6, 10, 20, 50), reps: int = 300,
                   bootstrap: int = 199, alpha: float = 0.05) -> pd.DataFrame:
    """Coverage of the 1 - alpha interval (one minus rejection at the truth) by method and G,
    with the mean CR2 degrees of freedom and the simulated Moulton ratio."""
    rows = []
    for g in cluster_counts:
        hits = {m: [] for m in METHODS}
        dfs, ests, v_iid = [], [], []
        for rep in range(reps):
            c = ClusterWorldConfig(**{**cfg.__dict__, "clusters": g, "seed": cfg.seed + 7919 * rep + g})
            y, x, codes, tau = cluster_world(c)
            f = cluster_fit(y, x, codes, null=tau, bootstrap=bootstrap, seed=rep)
            for m in METHODS:
                hits[m].append(f.p[m] > alpha)
            dfs.append(f.df["cr2_bm"])
            ests.append(f.estimate)
            v_iid.append(f.se["iid"] ** 2)
        row = {"clusters": g, **{m: float(np.mean(hits[m])) for m in METHODS}, "df_bm": float(np.mean(dfs)),
               "moulton_ratio": float(np.var(ests, ddof=1) / np.mean(v_iid))}
        rows.append(row)
    return pd.DataFrame(rows)
