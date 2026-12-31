"""
Effect modification (moderation) beyond one interaction term (course lecture
20; Hainmueller, Mummolo & Xu 2019; Simonsohn 2024).

The target is the conditional marginal effect of a treatment D at a value w
of a moderator W,
    CME(w) = E[dY/dD | W = w]          (for binary D: E[Y(1) - Y(0) | W = w]).
Three estimators, from the most to the least restrictive:

* the linear interaction model Y = mu + beta D + eta W + delta D W (+ controls)
  with HC1 standard errors; CME(w) = beta + delta w, by the delta method.
  It is adequate when W is binary or moderates linearly; otherwise a
  non-significant delta can hide strong heterogeneity (an inverted U gives
  delta = 0);
* the binning estimator: W cut into quantile bins, a separate interaction
  model in each bin centred on the bin median w_j, so alpha_j estimates
  CME(w_j). The linear model is nested in it, which gives a Wald test of
  linearity (4 (k - 1) restrictions, HC1);
* the kernel estimator: the interaction model fitted locally around each w
  with Gaussian kernel weights K((W - w) / h), the bandwidth h chosen by
  5-fold cross-validation, pointwise intervals from a bootstrap with h held
  fixed. With full interactions this equals separate local linear
  regressions in the two arms and their difference, the plot of Callen et al.

Common support is reported (units per bin and per arm, the effective sample
size of each kernel window): where few units are near w the estimate is an
extrapolation, which the linear model hides.

Two interpretation traps from the lecture are simulated:

* a confounded moderator: W is only correlated (rho) with the true moderator
  Z. The CME along W is real (E[tau | W = w] = a + b rho w), but W does not
  cause it; adding D x Z to the model sends delta_W to zero;
* Simonsohn's curve: D continuous, Y = D^2 - 0.5 D (W plays no structural
  role) and Corr(D, W) = rho. The linear interaction model returns
  delta = 2 rho / (1 + rho^2) in the population (0.94 for rho = 0.7; the least
  squares projection, checked on 2 million draws) because D W proxies the
  omitted D^2. Whether that is
  "spurious" depends on the estimand: CME(w) = 2 rho w - 0.5 does vary with w
  (and the kernel estimator recovers it), while the structural interaction is
  zero (adding D^2 to the model recovers that).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from causal_lab.estimators.common import Z_95
from causal_lab.utils.i18n import LocalizedError

SHAPES = ("linear", "inverted_u", "confounded", "simonsohn")
BANDWIDTH_GRID = (0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0)   # multiples of sd(W)
_MIN_EFF_N = 5.0


# ------------------------------------------------------------------ worlds
@dataclass(frozen=True)
class ModerationConfig:
    n: int = 1000
    shape: str = "linear"
    effect: float = 1.0       # tau at w = 0 (peak of the inverted U)
    slope: float = 0.5        # linear moderation (by W, or by Z in the confounded world)
    rho: float = 0.7          # Corr(W, Z) in the confounded world, Corr(D, W) in Simonsohn's
    skewed: bool = False      # W standardized log-normal: a thin right tail (common support)
    noise: float = 1.0
    seed: int = 42


def _check(cfg: ModerationConfig) -> None:
    if cfg.shape not in SHAPES or cfg.n < 50 or not -1 < cfg.rho < 1 or cfg.noise <= 0:
        raise LocalizedError("err.mod_design")


def _moderator(cfg: ModerationConfig, n: int, rng) -> np.ndarray:
    if not cfg.skewed:
        return rng.standard_normal(n)
    s = 0.75
    v = np.exp(s * rng.standard_normal(n))
    m, sd = np.exp(s ** 2 / 2), np.sqrt((np.exp(s ** 2) - 1) * np.exp(s ** 2))
    return (v - m) / sd


def cme_truth(cfg: ModerationConfig, w) -> np.ndarray:
    """CME(w) of the world (for the confounded world: along W, E[tau | W = w])."""
    w = np.asarray(w, float)
    if cfg.shape == "linear":
        return cfg.effect + cfg.slope * w
    if cfg.shape == "inverted_u":
        return cfg.effect * np.exp(-w ** 2)
    if cfg.shape == "confounded":
        return cfg.effect + cfg.slope * cfg.rho * w
    return 2 * cfg.rho * w - 0.5


def structural_interaction(cfg: ModerationConfig) -> float:
    """The coefficient of D x W in the outcome equation itself (0 when W does not cause the heterogeneity)."""
    return cfg.slope if cfg.shape == "linear" else 0.0


def moderation_world(cfg: ModerationConfig) -> pd.DataFrame:
    _check(cfg)
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n
    w = _moderator(cfg, n, rng)
    out = {"w": w}
    if cfg.shape == "simonsohn":
        d = cfg.rho * w + np.sqrt(1 - cfg.rho ** 2) * rng.standard_normal(n)
        y = d ** 2 - 0.5 * d + 0.5 * w + cfg.noise * rng.standard_normal(n)
    else:
        d = rng.permutation(np.arange(n) < n // 2).astype(float)
        if cfg.shape == "confounded":
            # draw Z first, then W around it, so Corr(W, Z) = rho with both standard normal
            z = rng.standard_normal(n)
            w = cfg.rho * z + np.sqrt(1 - cfg.rho ** 2) * rng.standard_normal(n)
            out = {"w": w, "z": z}
            tau = cfg.effect + cfg.slope * z
            base = 0.5 * w + 0.5 * z
        else:
            tau = cme_truth(cfg, w)
            base = 0.5 * w
        y = base + d * tau + cfg.noise * rng.standard_normal(n)
    out.update(d=d, y=y)
    return pd.DataFrame(out)[["y", "d"] + [c for c in ("w", "z") if c in out]]


# ------------------------------------------------------------------ helpers
def _ols_hc1(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n, k = X.shape
    XtX = X.T @ X
    if np.linalg.matrix_rank(XtX) < k:
        raise LocalizedError("err.mod_inputs")
    inv = np.linalg.inv(XtX)
    beta = inv @ X.T @ y
    e = y - X @ beta
    V = inv @ (X.T @ (X * (e ** 2)[:, None])) @ inv * n / max(n - k, 1)
    return beta, V


def _prepare(y, d, w, controls):
    y, d, w = (np.asarray(a, float) for a in (y, d, w))
    c = np.empty((len(y), 0)) if controls is None else np.asarray(controls, float).reshape(len(y), -1)
    ok = np.isfinite(y) & np.isfinite(d) & np.isfinite(w) & np.isfinite(c).all(axis=1)
    y, d, w, c = y[ok], d[ok], w[ok], c[ok]
    if len(y) < 30 or np.std(w) == 0 or np.std(d) == 0:
        raise LocalizedError("err.mod_inputs")
    return y, d, w, c - c.mean(axis=0) if c.size else c


def _is_binary(d: np.ndarray) -> bool:
    return bool(np.isin(d, (0.0, 1.0)).all())


def default_grid(w, size: int = 20) -> np.ndarray:
    lo, hi = np.quantile(np.asarray(w, float), [0.05, 0.95])
    return np.linspace(lo, hi, size)


# ------------------------------------------------------------------ linear interaction model
def linear_interaction(y, d, w, controls=None, interact_controls: bool = False, d_squared: bool = False,
                       grid=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Coefficients of Y = mu + beta D + eta W + delta D W (+ controls, D x controls, D^2) and CME(w) on a grid."""
    y, d, w, c = _prepare(y, d, w, controls)
    cols = [np.ones_like(y), d, w, d * w]
    names = ["const", "D", "W", "DxW"]
    for j in range(c.shape[1]):
        cols.append(c[:, j]); names.append(f"X{j + 1}")
        if interact_controls:
            cols.append(d * c[:, j]); names.append(f"DxX{j + 1}")
    if d_squared:
        cols.append(d ** 2); names.append("D2")
    beta, V = _ols_hc1(np.column_stack(cols), y)
    se = np.sqrt(np.diag(V))
    coef = pd.DataFrame({"term": names, "estimate": beta, "se": se})
    coef["p_value"] = 2 * stats.norm.sf(np.abs(coef["estimate"] / coef["se"]))
    coef = coef[coef["term"] != "const"].reset_index(drop=True)
    g = default_grid(w) if grid is None else np.asarray(grid, float)
    # CME(w) = beta + delta w (+ 2 gamma E[D | W = w] with D^2, left out: the table then shows beta + delta w)
    est = beta[1] + beta[3] * g
    var = V[1, 1] + g ** 2 * V[3, 3] + 2 * g * V[1, 3]
    s = np.sqrt(np.maximum(var, 0))
    me = pd.DataFrame({"w": g, "estimate": est, "se": s, "ci_low": est - Z_95 * s, "ci_high": est + Z_95 * s})
    return coef, me


# ------------------------------------------------------------------ binning estimator
def binning(y, d, w, controls=None, bins: int = 3) -> tuple[pd.DataFrame, dict]:
    """Hainmueller-Mummolo-Xu binning estimator and the Wald test of the linear interaction model."""
    y, d, w, c = _prepare(y, d, w, controls)
    if not 2 <= bins <= 10:
        raise LocalizedError("err.mod_inputs")
    edges = np.quantile(w, np.linspace(0, 1, bins + 1))
    g = np.clip(np.searchsorted(edges, w, side="right") - 1, 0, bins - 1)
    binary = _is_binary(d)
    rows = []
    for j in range(bins):
        m = g == j
        if m.sum() < 10 or np.std(d[m]) == 0 or (binary and min(d[m].sum(), (1 - d[m]).sum()) < 2):
            raise LocalizedError("err.mod_support")
        wj = float(np.median(w[m]))
        u = w[m] - wj
        X = np.column_stack([np.ones(m.sum()), d[m], u, d[m] * u, c[m]])
        b, V = _ols_hc1(X, y[m])
        rows.append(dict(bin=j + 1, w_low=float(edges[j]), w_high=float(edges[j + 1]), w_median=wj,
                         n=int(m.sum()), n_treated=int(d[m].sum()) if binary else np.nan,
                         n_control=int((1 - d[m]).sum()) if binary else np.nan,
                         estimate=float(b[1]), se=float(np.sqrt(V[1, 1]))))
    tab = pd.DataFrame(rows)
    tab["ci_low"], tab["ci_high"] = tab["estimate"] - Z_95 * tab["se"], tab["estimate"] + Z_95 * tab["se"]
    # Wald test: linear model + bin-specific intercept, D, W and D x W shifts for bins 2..k
    base = [np.ones_like(y), d, w, d * w]
    extra = []
    for j in range(1, bins):
        gj = (g == j).astype(float)
        extra += [gj, gj * d, gj * w, gj * d * w]
    X = np.column_stack(base + extra + ([c] if c.size else []))
    b, V = _ols_hc1(X, y)
    idx = np.arange(4, 4 + len(extra))
    bb, VV = b[idx], V[np.ix_(idx, idx)]
    stat = float(bb @ np.linalg.solve(VV, bb))
    wald = dict(statistic=stat, df=len(idx), p_value=float(stats.chi2.sf(stat, len(idx))))
    return tab, wald


# ------------------------------------------------------------------ kernel estimator
def _local_fits(y, d, w, c, points, h, chunk_cells: int = 2_000_000):
    """Local interaction fits at each point: coefficients (m x p), effective n per arm, the analytic SE of D."""
    n, q = len(y), c.shape[1]
    p = 4 + q
    step = max(1, chunk_cells // max(n * p, 1))
    beta = np.full((len(points), p), np.nan)
    se = np.full(len(points), np.nan)
    eff = np.zeros((len(points), 2))
    binary = _is_binary(d)
    for s in range(0, len(points), step):
        pts = points[s:s + step]
        u = w[None, :] - pts[:, None]
        k = np.exp(-0.5 * (u / h) ** 2)
        X = np.empty((len(pts), n, p))
        X[..., 0] = 1.0
        X[..., 1] = d[None, :]
        X[..., 2] = u
        X[..., 3] = d[None, :] * u
        if q:
            X[..., 4:] = c[None, :, :]
        xk_t = (X * k[..., None]).transpose(0, 2, 1)        # batched products (BLAS), not einsum loops
        A = xk_t @ X
        bvec = xk_t @ y
        if binary:
            for a, msk in ((0, d == 1), (1, d == 0)):
                kk = k[:, msk]
                eff[s:s + len(pts), a] = kk.sum(axis=1) ** 2 / np.maximum((kk ** 2).sum(axis=1), 1e-300)
        else:
            eff[s:s + len(pts), :] = (k.sum(axis=1) ** 2 / np.maximum((k ** 2).sum(axis=1), 1e-300))[:, None]
        good = (eff[s:s + len(pts)] >= _MIN_EFF_N).all(axis=1) & (np.linalg.cond(A) < 1e12)
        if not good.any():
            continue
        Ag = A[good]
        bg = np.linalg.solve(Ag, bvec[good][..., None])[..., 0]
        beta[s:s + len(pts)][good] = bg
        Xg = X[good]
        e = y[None, :] - (Xg @ bg[..., None])[..., 0]
        meat = (Xg * ((k[good] * e) ** 2)[..., None]).transpose(0, 2, 1) @ Xg
        inv = np.linalg.inv(Ag)
        V = inv @ meat @ inv
        idx = np.flatnonzero(good) + s
        se[idx] = np.sqrt(np.maximum(V[:, 1, 1], 0))
    return beta, eff, se


def _cv_bandwidth(y, d, w, c, folds: int = 5, seed: int = 0):
    rng = np.random.default_rng(seed)
    fold = rng.permutation(np.arange(len(y)) % folds)
    sd = float(np.std(w))
    rows = []
    for mult in BANDWIDTH_GRID:
        h = mult * sd
        err, used = 0.0, 0
        for f in range(folds):
            tr, te = fold != f, fold == f
            b, _, _ = _local_fits(y[tr], d[tr], w[tr], c[tr], w[te], h)
            pred = b[:, 0] + b[:, 1] * d[te] + ((b[:, 4:] * c[te]).sum(axis=1) if c.shape[1] else 0.0)
            ok = np.isfinite(pred)
            err += float(((y[te][ok] - pred[ok]) ** 2).sum())
            used += int(ok.sum())
        rows.append(dict(multiple=mult, bandwidth=h, mspe=err / used if used else np.nan,
                         share_predicted=used / len(y)))
    cv = pd.DataFrame(rows)
    full = cv[cv["share_predicted"] >= 0.95]
    best = (full if len(full) else cv).sort_values("mspe").iloc[0]
    return float(best["bandwidth"]), cv


def kernel_estimator(y, d, w, controls=None, grid=None, bandwidth: float | None = None, boot: int = 200,
                     seed: int = 0) -> tuple[pd.DataFrame, float, pd.DataFrame | None]:
    """CME(w) by the kernel estimator: estimate, analytic and bootstrap SEs, percentile bootstrap interval."""
    y, d, w, c = _prepare(y, d, w, controls)
    g = default_grid(w) if grid is None else np.asarray(grid, float)
    cv = None
    if bandwidth is None:
        bandwidth, cv = _cv_bandwidth(y, d, w, c, seed=seed)
    if bandwidth <= 0:
        raise LocalizedError("err.mod_inputs")
    b, eff, se = _local_fits(y, d, w, c, g, bandwidth)
    est = b[:, 1]
    draws = np.full((boot, len(g)), np.nan)
    rng = np.random.default_rng(seed + 1)
    for r in range(boot):
        i = rng.integers(0, len(y), len(y))
        draws[r] = _local_fits(y[i], d[i], w[i], c[i], g, bandwidth)[0][:, 1]
    with np.errstate(all="ignore"):
        lo = np.nanquantile(draws, 0.025, axis=0) if boot else np.full(len(g), np.nan)
        hi = np.nanquantile(draws, 0.975, axis=0) if boot else np.full(len(g), np.nan)
        bse = np.nanstd(draws, axis=0, ddof=1) if boot > 1 else np.full(len(g), np.nan)
    tab = pd.DataFrame({"w": g, "estimate": est, "se_analytic": se, "se_bootstrap": bse,
                        "ci_low": lo, "ci_high": hi, "eff_n_treated": eff[:, 0], "eff_n_control": eff[:, 1]})
    return tab, bandwidth, cv


# ------------------------------------------------------------------ one call for the page
def moderation_analysis(y, d, w, controls=None, bins: int = 3, grid_size: int = 20, boot: int = 200,
                        seed: int = 0) -> dict:
    yy, dd, ww, _ = _prepare(y, d, w, controls)
    grid = default_grid(ww, grid_size)
    coef, me = linear_interaction(y, d, w, controls, grid=grid)
    btab, wald = binning(y, d, w, controls, bins)
    ktab, h, cv = kernel_estimator(y, d, w, controls, grid=grid, boot=boot, seed=seed)
    return dict(coef=coef, linear=me, bins=btab, wald=wald, kernel=ktab, bandwidth=h, cv=cv,
                binary=_is_binary(dd), n=len(yy))
