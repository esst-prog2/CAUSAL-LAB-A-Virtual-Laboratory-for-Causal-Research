"""
Boundary (geographic) discontinuity designs (course lecture 17; Dell 2010;
Keele & Titiunik 2015; Cattaneo, Titiunik & Yu 2026; Conley 1999; Kelly 2019).

The score is a location X = (X1, X2) in the unit square. A known boundary B,
the curve x2 = 0.5 + a sin(2 pi x1), splits it into a control region (below)
and a treatment region (above); T = 1(X above B). Under continuity of
E[Y(t) | X = x] at B, the effect at each boundary point b is identified, and
the study boundary here is the part of B with x1 in [0.2, 0.8].

Estimators:
- location-based (the lecture's recommended specification with p = 1): at
  each of K boundary points b, the bivariate local linear regression of Y on
  T, X - b and T (X - b) with triangular weights in ||X - b|| < h; the
  effect at b is the coefficient on T. Their average weighted by the
  estimated density at b converges to the density-weighted average of
  tau(x) along B (Cattaneo, Titiunik & Yu). Its SE treats the average as a
  linear combination of the outcomes.
- distance-based pooled RD (Dell 2010; Keele & Titiunik 2015): the
  univariate local linear RD in the signed distance to B, with and without
  boundary-segment fixed effects (segments by nearest boundary point), with
  HC1 and Conley spatial-HAC SEs (Bartlett kernel in distance, Conley 1999).
- donut: the pooled estimate dropping observations within delta of B, for
  sorting or spillovers right at the boundary.

The simulated world can add spatially correlated noise (a smooth random
field, continuous across B, redrawn each seed: it biases nothing but makes
neighbours' errors correlated, Kelly's point) and spillovers on control units
near B (which bias the RD and show in the donut).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from causal_lab.estimators.common import Z_95
from causal_lab.utils.i18n import LocalizedError

STUDY = (0.2, 0.8)          # the part of the boundary studied (x1 range)
CURVE_POINTS = 4001
MIN_SIDE = 5


def curve(amplitude: float, n: int = CURVE_POINTS) -> tuple[np.ndarray, np.ndarray]:
    """Dense points of B and their arc length from x1 = 0."""
    x1 = np.linspace(0, 1, n)
    pts = np.c_[x1, 0.5 + amplitude * np.sin(2 * np.pi * x1)]
    arc = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    return pts, arc


def geometry(x: np.ndarray, amplitude: float) -> dict:
    """Treatment, signed distance to B (positive above) and nearest boundary point for each location."""
    pts, arc = curve(amplitude)
    treated = x[:, 1] > 0.5 + amplitude * np.sin(2 * np.pi * x[:, 0])
    dist = np.empty(len(x))
    near = np.empty(len(x), int)
    for s in range(0, len(x), 500):              # 500 x 4001 x 2 floats: 32 MB per block
        d2 = ((x[s:s + 500, None, :] - pts[None, :, :]) ** 2).sum(axis=2)
        near[s:s + 500] = d2.argmin(axis=1)
        dist[s:s + 500] = np.sqrt(d2.min(axis=1))
    return dict(treated=treated, signed=np.where(treated, dist, -dist), near_x1=pts[near, 0], near_arc=arc[near])


def boundary_points(amplitude: float, k: int) -> np.ndarray:
    """K points of the study boundary, equally spaced in arc length."""
    pts, arc = curve(amplitude)
    inside = (pts[:, 0] >= STUDY[0]) & (pts[:, 0] <= STUDY[1])
    targets = np.linspace(arc[inside][0], arc[inside][-1], k)
    return pts[np.searchsorted(arc, targets).clip(0, len(arc) - 1)]


def _wls(design: np.ndarray, y: np.ndarray, w: np.ndarray):
    xw = design * w[:, None]
    bread = np.linalg.pinv(design.T @ xw)
    beta = bread @ (xw.T @ y)
    e = y - design @ beta
    return beta, e, bread, xw


def _hc1(design, e, bread, xw) -> np.ndarray:
    n, k = design.shape
    meat = (xw * e[:, None]).T @ (xw * e[:, None])
    return bread @ meat @ bread * n / (n - k)


def conley_cov(design, e, bread, xw, coords: np.ndarray, cutoff: float) -> np.ndarray:
    """Spatial HAC (Conley 1999) with the Bartlett kernel max(0, 1 - distance / cutoff)."""
    s = xw * e[:, None]
    n, k = design.shape
    # S' K S summed over blocks of rows of the kernel: the n x n distance and
    # kernel matrices (and an n x n x 2 difference) are never formed whole,
    # which took about 1.8 GB at 20,000 points.
    meat = np.zeros((s.shape[1], s.shape[1]))
    block = max(1, int(2e6 // max(1, n)))
    for start in range(0, n, block):
        part = coords[start:start + block]
        dist = np.sqrt(((part[:, None, :] - coords[None, :, :]) ** 2).sum(axis=2))
        meat += s[start:start + block].T @ (np.clip(1 - dist / cutoff, 0, None) @ s)
    return bread @ meat @ bread * n / (n - k)


@dataclass(frozen=True)
class BoundaryResult:
    points: pd.DataFrame        # point, x1, x2, estimate, se, n, density, truth
    pooled: pd.DataFrame        # estimator, estimate, se, ci_low, ci_high, n
    donut: pd.DataFrame         # donut, estimate, se, ci_low, ci_high, n
    truth: float | None


def location_estimates(x, y, treated, b_points, h):
    rows, coefs = [], []
    n = len(y)
    for b in b_points:
        r = np.sqrt(((x - b) ** 2).sum(axis=1))
        m = r < h
        if (treated[m]).sum() < MIN_SIDE or (~treated[m]).sum() < MIN_SIDE:
            raise LocalizedError("err.brd_sparse")
        dx = x[m] - b
        t = treated[m].astype(float)
        design = np.c_[np.ones(m.sum()), t, dx, t[:, None] * dx]
        w = 1 - r[m] / h
        beta, e, bread, xw = _wls(design, y[m], w)
        se = float(np.sqrt(_hc1(design, e, bread, xw)[1, 1]))
        a = np.zeros(n)
        a[m] = (bread @ xw.T)[1]                 # tau_hat(b) = a'Y
        res = np.full(n, np.nan)
        res[m] = e
        # kernel density at b: the triangular kernel integrates to pi h^2 / 3 over the disc
        rows.append((float(beta[1]), se, int(m.sum()), float(w.sum() / (n * np.pi * h ** 2 / 3))))
        coefs.append((a, res))
    return rows, coefs


def pooled_estimate(y, treated, signed, segment, coords, h, donut=0.0, fixed_effects=True, cutoff=None):
    a = np.abs(signed)
    m = (a < h) & (a >= donut)
    if (treated[m]).sum() < MIN_SIDE or (~treated[m]).sum() < MIN_SIDE:
        raise LocalizedError("err.brd_sparse")
    d = signed[m]
    t = treated[m].astype(float)
    cols = [np.ones(m.sum()), t, d, t * d]
    if fixed_effects:
        seg = segment[m]
        for s in np.unique(seg)[1:]:
            cols.append((seg == s).astype(float))
    design = np.column_stack(cols)
    w = 1 - a[m] / h
    beta, e, bread, xw = _wls(design, y[m], w)
    se = float(np.sqrt(_hc1(design, e, bread, xw)[1, 1]))
    out = dict(estimate=float(beta[1]), se=se, n=int(m.sum()))
    if cutoff:
        out["se_conley"] = float(np.sqrt(conley_cov(design, e, bread, xw, coords[m], cutoff)[1, 1]))
    return out


def boundary_rd(x, y, amplitude: float, h: float = 0.15, k: int = 9, segments: int = 6,
                cutoff: float = 0.1, donuts=(0.0, 0.01, 0.02, 0.05), truth_fn=None) -> BoundaryResult:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.ndim != 2 or x.shape[1] != 2 or len(x) != len(y) or not 0 < h <= 0.2 or k < 2 or segments < 1:
        raise LocalizedError("err.brd_inputs")
    g = geometry(x, amplitude)
    treated, signed = g["treated"], g["signed"]
    # the pooled sample: locations whose nearest boundary point lies on the study boundary
    on_study = (g["near_x1"] >= STUDY[0]) & (g["near_x1"] <= STUDY[1])
    lo, hi = g["near_arc"][on_study].min(), g["near_arc"][on_study].max()
    segment = np.minimum(((g["near_arc"] - lo) / (hi - lo) * segments).astype(int), segments - 1)
    b_points = boundary_points(amplitude, k)
    rows, coefs = location_estimates(x, y, treated, b_points, h)
    est = np.array([r[0] for r in rows])
    dens = np.array([r[3] for r in rows])
    omega = dens / dens.sum()
    c = sum(wk * a for wk, (a, _) in zip(omega, coefs))
    # residual of each location from the fit at the nearest boundary point whose window contains it
    resid = np.array([r for _, r in coefs])                  # k x n, NaN outside each window
    dist = np.sqrt(((x[None, :, :] - b_points[:, None, :]) ** 2).sum(axis=2))
    dist[np.isnan(resid)] = np.inf
    nearest = dist.argmin(axis=0)
    res = np.nan_to_num(resid[nearest, np.arange(len(y))])   # zero where no window contains the location (c = 0 there)
    avg, avg_se = float(omega @ est), float(np.sqrt(np.sum(c ** 2 * res ** 2)))
    pts = pd.DataFrame({"point": np.arange(1, k + 1), "x1": b_points[:, 0], "x2": b_points[:, 1], "estimate": est,
                        "se": [r[1] for r in rows], "n": [r[2] for r in rows], "density": dens})
    if truth_fn is not None:
        pts["truth"] = truth_fn(b_points)
    yy, tt, ss, sg, xx = y[on_study], treated[on_study], signed[on_study], segment[on_study], x[on_study]
    fe = pooled_estimate(yy, tt, ss, sg, xx, h, fixed_effects=True, cutoff=cutoff)
    nofe = pooled_estimate(yy, tt, ss, sg, xx, h, fixed_effects=False)
    table = [("location_average", avg, avg_se, int(sum(r[2] for r in rows))),
             ("pooled_fe", fe["estimate"], fe["se"], fe["n"]),
             ("pooled_fe_conley", fe["estimate"], fe["se_conley"], fe["n"]),
             ("pooled_no_fe", nofe["estimate"], nofe["se"], nofe["n"])]
    pooled = pd.DataFrame(table, columns=["estimator", "estimate", "se", "n"])
    pooled["ci_low"], pooled["ci_high"] = pooled["estimate"] - Z_95 * pooled["se"], pooled["estimate"] + Z_95 * pooled["se"]
    drows = []
    for dlt in donuts:
        if dlt >= h:
            continue
        r = pooled_estimate(yy, tt, ss, sg, xx, h, donut=dlt, fixed_effects=True)
        drows.append((dlt, r["estimate"], r["se"], r["n"]))
    donut = pd.DataFrame(drows, columns=["donut", "estimate", "se", "n"])
    donut["ci_low"], donut["ci_high"] = donut["estimate"] - Z_95 * donut["se"], donut["estimate"] + Z_95 * donut["se"]
    truth = None
    if truth_fn is not None:
        dense = boundary_points(amplitude, 2001)
        truth = float(np.mean(truth_fn(dense)))       # uniform density: arc-length average
    return BoundaryResult(pts, pooled, donut, truth)


# ---------------------------------------------------------------- world
@dataclass(frozen=True)
class BoundaryWorldConfig:
    n: int = 3000
    amplitude: float = 0.1          # 0: a straight boundary
    effect: float = 1.0             # effect at the middle of the boundary
    effect_slope: float = 1.0       # change of the effect along x1
    noise: float = 1.0
    spatial_sd: float = 0.0         # SD of a smooth random field (spatially correlated noise)
    spatial_range: float = 0.1      # its correlation length
    spillover: float = 0.0          # effect on control units right at the boundary
    spillover_range: float = 0.03   # distance over which it decays to zero
    seed: int = 42


def effect_at(cfg: BoundaryWorldConfig):
    return lambda p: cfg.effect + cfg.effect_slope * (np.asarray(p)[:, 0] - 0.5)


def boundary_world(cfg: BoundaryWorldConfig) -> tuple[np.ndarray, np.ndarray]:
    if cfg.n < 200 or cfg.noise < 0 or cfg.spatial_sd < 0 or cfg.spatial_range <= 0 or cfg.spillover_range <= 0 \
            or abs(cfg.amplitude) > 0.3:
        raise LocalizedError("err.brd_inputs")
    rng = np.random.default_rng(cfg.seed)
    x = rng.uniform(0, 1, (cfg.n, 2))
    g = geometry(x, cfg.amplitude)
    base = 1 + x[:, 0] + 2 * (x[:, 1] - 0.5) ** 2 + np.sin(3 * x[:, 0])
    tau = effect_at(cfg)(x)
    y = base + g["treated"] * tau + cfg.noise * rng.standard_normal(cfg.n)
    if cfg.spatial_sd > 0:                         # random Fourier features of a Gaussian field
        k = 300
        omega = rng.standard_normal((k, 2)) / cfg.spatial_range
        phase = rng.uniform(0, 2 * np.pi, k)
        y += cfg.spatial_sd * np.sqrt(2 / k) * np.cos(x @ omega.T + phase).sum(axis=1)
    if cfg.spillover:
        near = (~g["treated"]) & (np.abs(g["signed"]) < cfg.spillover_range)
        y += near * cfg.spillover * (1 - np.abs(g["signed"]) / cfg.spillover_range)
    return x, y
