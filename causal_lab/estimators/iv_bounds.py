"""
Bounds on the ATE with a binary instrument (course lecture 11; Balke & Pearl
1997).

Z, D, Y all binary. Each unit has a compliance type (D(1), D(0)) and an
outcome type (Y(1), Y(0)): 4 x 4 = 16 response types with probabilities q.
Under independence of Z and the types, and exclusion (Z affects Y only
through D), the observed probabilities p(y, d | z) are linear in q:

    p(y, d | z) = sum_types q * 1[D(z) = d] * 1[Y(d) = y],

and ATE = sum_types q * (Y(1) - Y(0)). The sharp bounds are the minimum and
maximum of that linear function over the q compatible with the data: a
linear program, solved here with scipy (HiGHS). Balke & Pearl give the
solution in closed form (eight terms for each bound); both are computed and a
test checks they agree. With monotonicity (no defiers, D(1) >= D(0)) the
defier types are removed from the program.

When no q reproduces the data the instrument's assumptions are refuted. For
binary variables that happens exactly when Pearl's (1995) instrumental
inequality fails: max_d sum_y max_z p(y, d | z) <= 1 (checked by the tests).

For comparison:
* worst-case (Manski 1990) bounds without the instrument, Y in [0, 1];
* natural IV bounds, which use only mean independence of Z: E[Y(1)] lies in
  [max_z p(1, 1 | z), min_z (p(1, 1 | z) + p(D = 0 | z))], E[Y(0)] likewise,
  and the ATE between the differences of the ends (Manski 1990);
* the Wald estimate, the LATE of the compliers under monotonicity.

Inference: bootstrap standard errors of each bound (resampling units) and the
Imbens & Manski (2004) interval of estimators/bounds.py. The bounds are maxima
and minima of linear terms, so the bootstrap may be off where two terms tie.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from causal_lab.estimators.bounds import imbens_manski_ci
from causal_lab.utils.i18n import LocalizedError

DRAWS = 500
SEED = 0
COMPLIANCE = {"never": (0, 0), "complier": (1, 0), "defier": (0, 1), "always": (1, 1)}   # (D(1), D(0))
OUTCOME = {"never": (0, 0), "helped": (1, 0), "hurt": (0, 1), "always": (1, 1)}          # (Y(1), Y(0))
TYPES = list(itertools.product(COMPLIANCE, OUTCOME))
TOL = 1e-9


def probabilities(y, d, z) -> np.ndarray:
    """p[y, d, z] = P(Y = y, D = d | Z = z)."""
    y, d, z = (np.asarray(v).astype(int) for v in (y, d, z))
    for v in (y, d, z):
        if not np.isin(v, (0, 1)).all():
            raise LocalizedError("err.bp_binary")
    p = np.zeros((2, 2, 2))
    for zz in (0, 1):
        m = z == zz
        if m.sum() == 0:
            raise LocalizedError("err.bp_instrument")
        for yy, dd in itertools.product((0, 1), (0, 1)):
            p[yy, dd, zz] = np.mean((y[m] == yy) & (d[m] == dd))
    return p


def _program(p: np.ndarray, monotone: bool):
    types = [t for t in TYPES if not (monotone and t[0] == "defier")]
    a_eq, b_eq = [], []
    for yy, dd, zz in itertools.product((0, 1), (0, 1), (0, 1)):
        row = []
        for c, r in types:
            dz = COMPLIANCE[c][1 - zz]                   # D(z): index 0 is D(1)
            yd = OUTCOME[r][1 - dz]                      # Y(d): index 0 is Y(1)
            row.append(float(dz == dd and yd == yy))
        a_eq.append(row)
        b_eq.append(p[yy, dd, zz])
    effect = np.array([OUTCOME[r][0] - OUTCOME[r][1] for _, r in types], float)
    return types, np.array(a_eq), np.array(b_eq), effect


def lp_bounds(p: np.ndarray, monotone: bool = False) -> tuple[float, float] | None:
    """Sharp bounds by linear programming; None if no response-type distribution fits."""
    _, a_eq, b_eq, effect = _program(p, monotone)
    out = []
    for sign in (1, -1):
        res = linprog(sign * effect, A_eq=a_eq, b_eq=b_eq, bounds=[(0, 1)] * len(effect), method="highs")
        if res.status != 0:
            return None
        out.append(sign * res.fun)
    return float(out[0]), float(out[1])


def closed_form_bounds(p: np.ndarray) -> tuple[float, float]:
    """Balke & Pearl (1997) closed form; p[y, d, z]."""
    def q(y, d, z):
        return p[y, d, z]
    low = max(q(1, 1, 1) + q(0, 0, 0) - 1,
              q(1, 1, 0) + q(0, 0, 1) - 1,
              q(1, 1, 0) - q(1, 1, 1) - q(1, 0, 1) - q(0, 1, 0) - q(1, 0, 0),
              q(1, 1, 1) - q(1, 1, 0) - q(1, 0, 0) - q(0, 1, 1) - q(1, 0, 1),
              -q(0, 1, 1) - q(1, 0, 1),
              -q(0, 1, 0) - q(1, 0, 0),
              q(0, 0, 1) - q(0, 1, 1) - q(1, 0, 1) - q(0, 1, 0) - q(0, 0, 0),
              q(0, 0, 0) - q(0, 1, 0) - q(1, 0, 0) - q(0, 1, 1) - q(0, 0, 1))
    high = min(1 - q(0, 1, 1) - q(1, 0, 0),
               1 - q(0, 1, 0) - q(1, 0, 1),
               -q(0, 1, 0) + q(0, 1, 1) + q(0, 0, 1) + q(1, 1, 0) + q(0, 0, 0),
               -q(0, 1, 1) + q(1, 1, 1) + q(0, 0, 1) + q(0, 1, 0) + q(0, 0, 0),
               q(1, 1, 1) + q(0, 0, 1),
               q(1, 1, 0) + q(0, 0, 0),
               -q(1, 0, 1) + q(1, 1, 1) + q(0, 0, 1) + q(1, 1, 0) + q(1, 0, 0),
               -q(1, 0, 0) + q(1, 1, 0) + q(0, 0, 0) + q(1, 1, 1) + q(1, 0, 1))
    return float(low), float(high)


def instrumental_inequality(p: np.ndarray) -> float:
    """max_d sum_y max_z p(y, d | z): at most 1 when the IV model fits."""
    return float(max(sum(max(p[yy, dd, 0], p[yy, dd, 1]) for yy in (0, 1)) for dd in (0, 1)))


def natural_bounds(p: np.ndarray) -> tuple[float, float]:
    pd1 = p[:, 1, :].sum(axis=0)                 # P(D = 1 | z)
    l1 = p[1, 1, :].max()
    u1 = (p[1, 1, :] + 1 - pd1).min()
    l0 = p[1, 0, :].max()
    u0 = (p[1, 0, :] + pd1).min()
    return float(l1 - u0), float(u1 - l0)


def manski_no_instrument(y, d) -> tuple[float, float]:
    y, d = np.asarray(y, float), np.asarray(d, float)
    pr = d.mean()
    m1, m0 = y[d == 1].mean(), y[d == 0].mean()
    return float(m1 * pr - pr - m0 * (1 - pr)), float(m1 * pr + (1 - pr) - m0 * (1 - pr))


def wald(p: np.ndarray) -> float:
    ey = p[1, :, :].sum(axis=0)
    ed = p[:, 1, :].sum(axis=0)
    if abs(ed[1] - ed[0]) < 1e-12:
        return float("nan")
    return float((ey[1] - ey[0]) / (ed[1] - ed[0]))


def _all(y, d, z) -> dict[str, tuple[float, float] | None]:
    p = probabilities(y, d, z)
    return {"manski": manski_no_instrument(y, d), "natural": natural_bounds(p),
            "balke_pearl": lp_bounds(p), "monotone": lp_bounds(p, monotone=True)}


@dataclass(frozen=True)
class IVBoundsResult:
    table: pd.DataFrame          # assumption, low, high, se_low, se_high, ci_low, ci_high, width
    probabilities: np.ndarray
    inequality: float            # instrumental inequality statistic (<= 1)
    closed_form: tuple[float, float]
    wald: float
    first_stage: float
    draws: int


def iv_bounds(y, d, z, draws: int = DRAWS, seed: int = SEED) -> IVBoundsResult:
    y, d, z = (np.asarray(v).astype(int) for v in (y, d, z))
    point = _all(y, d, z)
    p = probabilities(y, d, z)
    rng = np.random.default_rng(seed)
    boots = {k: [] for k in point}
    n = len(y)
    used = 0
    for _ in range(draws):
        i = rng.integers(0, n, n)
        if len(np.unique(z[i])) < 2 or len(np.unique(d[i])) < 2:
            continue
        b = _all(y[i], d[i], z[i])
        used += 1
        for k, v in b.items():
            if v is not None:
                boots[k].append(v)
    rows = []
    for k, v in point.items():
        if v is None:
            rows.append({"assumption": k, "low": np.nan, "high": np.nan, "se_low": np.nan, "se_high": np.nan,
                         "ci_low": np.nan, "ci_high": np.nan, "width": np.nan})
            continue
        arr = np.array(boots[k]) if len(boots[k]) > 1 else np.full((2, 2), np.nan)
        se_l, se_h = float(np.std(arr[:, 0], ddof=1)), float(np.std(arr[:, 1], ddof=1))
        lo, hi = imbens_manski_ci(v[0], v[1], se_l, se_h) if np.isfinite(se_l) and np.isfinite(se_h) else v
        rows.append({"assumption": k, "low": v[0], "high": v[1], "se_low": se_l, "se_high": se_h,
                     "ci_low": max(lo, -1.0), "ci_high": min(hi, 1.0), "width": v[1] - v[0]})
    first = float(p[:, 1, 1].sum() - p[:, 1, 0].sum())
    return IVBoundsResult(pd.DataFrame(rows), p, instrumental_inequality(p), closed_form_bounds(p), wald(p),
                          first, used)


# ---------------------------------------------------------------- world
@dataclass(frozen=True)
class BinaryIVWorldConfig:
    n: int = 2000
    compliers: float = 0.4
    always_takers: float = 0.2
    defiers: float = 0.0          # never-takers take the rest
    effect: float = 0.3           # P(Y(1) = 1) - P(Y(0) = 1) within each type, before clipping
    confounding: float = 0.25     # always-takers' baseline above, never-takers' below
    seed: int = 42


def binary_iv_world(cfg: BinaryIVWorldConfig) -> tuple[pd.DataFrame, dict]:
    never = 1 - cfg.compliers - cfg.always_takers - cfg.defiers
    if min(cfg.compliers, cfg.always_takers, cfg.defiers, never) < -1e-12:
        raise LocalizedError("err.bp_shares")
    shares = {"never": max(never, 0.0), "complier": cfg.compliers, "defier": cfg.defiers, "always": cfg.always_takers}
    base = {"never": 0.35 - cfg.confounding, "complier": 0.35, "defier": 0.35, "always": 0.35 + cfg.confounding}
    rng = np.random.default_rng(cfg.seed)
    kinds = list(shares)
    c = rng.choice(len(kinds), cfg.n, p=np.array([shares[k] for k in kinds]) / sum(shares.values()))
    u = rng.random(cfg.n)
    z = rng.binomial(1, 0.5, cfg.n)
    b0 = np.array([np.clip(base[k], 0, 1) for k in kinds])[c]
    b1 = np.array([np.clip(base[k] + cfg.effect, 0, 1) for k in kinds])[c]
    y0, y1 = (u < b0).astype(int), (u < b1).astype(int)
    d1 = np.array([COMPLIANCE[k][0] for k in kinds])[c]
    d0 = np.array([COMPLIANCE[k][1] for k in kinds])[c]
    d = np.where(z == 1, d1, d0)
    y = np.where(d == 1, y1, y0)
    ate = sum(shares[k] * (np.clip(base[k] + cfg.effect, 0, 1) - np.clip(base[k], 0, 1)) for k in kinds) \
        / sum(shares.values())
    late = (np.clip(base["complier"] + cfg.effect, 0, 1) - np.clip(base["complier"], 0, 1))
    return pd.DataFrame({"Z": z, "D": d, "Y": y}), {"ate": float(ate), "late": float(late),
                                                   "sample_ate": float((y1 - y0).mean())}
