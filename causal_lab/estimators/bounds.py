"""
Partial identification: bounds on a treatment effect when it is not point
identified (course lectures 11 and 23).

Manski bounds on the ATE (Manski 1990; lecture 11, slides 9-15). With p =
P(D = 1), outcomes known to lie in [y_min, y_max], and no assumption on how
units select into treatment, each unobserved mean E[Y(1) | D = 0] and
E[Y(0) | D = 1] can be anything in [y_min, y_max]:

    no assumption  L = m1 p + y_min (1 - p) - y_max p - m0 (1 - p)
                   U = m1 p + y_max (1 - p) - y_min p - m0 (1 - p)
    MTR (Y(1) >= Y(0) for everyone)                L = 0, U unchanged
    MTS (positive selection, E[Y(d)|D=1] >= E[Y(d)|D=0])   U = m1 - m0
    MTR + MTS                                      [0, m1 - m0]

with m_d = E[Y | D = d]. The no-assumption width is y_max - y_min: the set
always contains 0. If MTR + MTS gives L > U the two assumptions contradict the
data, and the set is reported empty.

Lee (2009) bounds when outcomes are missing for some units (attrition;
lecture 11, slides 27-32, and lecture 23). Under monotonicity (the treatment
can only make a unit observed, never unobserved), the effect is identified
for the units observed whatever their treatment (the always-observed). If the
treated are observed more often, a share q = (p1 - p0) / p1 of the observed
treated are switchers; trimming that share from the top (bottom) of the
treated outcomes gives the lower (upper) bound. If the controls are observed
more often, the controls are trimmed instead.

Inference covers the parameter, not the whole set (Imbens & Manski 2004): with
bootstrap SEs s_L, s_U of the bounds and width D, the interval is
[L - c s_L, U + c s_U], where Phi(c + D / max(s_L, s_U)) - Phi(-c) = 0.95.
"""
from __future__ import annotations

import numpy as np
from scipy import optimize, stats

from causal_lab.utils.i18n import LocalizedError

BOUNDS_DRAWS = 999
BOUNDS_SEED = 0
ASSUMPTIONS = ("none", "mtr", "mts", "mtr_mts")


def imbens_manski_ci(low: float, high: float, se_low: float, se_high: float, level: float = 0.95) -> tuple[float, float]:
    """Imbens & Manski (2004) interval for a partially identified parameter."""
    sigma = max(se_low, se_high)
    width = max(high - low, 0.0)
    if not sigma > 0:
        return low, high
    c = optimize.brentq(lambda c: stats.norm.cdf(c + width / sigma) - stats.norm.cdf(-c) - level, 0.0, 10.0)
    return low - c * se_low, high + c * se_high


def _manski(y: np.ndarray, d: np.ndarray, y_min: float, y_max: float) -> dict[str, tuple[float, float]]:
    p = d.mean()
    m1, m0 = y[d == 1].mean(), y[d == 0].mean()
    low = m1 * p + y_min * (1 - p) - y_max * p - m0 * (1 - p)
    high = m1 * p + y_max * (1 - p) - y_min * p - m0 * (1 - p)
    return {"none": (low, high), "mtr": (0.0, high), "mts": (low, m1 - m0), "mtr_mts": (0.0, m1 - m0)}


def manski_bounds(y, d, y_min: float | None = None, y_max: float | None = None,
                  draws: int = BOUNDS_DRAWS, seed: int = BOUNDS_SEED) -> dict:
    """ATE bounds under each assumption, with Imbens-Manski 95% intervals. The
    outcome range defaults to the observed one (then treated as known)."""
    y, d = np.asarray(y, float), np.asarray(d, int)
    if d.min() == d.max():
        raise LocalizedError("err.no_variation", column="D")
    y_min = float(np.min(y)) if y_min is None else float(y_min)
    y_max = float(np.max(y)) if y_max is None else float(y_max)
    if y_min > np.min(y) or y_max < np.max(y):
        raise LocalizedError("err.bounds_range", low=y_min, high=y_max)
    point = _manski(y, d, y_min, y_max)
    rng = np.random.default_rng(seed)
    boot = {a: [] for a in ASSUMPTIONS}
    for _ in range(draws):
        idx = rng.integers(0, len(y), len(y))
        if d[idx].min() == d[idx].max():
            continue
        for a, b in _manski(y[idx], d[idx], y_min, y_max).items():
            boot[a].append(b)
    out = {}
    for a in ASSUMPTIONS:
        low, high = point[a]
        sd = np.std(np.array(boot[a]), axis=0, ddof=1)
        empty = low > high
        ci = (np.nan, np.nan) if empty else imbens_manski_ci(low, high, float(sd[0]), float(sd[1]))
        out[a] = dict(low=float(low), high=float(high), se_low=float(sd[0]), se_high=float(sd[1]),
                      ci_low=float(ci[0]), ci_high=float(ci[1]), empty=bool(empty))
    return dict(bounds=out, y_min=y_min, y_max=y_max, n=len(y))


def _trimmed_mean(values: np.ndarray, keep: float, from_top: bool) -> float:
    """Mean of the lowest (from_top=False: highest) share `keep` of `values`,
    the boundary observation counted fractionally, so the trimmed share is
    exact."""
    v = np.sort(values)[::-1] if from_top else np.sort(values)
    k = keep * len(v)
    whole = int(np.floor(k))
    weights = np.zeros(len(v))
    weights[:whole] = 1.0
    if whole < len(v):
        weights[whole] = k - whole
    return float(np.sum(weights * v) / k)


def _lee(y: np.ndarray, d: np.ndarray, observed: np.ndarray) -> dict:
    p1, p0 = observed[d == 1].mean(), observed[d == 0].mean()
    y1, y0 = y[(d == 1) & observed], y[(d == 0) & observed]
    if p1 >= p0:
        q = (p1 - p0) / p1
        low = _trimmed_mean(y1, 1 - q, from_top=False) - y0.mean()     # drop the top q of the treated
        high = _trimmed_mean(y1, 1 - q, from_top=True) - y0.mean()     # drop the bottom q
        trimmed = "treated"
    else:
        q = (p0 - p1) / p0
        low = y1.mean() - _trimmed_mean(y0, 1 - q, from_top=True)
        high = y1.mean() - _trimmed_mean(y0, 1 - q, from_top=False)
        trimmed = "control"
    return dict(low=float(low), high=float(high), q=float(q), p1=float(p1), p0=float(p0), trimmed=trimmed)


def lee_bounds(y, d, draws: int = BOUNDS_DRAWS, seed: int = BOUNDS_SEED) -> dict:
    """Lee (2009) bounds on the effect for the always-observed; missing
    outcomes are NaN."""
    y, d = np.asarray(y, float), np.asarray(d, int)
    observed = ~np.isnan(y)
    if d.min() == d.max() or not observed[d == 1].any() or not observed[d == 0].any():
        raise LocalizedError("err.no_variation", column="D")
    point = _lee(y, d, observed)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(draws):
        idx = rng.integers(0, len(y), len(y))
        o, dd = observed[idx], d[idx]
        if dd.min() == dd.max() or not o[dd == 1].any() or not o[dd == 0].any():
            continue
        b = _lee(y[idx], dd, o)
        boot.append((b["low"], b["high"]))
    sd = np.std(np.array(boot), axis=0, ddof=1)
    ci = imbens_manski_ci(point["low"], point["high"], float(sd[0]), float(sd[1]))
    return dict(point, se_low=float(sd[0]), se_high=float(sd[1]), ci_low=float(ci[0]), ci_high=float(ci[1]),
                n=len(y), n_missing=int((~observed).sum()))
