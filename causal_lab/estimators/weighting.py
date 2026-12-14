"""
Weighting and coarsened exact matching under selection on observables
(course lecture 7, slides 8-11 and 29-33).

Overlap weights (Li, Morgan & Zaslavsky 2018). Treated units weighted by
1 - e(X), controls by e(X): the units near e = 1/2 count most, those with a
propensity close to 0 or 1 count least, and no weight is ever extreme. The
target is the average effect on the overlap population (ATO),

    ATO = E[e(X)(1 - e(X)) tau(X)] / E[e(X)(1 - e(X))],

which equals the ATE and the ATT when the effect is constant. With e(X)
from a logit that includes a constant, the weighted means of every covariate
in the logit are exactly equal in the two arms (Li et al. 2018).

Entropy balancing for the ATT (Hainmueller 2012). Control weights as close
as possible to uniform (minimum Kullback-Leibler divergence) such that the
weighted control mean of every covariate equals the treated mean. The dual
is a smooth convex problem in one multiplier per covariate, solved by
Newton's method; the weights are w_i proportional to exp(lambda' X_i). If
the treated means lie outside the convex hull of the controls, no such
weights exist and the estimator is not reported.

Coarsened exact matching for the ATT (Iacus, King & Porro 2012). Each
covariate is cut into equal-width bins (Sturges' number, ceil(log2 N) + 1,
as the R packages cem and MatchIt) unless it has no more distinct values than
that, in which case it is kept as is; units are stratified on the bin
combination, and strata without both a treated and a control unit are
dropped. The estimate is the exact matching estimator of slide 8 on the
coarsened strata,

    ATT = sum_s (N1s / N1) (mean Y treated in s - mean Y controls in s),

for the treated kept, so the estimand changes when treated units are dropped
(slide 9). Stratified variance (slide 9), conditional on the strata counts:
sum_s (N1s / N1)^2 (s1s^2 / N1s + s0s^2 / N0s). In a stratum where an arm has
a single unit its variance is unknown; it is replaced by that arm's pooled
within-stratum variance over the strata where it has two units or more (one
of the two remedies the lecture names, the other being to drop singleton
strata, which would change the estimand again).
"""
from __future__ import annotations

import numpy as np

EBAL_TOL = 1e-10
EBAL_MAX_ITER = 200


def overlap_weights(d: np.ndarray, ps: np.ndarray) -> np.ndarray:
    """1 - e(X) for the treated, e(X) for the controls."""
    return np.where(d == 1, 1 - ps, ps)


def ato(y: np.ndarray, d: np.ndarray, ps: np.ndarray) -> float:
    """Average treatment effect on the overlap population (Hajek form)."""
    w = overlap_weights(d, ps)
    t, c = d == 1, d == 0
    return float(np.sum(w[t] * y[t]) / np.sum(w[t]) - np.sum(w[c] * y[c]) / np.sum(w[c]))


def entropy_weights(x_control: np.ndarray, target: np.ndarray) -> np.ndarray | None:
    """Entropy-balancing weights (summing to 1) of the controls whose weighted
    covariate means equal `target`; None when they do not exist."""
    x_control = np.atleast_2d(np.asarray(x_control, float))
    scale = x_control.std(axis=0)
    scale[scale == 0] = 1.0
    z = (x_control - target) / scale            # balance means: sum w z = 0
    lam = np.zeros(z.shape[1])
    for _ in range(EBAL_MAX_ITER):
        a = z @ lam
        w = np.exp(a - a.max())
        w /= w.sum()
        grad = w @ z
        if np.max(np.abs(grad)) < EBAL_TOL:
            return w
        zc = z - grad
        hess = (zc * w[:, None]).T @ zc
        try:
            step = np.linalg.solve(hess + 1e-12 * np.eye(len(lam)), grad)
        except np.linalg.LinAlgError:
            return None
        objective = lambda l: np.log(np.sum(np.exp(z @ l - (z @ l).max()))) + (z @ l).max()
        current, t = objective(lam), 1.0
        # Armijo backtracking; near the optimum the decrease falls below the
        # objective's floating-point resolution, and the full step is kept.
        slack = 1e-12 * max(1.0, abs(current))
        while objective(lam - t * step) > current - 1e-4 * t * grad @ step + slack and t > 1e-10:
            t /= 2
        lam = lam - t * step
    return None


def entropy_att(y: np.ndarray, d: np.ndarray, x: np.ndarray) -> tuple[float, np.ndarray | None]:
    """ATT by entropy balancing on the covariate means, and the control weights."""
    t, c = d == 1, d == 0
    w = entropy_weights(x[c], x[t].mean(axis=0))
    if w is None:
        return float("nan"), None
    return float(y[t].mean() - np.sum(w * y[c])), w


def sturges_bins(n: int) -> int:
    return int(np.ceil(np.log2(n) + 1))


def coarsen(x: np.ndarray) -> np.ndarray:
    """Stratum label of each row: equal-width Sturges bins on each covariate
    (a covariate with no more distinct values than bins is kept as is)."""
    n, k = x.shape
    bins = sturges_bins(n)
    codes = np.empty((n, k), dtype=np.int64)
    for j in range(k):
        values = x[:, j]
        distinct = np.unique(values)
        if len(distinct) <= bins:
            codes[:, j] = np.searchsorted(distinct, values)
        else:
            edges = np.linspace(values.min(), values.max(), bins + 1)
            codes[:, j] = np.clip(np.searchsorted(edges, values, side="right") - 1, 0, bins - 1)
    return np.unique(codes, axis=0, return_inverse=True)[1].ravel()


def cem_att(y: np.ndarray, d: np.ndarray, x: np.ndarray) -> dict:
    """Coarsened exact matching ATT with the stratified variance."""
    strata = coarsen(np.atleast_2d(x.T).T if x.ndim == 1 else x)
    kept = []
    for s in np.unique(strata):
        rows = strata == s
        n1, n0 = int(np.sum(rows & (d == 1))), int(np.sum(rows & (d == 0)))
        if n1 and n0:
            kept.append((s, n1, n0))
    n_treated = int(np.sum(d == 1))
    if not kept:
        return dict(estimate=float("nan"), se=float("nan"), n_strata=0, n_treated_kept=0,
                    n_treated_dropped=n_treated, n_control_kept=0, n_singleton_strata=0)

    def pooled(arm):
        """Pooled within-stratum variance of `arm` over strata where it has >= 2 units."""
        ss, df = 0.0, 0
        for s, *_ in kept:
            v = y[(strata == s) & (d == arm)]
            if len(v) >= 2:
                ss += np.sum((v - v.mean()) ** 2)
                df += len(v) - 1
        return ss / df if df else float("nan")

    pooled_var = {1: pooled(1), 0: pooled(0)}
    n1_kept = sum(n1 for _, n1, _ in kept)
    estimate, variance, singletons = 0.0, 0.0, 0
    for s, n1, n0 in kept:
        y1, y0 = y[(strata == s) & (d == 1)], y[(strata == s) & (d == 0)]
        share = n1 / n1_kept
        estimate += share * (y1.mean() - y0.mean())
        v1 = y1.var(ddof=1) if n1 >= 2 else pooled_var[1]
        v0 = y0.var(ddof=1) if n0 >= 2 else pooled_var[0]
        singletons += int(n1 < 2 or n0 < 2)
        variance += share ** 2 * (v1 / n1 + v0 / n0)
    return dict(estimate=float(estimate), se=float(np.sqrt(variance)), n_strata=len(kept),
                n_treated_kept=n1_kept, n_treated_dropped=n_treated - n1_kept,
                n_control_kept=sum(n0 for *_, n0 in kept), n_singleton_strata=singletons,
                strata=strata, kept_strata=[s for s, *_ in kept])


def cem_weights(d: np.ndarray, strata: np.ndarray, kept_strata: list) -> np.ndarray:
    """Weights reproducing the CEM ATT as a difference of weighted means:
    treated 1, controls N1s / N0s in kept strata, 0 elsewhere."""
    w = np.zeros(len(d))
    for s in kept_strata:
        rows = strata == s
        n1, n0 = np.sum(rows & (d == 1)), np.sum(rows & (d == 0))
        w[rows & (d == 1)] = 1.0
        w[rows & (d == 0)] = n1 / n0
    return w
