"""
Multiple outcomes and multiple comparisons (course lecture 22).

When several outcomes are tested, the chance that at least one null is
rejected by luck grows with their number. Two kinds of control:

    family-wise error rate (FWER), P(at least one false rejection) <= alpha:
        Bonferroni   p * M
        Holm         step-down: the r-th smallest p times (M - r + 1),
                     made monotone (Holm 1979)
        Romano-Wolf  step-down on the joint distribution of the |t|
                     statistics, by permutation of the treatment
                     (Romano & Wolf 2005, 2016; lecture slide 31): uses the
                     dependence between outcomes, so it rejects at least
                     about as often as Holm
    false discovery rate (FDR), E[false rejections / rejections] <= q:
        Benjamini-Hochberg  min over j >= r of M p_(j) / j (independence or
                            positive dependence; Benjamini & Hochberg 1995)
        Benjamini-Yekutieli BH times sum_{i<=M} 1/i (any dependence;
                            Benjamini & Yekutieli 2001)

Adjusted p-values are capped at 1. Romano-Wolf uses the difference in means
with HC2 standard errors as the statistic, 999 permutations, seed 0, and
p = (1 + exceedances) / (1 + B) at each step.
"""
from __future__ import annotations

import numpy as np

METHODS = ("bonferroni", "holm", "romano_wolf", "bh", "by")
RW_DRAWS = 999
RW_SEED = 0


def adjust(p, method: str) -> np.ndarray:
    """Adjusted p-values (Bonferroni, Holm, BH or BY), in the input order."""
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order]
    if method == "bonferroni":
        adj = ranked * m
    elif method == "holm":
        adj = np.maximum.accumulate(ranked * (m - np.arange(m)))
    elif method in ("bh", "by"):
        scale = np.sum(1 / np.arange(1, m + 1)) if method == "by" else 1.0
        adj = np.minimum.accumulate((ranked * m * scale / np.arange(1, m + 1))[::-1])[::-1]
    else:
        raise ValueError(method)
    out = np.empty(m)
    out[order] = np.minimum(adj, 1.0)
    return out


def _abs_t(y: np.ndarray, d: np.ndarray) -> np.ndarray:
    """|difference in means| / HC2 SE for each column of y (n x K); with a
    binary regressor the HC2 SE is sqrt(s1^2 / n1 + s0^2 / n0)."""
    t, c = y[d == 1], y[d == 0]
    se = np.sqrt(t.var(axis=0, ddof=1) / len(t) + c.var(axis=0, ddof=1) / len(c))
    return np.abs(t.mean(axis=0) - c.mean(axis=0)) / se


def romano_wolf(y, d, draws: int = RW_DRAWS, seed: int = RW_SEED) -> np.ndarray:
    """Romano-Wolf step-down adjusted p-values by permutation of d (complete
    randomization), in the column order of y."""
    y, d = np.asarray(y, float), np.asarray(d, int)
    observed = _abs_t(y, d)
    rng = np.random.default_rng(seed)
    perm = np.array([_abs_t(y, rng.permutation(d)) for _ in range(draws)])     # draws x K
    order = np.argsort(-observed)
    adj = np.empty(len(observed))
    previous = 0.0
    for step, k in enumerate(order):
        remaining = order[step:]
        exceed = np.sum(perm[:, remaining].max(axis=1) >= observed[k])
        previous = max(previous, (1 + exceed) / (1 + draws))
        adj[k] = previous
    return adj


def family_table(y, d, names: list[str]) -> list[dict]:
    """For each outcome: the difference in means, its HC2 SE, the raw p-value
    (normal) and the p-value adjusted by each method."""
    from scipy import stats
    y, d = np.asarray(y, float), np.asarray(d, int)
    t, c = y[d == 1], y[d == 0]
    diff = t.mean(axis=0) - c.mean(axis=0)
    se = np.sqrt(t.var(axis=0, ddof=1) / len(t) + c.var(axis=0, ddof=1) / len(c))
    raw = 2 * stats.norm.sf(np.abs(diff / se))
    adjusted = {m: (romano_wolf(y, d) if m == "romano_wolf" else adjust(raw, m)) for m in METHODS}
    return [dict(outcome=name, estimate=float(diff[k]), se=float(se[k]), p_raw=float(raw[k]),
                 **{f"p_{m}": float(adjusted[m][k]) for m in METHODS}) for k, name in enumerate(names)]
