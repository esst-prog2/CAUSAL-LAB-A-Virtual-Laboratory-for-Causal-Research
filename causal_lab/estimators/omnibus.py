"""
The classical omnibus test for a family of outcomes, against directional summaries (course lecture 22).

The lecture's classical approaches to multiple endpoints: a multivariate
omnibus test, Hotelling's T^2 or the MANOVA F test on the vector of effect
estimates, implemented by estimating the effects in a SUR system (Zellner
1962; Davidson & MacKinnon 2004, ch. 12) and testing their joint
significance; and Bonferroni. Its problem, in the lecture's words: "the test
is non-directional (sum of squared t statistics)". It rejects when effects go
in opposite directions and cancel out, so a rejection says that something
moved, not that the treatment helped overall.

For a randomized binary treatment and K outcomes:

* Hotelling's two-sample T^2 (Hotelling 1931), pooled covariance S:
  T^2 = (n1 n0 / n) dbar' S^-1 dbar, and (n - K - 1) / (K (n - 2)) T^2 is
  F(K, n - K - 1) under normality and equal covariances.
* SUR Wald test: with the same regressors (1, D) in every equation, SUR is
  equation-by-equation OLS; the joint covariance of the K effects is
  estimated from the influence functions of the differences in means
  (robust to unequal covariances), W = tau' V^-1 tau, chi-square(K).
* Directional alternatives: the inverse-covariance-weighted index (Anderson
  2008, as in the summary-index section) with a t-test, and the smallest
  Bonferroni-adjusted p-value.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from causal_lab.estimators.summary_index import icw_weights, standardize
from causal_lab.utils.i18n import LocalizedError

TESTS = ("hotelling", "sur_wald", "index", "bonferroni")


@dataclass(frozen=True)
class OmnibusResult:
    effects: pd.DataFrame     # outcome, effect, se, t, p
    tests: pd.DataFrame       # test, statistic, p_value
    index_effect: float
    sum_t2: float


def omnibus(y, d) -> OmnibusResult:
    """y: n x K outcomes (oriented so that higher is better for the index), d: 0/1 treatment."""
    y = np.asarray(y, float)
    if y.ndim == 1:
        y = y[:, None]
    d = np.asarray(d, int)
    n, k = y.shape
    t, c = d == 1, d == 0
    n1, n0 = int(t.sum()), int(c.sum())
    if n1 < k + 2 or n0 < k + 2 or len(d) != n:
        raise LocalizedError("err.omni_config")
    tau = y[t].mean(axis=0) - y[c].mean(axis=0)
    psi = np.where(t[:, None], (y - y[t].mean(axis=0)) / n1, -(y - y[c].mean(axis=0)) / n0)
    v = psi.T @ psi
    se = np.sqrt(np.diag(v))
    tstat = tau / se
    p = 2 * stats.norm.sf(np.abs(tstat))
    sp = ((n1 - 1) * np.cov(y[t], rowvar=False).reshape(k, k) + (n0 - 1) * np.cov(y[c], rowvar=False).reshape(k, k)) / (n - 2)
    t2 = float(n1 * n0 / n * tau @ np.linalg.solve(sp, tau))
    f = (n - k - 1) / (k * (n - 2)) * t2
    w = float(tau @ np.linalg.solve(v, tau))
    z = standardize(y, d)
    index = z @ icw_weights(z, d) if k > 1 else z[:, 0]
    a, b = index[t], index[c]
    ie = float(a.mean() - b.mean())
    ise = float(np.sqrt(a.var(ddof=1) / n1 + b.var(ddof=1) / n0))
    tests = pd.DataFrame([
        ("hotelling", f, float(stats.f.sf(f, k, n - k - 1))),
        ("sur_wald", w, float(stats.chi2.sf(w, k))),
        ("index", ie / ise, float(2 * stats.norm.sf(abs(ie / ise)))),
        ("bonferroni", float(np.max(np.abs(tstat))), float(min(1.0, k * p.min()))),
    ], columns=["test", "statistic", "p_value"])
    effects = pd.DataFrame({"outcome": [f"Y{j + 1}" for j in range(k)], "effect": tau, "se": se, "t": tstat, "p": p})
    return OmnibusResult(effects, tests, ie, float(np.sum(tstat ** 2)))


# ---------------------------------------------------------------- world
@dataclass(frozen=True)
class OmnibusWorldConfig:
    """K correlated normal outcomes (common correlation `rho`) in a completely randomized
    experiment; `pattern` sets the effects in SD units: "null", "same" (all +size), "mixed"
    (alternating +size, -size), "single" (only the first, 2 x size)."""
    n: int = 400
    outcomes: int = 4
    rho: float = 0.5
    size: float = 0.15
    pattern: str = "mixed"
    seed: int = 0


def effects_of(cfg: OmnibusWorldConfig) -> np.ndarray:
    k = cfg.outcomes
    if cfg.pattern == "null":
        return np.zeros(k)
    if cfg.pattern == "same":
        return np.full(k, cfg.size)
    if cfg.pattern == "mixed":
        return np.array([cfg.size if j % 2 == 0 else -cfg.size for j in range(k)])
    if cfg.pattern == "single":
        return np.r_[2 * cfg.size, np.zeros(k - 1)]
    raise LocalizedError("err.omni_config")


def omnibus_world(cfg: OmnibusWorldConfig):
    """(y, d, effects)."""
    if cfg.n < 40 or not 2 <= cfg.outcomes <= 20 or not 0 <= cfg.rho < 1:
        raise LocalizedError("err.omni_config")
    rng = np.random.default_rng(cfg.seed)
    eff = effects_of(cfg)
    k = cfg.outcomes
    cov = np.full((k, k), cfg.rho) + (1 - cfg.rho) * np.eye(k)
    d = rng.permutation(np.r_[np.ones(cfg.n // 2, int), np.zeros(cfg.n - cfg.n // 2, int)])
    y = rng.multivariate_normal(np.zeros(k), cov, cfg.n) + d[:, None] * eff
    return y, d, eff


def omnibus_study(cfg: OmnibusWorldConfig, reps: int = 500) -> pd.DataFrame:
    """Rejection rate at 5% of each test and the mean index effect."""
    rej = {t: [] for t in TESTS}
    idx = []
    for rep in range(reps):
        y, d, _ = omnibus_world(OmnibusWorldConfig(**{**cfg.__dict__, "seed": cfg.seed + rep + 1}))
        r = omnibus(y, d)
        idx.append(r.index_effect)
        for _, row in r.tests.iterrows():
            rej[row["test"]].append(row["p_value"] < 0.05)
    out = pd.DataFrame([{"test": t, "rejection": float(np.mean(v))} for t, v in rej.items()])
    out.attrs["index_effect"] = float(np.mean(idx))
    return out
