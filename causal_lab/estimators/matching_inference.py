"""
Inference for nearest-neighbour matching with replacement (course lecture 7).

The matching estimator of the ATT with M matches,

    tau = (1/N1) sum_{D_i = 1} [ Y_i - (1/M) sum_{j in J_M(i)} Y_j ]
        = (1/N1) sum_i [ D_i - (1 - D_i) K_M(i) / M ] Y_i,

where K_M(i) counts how often control i is used, is not a smooth function of
the data: resampling changes which controls are matched and how often. The
naive bootstrap (resample, re-match) is therefore not valid (Abadie & Imbens
2008); its variance does not converge to the right limit. Valid alternatives
named in the lecture:

  * the analytical Abadie-Imbens (2006) variance, which estimates the
    conditional variances by matching within each group;
  * a weighted bootstrap that keeps the matches fixed and perturbs the
    terms of the estimator's linear representation (Otsu & Rai 2017). With the
    Abadie-Imbens (2011) representation for the ATT,

        xi_i = D_i (mu1(X_i) - mu0(X_i) - tau) + [D_i - (1 - D_i) K_M(i)/M] (Y_i - mu_{D_i}(X_i)),

    tau* - tau = (1/N1) sum_i (W_i - 1) xi_i with i.i.d. W_i of mean 1 and
    variance 1 (here exponential(1)), and mu_d fitted by least squares on X in
    each group. This is the agent's implementation of the weighted bootstrap
    idea, to be confirmed against Otsu & Rai (2017);
  * subsampling (Politis & Romano 1994): re-estimate on subsamples of size
    m << n drawn without replacement (m1 = N1^0.7 treated and the same share of
    controls) and rescale, Var(tau_n) ~ (m1 / N1) Var(tau_m).

The world is Abadie & Imbens' example: X ~ U(0, 1) in both groups, a constant
effect, Y(0) independent of X with unit variance, one match (M = 1), and N0
controls for N1 treated.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from causal_lab.utils.i18n import LocalizedError

METHODS = ("abadie_imbens", "naive_bootstrap", "weighted_bootstrap", "subsampling")


def _match_1d(x_t: np.ndarray, x_c: np.ndarray) -> np.ndarray:
    """Index of the nearest control for each treated unit (one covariate, ties to the left)."""
    order = np.argsort(x_c)
    xs = x_c[order]
    pos = np.clip(np.searchsorted(xs, x_t), 1, len(xs) - 1)
    left, right = xs[pos - 1], xs[pos]
    pick = np.where(np.abs(x_t - left) <= np.abs(right - x_t), pos - 1, pos)
    return order[pick]


def att(y_t, x_t, y_c, x_c) -> tuple[float, np.ndarray]:
    """(ATT, K: number of times each control is used) with M = 1."""
    j = _match_1d(x_t, x_c)
    return float(np.mean(y_t - y_c[j])), np.bincount(j, minlength=len(y_c)).astype(float)


def ai_se(y_t, x_t, y_c, x_c, k: np.ndarray) -> float:
    """Abadie-Imbens (2006) variance for the ATT with M = 1: conditional variances
    estimated by matching each control to its nearest other control."""
    n1 = len(y_t)
    tau = float(np.mean(y_t - y_c[_match_1d(x_t, x_c)]))
    order = np.argsort(x_c)
    xs, ys = x_c[order], y_c[order]
    nb = np.empty(len(xs), int)                     # nearest other control in the sorted order
    nb[0], nb[-1] = 1, len(xs) - 2
    mid = np.arange(1, len(xs) - 1)
    nb[mid] = np.where(xs[mid] - xs[mid - 1] <= xs[mid + 1] - xs[mid], mid - 1, mid + 1)
    s2_sorted = 0.5 * (ys - ys[nb]) ** 2
    s2 = np.empty(len(xs))
    s2[order] = s2_sorted
    d = y_t - y_c[_match_1d(x_t, x_c)]
    var = (np.sum((d - tau) ** 2) + np.sum((k ** 2 - k) * s2)) / n1 ** 2
    return float(np.sqrt(var))


def _xi(y_t, x_t, y_c, x_c, k, tau) -> np.ndarray:
    def ls(x, y):
        b = np.polyfit(x, y, 1)
        return lambda z: np.polyval(b, z)
    mu1, mu0 = ls(x_t, y_t), ls(x_c, y_c)
    xi_t = (mu1(x_t) - mu0(x_t) - tau) + (y_t - mu1(x_t))
    xi_c = -k * (y_c - mu0(x_c))
    return np.concatenate([xi_t, xi_c])


@dataclass(frozen=True)
class MatchInference:
    estimate: float
    se: dict
    ci: dict
    n_treated: int
    n_controls: int


def matching_inference(y_t, x_t, y_c, x_c, boot: int = 200, sub: int = 200, seed: int = 0,
                       alpha: float = 0.05) -> MatchInference:
    y_t, x_t, y_c, x_c = (np.asarray(a, float) for a in (y_t, x_t, y_c, x_c))
    n1, n0 = len(y_t), len(y_c)
    if n1 < 10 or n0 < 10:
        raise LocalizedError("err.minf_small")
    rng = np.random.default_rng(seed)
    tau, k = att(y_t, x_t, y_c, x_c)
    z = stats.norm.ppf(1 - alpha / 2)
    se = {"abadie_imbens": ai_se(y_t, x_t, y_c, x_c, k)}
    draws = np.empty(boot)
    for b in range(boot):                                    # naive: resample within groups, re-match
        it, ic = rng.integers(0, n1, n1), rng.integers(0, n0, n0)
        draws[b] = att(y_t[it], x_t[it], y_c[ic], x_c[ic])[0]
    se["naive_bootstrap"] = float(draws.std(ddof=1))
    xi = _xi(y_t, x_t, y_c, x_c, k, tau)
    w = rng.exponential(1.0, (boot, len(xi)))
    wdraws = tau + (w - 1) @ xi / n1
    se["weighted_bootstrap"] = float(wdraws.std(ddof=1))
    m1 = max(5, int(n1 ** 0.7))
    m0 = max(5, int(round(m1 * n0 / n1)))
    sdraws = np.empty(sub)
    for b in range(sub):
        it, ic = rng.choice(n1, m1, replace=False), rng.choice(n0, m0, replace=False)
        sdraws[b] = att(y_t[it], x_t[it], y_c[ic], x_c[ic])[0]
    se["subsampling"] = float(np.sqrt(m1 / n1) * sdraws.std(ddof=1))
    ci = {m: (tau - z * s, tau + z * s) for m, s in se.items()}
    return MatchInference(tau, se, ci, n1, n0)


# ---------------------------------------------------------------- world
@dataclass(frozen=True)
class MatchWorldConfig:
    n_treated: int = 100
    controls_per_treated: float = 1.0      # N0 / N1 (Abadie & Imbens' 1 / alpha)
    effect: float = 1.0
    seed: int = 0


def match_world(cfg: MatchWorldConfig):
    if cfg.n_treated < 10 or cfg.controls_per_treated <= 0:
        raise LocalizedError("err.minf_small")
    rng = np.random.default_rng(cfg.seed)
    n0 = max(10, int(round(cfg.n_treated * cfg.controls_per_treated)))
    x_t, x_c = rng.uniform(0, 1, cfg.n_treated), rng.uniform(0, 1, n0)
    y_t = cfg.effect + rng.normal(0, 1, cfg.n_treated) * 0.0      # Y(1) = tau, as in Abadie & Imbens (2008)
    y_c = rng.normal(0, 1, n0)                                     # Y(0) independent of X
    return y_t, x_t, y_c, x_c, cfg.effect


def inference_study(cfg: MatchWorldConfig, reps: int = 300, boot: int = 100, sub: int = 100) -> pd.DataFrame:
    """Mean SE over the simulated SD of the estimate, and 95% coverage, by method."""
    est, ses, hits = [], {m: [] for m in METHODS}, {m: [] for m in METHODS}
    for rep in range(reps):
        y_t, x_t, y_c, x_c, tau = match_world(MatchWorldConfig(**{**cfg.__dict__, "seed": cfg.seed + rep + 1}))
        r = matching_inference(y_t, x_t, y_c, x_c, boot=boot, sub=sub, seed=rep)
        est.append(r.estimate)
        for m in METHODS:
            ses[m].append(r.se[m])
            hits[m].append(r.ci[m][0] <= tau <= r.ci[m][1])
    sd = float(np.std(est, ddof=1))
    return pd.DataFrame([{"method": m, "se_over_sd": float(np.mean(ses[m]) / sd), "coverage": float(np.mean(hits[m]))}
                         for m in METHODS]).assign(true_sd=sd)
