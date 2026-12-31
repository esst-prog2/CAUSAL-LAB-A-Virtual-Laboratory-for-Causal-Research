"""
Placebo test of the exclusion restriction in a zero-first-stage group (course lecture 10).

The lecture: "find a setting in which the first stage should not operate; check
whether the reduced-form effect is still present; if so, suggestive of an
exclusion violation." Formalized by van Kippersluis & Rietveld (2018).

Model, instrument Z, treatment D, outcome Y, groups G = 1 (instrument moves D)
and G = 0 (it cannot, e.g. a population the policy does not reach):

    D = pi Z 1[G = 1] + v,        Y = beta D + gamma Z + u.

In G = 0 the first stage is zero, so the reduced form of Y on Z there estimates
the direct effect gamma. The test is the t-test of gamma = 0 in G = 0 (HC1),
reported with the first stage in G = 0 as a check that it is indeed zero.

If gamma is the same in both groups, the 2SLS estimate in G = 1, which is
beta + gamma / pi, can be corrected: 2SLS of (Y - gamma_hat Z) on D. The two
groups are independent samples, so the variance adds the uncertainty of
gamma_hat times (d beta / d gamma)^2 = 1 / pi_hat^2 (the "local-to-zero" use of
Conley, Hansen & Rossi 2012 with the prior centred on gamma_hat, as in van
Kippersluis & Rietveld). Without a zero-first-stage group, Conley et al.'s
union of 2SLS intervals over gamma in [-delta, delta] gives a sensitivity
interval for a stated maximal direct effect delta.

The correction needs two untestable conditions: the first stage in G = 0 is
truly zero (else the reduced form there mixes beta pi_0 into gamma_hat), and the
direct effect is the same in both groups.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from causal_lab.utils.i18n import LocalizedError

Z95 = float(stats.norm.ppf(0.975))


def _ols_slope(y: np.ndarray, z: np.ndarray) -> tuple[float, float]:
    """Slope of y on (1, z) with its HC1 standard error."""
    x = np.column_stack([np.ones_like(z), z])
    xtx_inv = np.linalg.inv(x.T @ x)
    b = xtx_inv @ x.T @ y
    e = y - x @ b
    n = len(y)
    meat = (x * e[:, None] ** 2).T @ x
    v = xtx_inv @ meat @ xtx_inv * n / (n - 2)
    return float(b[1]), float(np.sqrt(v[1, 1]))


def _iv_slope(y: np.ndarray, d: np.ndarray, z: np.ndarray) -> tuple[float, float, float, float]:
    """Just-identified 2SLS of y on d with instrument z (constant included): estimate, HC1 SE,
    first-stage slope and its HC1 SE."""
    zc, dc = z - z.mean(), d - d.mean()
    pi = float(zc @ dc / (zc @ zc))
    beta = float(zc @ (y - y.mean()) / (zc @ dc))
    a = y.mean() - beta * d.mean()
    e = y - a - beta * d
    n = len(y)
    se = float(np.sqrt(np.sum(zc ** 2 * e ** 2) / (zc @ dc) ** 2 * n / (n - 2)))
    _, pi_se = _ols_slope(d, z)
    return beta, se, pi, pi_se


@dataclass(frozen=True)
class ExclusionResult:
    table: pd.DataFrame       # estimator, estimate, se, ci_low, ci_high
    gamma: float              # reduced form in the zero-first-stage group
    gamma_se: float
    gamma_p: float
    fs_zero: float            # first stage in that group (should be 0)
    fs_zero_p: float
    fs: float                 # first stage in the instrumented group
    fs_f: float
    n_zero: int
    n_main: int


def exclusion_test(y, d, z, g, delta: float = 0.0) -> ExclusionResult:
    """g = 1 marks units whose treatment the instrument can move, g = 0 the zero-first-stage
    group. delta >= 0 is the maximal direct effect for the Conley et al. union-of-intervals row."""
    y, d, z = (np.asarray(v, float) for v in (y, d, z))
    g = np.asarray(g, int)
    main, zero = g == 1, g == 0
    if main.sum() < 20 or zero.sum() < 20 or delta < 0:
        raise LocalizedError("err.ivx_config")
    if np.std(z[main]) == 0 or np.std(z[zero]) == 0:
        raise LocalizedError("err.ivx_config")
    gamma, gamma_se = _ols_slope(y[zero], z[zero])
    fs0, fs0_se = _ols_slope(d[zero], z[zero])
    beta, se, pi, pi_se = _iv_slope(y[main], d[main], z[main])
    if abs(pi) < 1e-10:
        raise LocalizedError("err.ivx_weak")
    corrected, c_se, _, _ = _iv_slope(y[main] - gamma * z[main], d[main], z[main])
    c_se = float(np.sqrt(c_se ** 2 + gamma_se ** 2 / pi ** 2))
    rows = [("tsls", beta, se, beta - Z95 * se, beta + Z95 * se),
            ("corrected", corrected, c_se, corrected - Z95 * c_se, corrected + Z95 * c_se)]
    if delta > 0:
        lows, highs = [], []
        for gm in np.linspace(-delta, delta, 41):
            b, s, _, _ = _iv_slope(y[main] - gm * z[main], d[main], z[main])
            lows.append(b - Z95 * s)
            highs.append(b + Z95 * s)
        rows.append(("conley_union", np.nan, np.nan, float(min(lows)), float(max(highs))))
    table = pd.DataFrame(rows, columns=["estimator", "estimate", "se", "ci_low", "ci_high"])
    return ExclusionResult(table, gamma, gamma_se, float(2 * stats.norm.sf(abs(gamma / gamma_se))), fs0,
                           float(2 * stats.norm.sf(abs(fs0 / fs0_se))), pi, float((pi / pi_se) ** 2),
                           int(zero.sum()), int(main.sum()))


# ---------------------------------------------------------------- world
@dataclass(frozen=True)
class ExclusionWorldConfig:
    """Continuous instrument, confounder U in D and Y. `zero_share` of units form the group
    where the instrument cannot move D (up to `zero_group_first_stage`, a violation)."""
    n: int = 2000
    zero_share: float = 0.3
    first_stage: float = 0.5           # pi in G = 1
    effect: float = 1.0                # beta
    direct: float = 0.2                # gamma, the exclusion violation (G = 1)
    direct_gap: float = 0.0            # gamma in G = 0 minus gamma in G = 1 (0: homogeneous)
    zero_group_first_stage: float = 0.0
    confounding: float = 1.0
    seed: int = 0


def exclusion_world(cfg: ExclusionWorldConfig):
    """(y, d, z, g, beta)."""
    if cfg.n < 100 or not 0.05 <= cfg.zero_share <= 0.95 or cfg.first_stage == 0:
        raise LocalizedError("err.ivx_config")
    rng = np.random.default_rng(cfg.seed)
    g = (rng.uniform(size=cfg.n) >= cfg.zero_share).astype(int)
    z = rng.standard_normal(cfg.n)
    u = rng.standard_normal(cfg.n)
    pi = np.where(g == 1, cfg.first_stage, cfg.zero_group_first_stage)
    d = pi * z + cfg.confounding * u + rng.standard_normal(cfg.n)
    gamma = np.where(g == 1, cfg.direct, cfg.direct + cfg.direct_gap)
    y = cfg.effect * d + gamma * z + cfg.confounding * u + rng.standard_normal(cfg.n)
    return y, d, z, g, float(cfg.effect)


def exclusion_study(cfg: ExclusionWorldConfig, reps: int = 300, delta: float = 0.0) -> dict:
    """Bias, RMSE and coverage of 2SLS and of the corrected estimator; rejection rate of the
    placebo test at 5%; coverage of the Conley union when delta > 0."""
    est = {"tsls": [], "corrected": []}
    cover = {"tsls": [], "corrected": [], "conley_union": []}
    reject, leak = [], []
    for rep in range(reps):
        y, d, z, g, beta = exclusion_world(ExclusionWorldConfig(**{**cfg.__dict__, "seed": cfg.seed + rep + 1}))
        r = exclusion_test(y, d, z, g, delta)
        reject.append(r.gamma_p < 0.05)
        leak.append(r.fs_zero_p < 0.05)
        for _, row in r.table.iterrows():
            if row["estimator"] in est:
                est[row["estimator"]].append(row["estimate"] - beta)
            cover[row["estimator"]].append(row["ci_low"] <= beta <= row["ci_high"])
    out = {"placebo_rejects": float(np.mean(reject)), "zero_fs_rejects": float(np.mean(leak))}
    for k, v in est.items():
        v = np.asarray(v)
        out[f"{k}_bias"] = float(v.mean())
        out[f"{k}_rmse"] = float(np.sqrt(np.mean(v ** 2)))
        out[f"{k}_cover"] = float(np.mean(cover[k]))
    out["conley_cover"] = float(np.mean(cover["conley_union"])) if cover["conley_union"] else float("nan")
    return out
