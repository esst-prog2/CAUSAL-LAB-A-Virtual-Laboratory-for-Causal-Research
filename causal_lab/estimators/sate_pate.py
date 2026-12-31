"""
Sample and population average treatment effects (course lecture 5).

A completely randomized experiment on a sample S of N units, N1 treated, drawn
at random without replacement from a population U of M units. The difference
in means tau_hat is unbiased for the sample effect SATE given S, and for the
population effect PATE over samples. Its variances (Imbens & Rubin 2015,
ch. 6; the lecture's slides 17-21):

    Var_D[tau_hat | S] = s1^2 / N1 + s0^2 / N0 - s_tau^2 / N          (design)
    Var[SATE]          = (1 - N / M) sigma_tau^2 / N                  (sampling)
    Var[tau_hat]       = sigma1^2 / N1 + sigma0^2 / N0 - sigma_tau^2 / M,

with s^2 the sample variances of the potential outcomes and of the unit
effects in S, sigma^2 the same in U (M - 1 denominators). As M grows the total
variance is the lecture's sigma1^2 / N1 + sigma0^2 / N0. The Neyman estimator
V = s1_hat^2 / N1 + s0_hat^2 / N0 drops the unidentified s_tau^2 term: it is
unbiased for the variance around the PATE of an infinite population and
conservative for the SATE, exactly so when the effect is constant. It equals
the HC2 regression variance (Samii & Aronow 2012).

Two tighter estimators of the design variance for inference on the SATE:
* "correlation 1": s_tau^2 >= (s1 - s0)^2, so V - (s1_hat - s0_hat)^2 / N is
  still conservative (Imbens & Rubin 2015, ch. 6);
* Aronow, Green & Lee (2014): the largest covariance of Y(1) and Y(0) given
  their marginals is the comonotone one (treated and control quantiles paired
  in order), which gives the sharp bound
      Var_D <= (s1^2 N0 / N1 + s0^2 N1 / N0 + 2 s10_max) / N.
  The plug-in uses the two empirical quantile functions; its divisor-N
  covariance is scaled by N / (N - 1) to match the M - 1 convention. In the
  population the sharp bound is never above the correlation-1 one; the
  plug-in is capped at it so that sampling noise cannot reverse the order.

Lin's (2013) estimator, the coefficient of D in the regression of Y on D, the
centred covariates and their interactions with D, with HC2 SEs, is computed for
comparison.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from causal_lab.estimators.common import Z_95
from causal_lab.utils.i18n import LocalizedError

DRAWS = 2000
SEED = 0


def _check(y, d) -> tuple[np.ndarray, np.ndarray]:
    y, d = np.asarray(y, float), np.asarray(d, float)
    if not np.isin(d, (0.0, 1.0)).all() or min(d.sum(), (1 - d).sum()) < 2:
        raise LocalizedError("err.sate_arms")
    return y, d.astype(bool)


def comonotone_cov(a: np.ndarray, b: np.ndarray) -> float:
    """Covariance (divisor: the coupling's mass) of the comonotone coupling of two empirical distributions."""
    a, b = np.sort(np.asarray(a, float)), np.sort(np.asarray(b, float))
    cuts = np.union1d(np.arange(1, len(a) + 1) / len(a), np.arange(1, len(b) + 1) / len(b))
    width = np.diff(np.concatenate([[0.0], cuts]))
    mid = cuts - width / 2
    qa = a[np.minimum((mid * len(a)).astype(int), len(a) - 1)]
    qb = b[np.minimum((mid * len(b)).astype(int), len(b) - 1)]
    return float(np.sum(width * qa * qb) - a.mean() * b.mean())


def variance_estimates(y, d) -> dict:
    """tau_hat and the Neyman, correlation-1 and Aronow-Green-Lee variance estimates."""
    y, t = _check(y, d)
    y1, y0 = y[t], y[~t]
    n1, n0 = len(y1), len(y0)
    n = n1 + n0
    s1, s0 = y1.std(ddof=1), y0.std(ddof=1)
    neyman = s1 ** 2 / n1 + s0 ** 2 / n0
    corr1 = neyman - (s1 - s0) ** 2 / n
    s10 = comonotone_cov(y1, y0) * n / (n - 1)
    agl = (s1 ** 2 * n0 / n1 + s0 ** 2 * n1 / n0 + 2 * s10) / n
    return dict(estimate=float(y1.mean() - y0.mean()), neyman=float(neyman), corr1=float(max(corr1, 0.0)),
                agl=float(max(min(agl, corr1), 0.0)), n=n, n1=n1, n0=n0, s1=float(s1), s0=float(s0))


def lin_hc2(y, d, x) -> tuple[float, float]:
    """Lin (2013): Y on D, centred X and D x centred X; coefficient of D with its HC2 SE."""
    y, t = _check(y, d)
    x = np.asarray(x, float).reshape(len(y), -1)
    xc = x - x.mean(axis=0)
    dd = t.astype(float)
    design = np.column_stack([np.ones(len(y)), dd, xc, dd[:, None] * xc])
    q, r = np.linalg.qr(design)
    beta = np.linalg.solve(r, q.T @ y)
    e = y - design @ beta
    h = np.sum(q ** 2, axis=1)
    rinv = np.linalg.inv(r)
    bread = rinv @ rinv.T
    meat = (design * (e ** 2 / (1 - h))[:, None]).T @ design
    v = bread @ meat @ bread
    return float(beta[1]), float(np.sqrt(v[1, 1]))


def sample_table(y, d, x=None) -> pd.DataFrame:
    """The page's experiment: one estimate, several variance estimates and what each is valid for."""
    v = variance_estimates(y, d)
    rows = [("neyman", v["estimate"], v["neyman"]), ("corr1", v["estimate"], v["corr1"]),
            ("agl", v["estimate"], v["agl"])]
    if x is not None and np.asarray(x).size:
        b, se = lin_hc2(y, d, x)
        rows.append(("lin_hc2", b, se ** 2))
    out = pd.DataFrame(rows, columns=["variance", "estimate", "var"])
    out["se"] = np.sqrt(out["var"])
    out["ci_low"], out["ci_high"] = out["estimate"] - Z_95 * out["se"], out["estimate"] + Z_95 * out["se"]
    return out.drop(columns="var")


# ---------------------------------------------------------------- world
@dataclass(frozen=True)
class SatePateConfig:
    population: int = 10000       # M; the population is drawn once from the seed
    n: int = 200                  # sample size N
    treated_share: float = 0.5
    effect: float = 1.0
    heterogeneity: float = 1.0    # SD of the unit effects
    correlation: float = 0.0      # correlation of the unit effect with Y(0)
    skewed: bool = False          # unit effects from a centred exponential instead of a normal
    draws: int = DRAWS
    seed: int = 42


@dataclass(frozen=True)
class SatePateResult:
    variances: pd.DataFrame       # component, theory, simulated
    coverage: pd.DataFrame        # estimator, mean_variance, cover_sate, cover_pate
    estimates: np.ndarray         # tau_hat by draw
    sates: np.ndarray             # SATE by draw
    pate: float
    draws: int


def population(cfg: SatePateConfig) -> pd.DataFrame:
    if not (cfg.population >= cfg.n >= 4 and 0 < cfg.treated_share < 1):
        raise LocalizedError("err.sate_sizes")
    n1 = int(round(cfg.treated_share * cfg.n))
    if min(n1, cfg.n - n1) < 2:
        raise LocalizedError("err.sate_arms")
    rng = np.random.default_rng(cfg.seed)
    x = rng.standard_normal(cfg.population)
    y0 = x + rng.standard_normal(cfg.population)
    z0 = (y0 - y0.mean()) / y0.std()
    rho = float(np.clip(cfg.correlation, -1, 1))
    noise = rng.exponential(1.0, cfg.population) - 1.0 if cfg.skewed else rng.standard_normal(cfg.population)
    tau = cfg.effect + cfg.heterogeneity * (rho * z0 + np.sqrt(1 - rho ** 2) * noise)
    return pd.DataFrame({"X": x, "Y0": y0, "Y1": y0 + tau})


def simulate(cfg: SatePateConfig) -> SatePateResult:
    pop = population(cfg)
    m, n = len(pop), cfg.n
    n1 = int(round(cfg.treated_share * n))
    n0 = n - n1
    y0, y1, x = pop["Y0"].to_numpy(), pop["Y1"].to_numpy(), pop["X"].to_numpy()
    tau = y1 - y0
    pate = float(tau.mean())
    rng = np.random.default_rng(cfg.seed + 1)
    est, sate, vdesign = np.empty(cfg.draws), np.empty(cfg.draws), np.empty(cfg.draws)
    vs = {k: np.empty(cfg.draws) for k in ("neyman", "corr1", "agl", "lin_hc2")}
    lin = np.empty(cfg.draws)
    for r in range(cfg.draws):
        s = rng.choice(m, n, replace=False)
        d = np.zeros(n, bool)
        d[rng.choice(n, n1, replace=False)] = True
        a1, a0, ts = y1[s], y0[s], tau[s]
        y = np.where(d, a1, a0)
        sate[r] = ts.mean()
        vdesign[r] = a1.var(ddof=1) / n1 + a0.var(ddof=1) / n0 - ts.var(ddof=1) / n
        v = variance_estimates(y, d)
        est[r] = v["estimate"]
        for k in ("neyman", "corr1", "agl"):
            vs[k][r] = v[k]
        lin[r], se = lin_hc2(y, d, x[s])
        vs["lin_hc2"][r] = se ** 2
    sig1, sig0, sigt = y1.var(ddof=1), y0.var(ddof=1), tau.var(ddof=1)
    variances = pd.DataFrame([
        ("design", float(np.mean(vdesign)), float(np.mean((est - sate) ** 2))),
        ("sampling", (1 - n / m) * sigt / n, float(np.var(sate, ddof=1))),
        ("total", sig1 / n1 + sig0 / n0 - sigt / m, float(np.var(est, ddof=1))),
        ("total_infinite", sig1 / n1 + sig0 / n0, np.nan),
    ], columns=["component", "theory", "simulated"])
    rows = []
    for k, centre in (("neyman", est), ("corr1", est), ("agl", est), ("lin_hc2", lin)):
        half = Z_95 * np.sqrt(vs[k])
        rows.append(dict(estimator=k, mean_variance=float(np.mean(vs[k])),
                         cover_sate=float(np.mean(np.abs(centre - sate) <= half)),
                         cover_pate=float(np.mean(np.abs(centre - pate) <= half))))
    rows.append(dict(estimator="lin_actual", mean_variance=float(np.var(lin, ddof=1)), cover_sate=np.nan,
                     cover_pate=np.nan))
    return SatePateResult(variances, pd.DataFrame(rows), est, sate, pate, cfg.draws)
