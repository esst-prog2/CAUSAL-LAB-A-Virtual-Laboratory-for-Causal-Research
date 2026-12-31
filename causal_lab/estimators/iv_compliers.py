"""
Who are the compliers, and the control function (course lecture 9).

Complier profile (binary Z and D, Z as good as randomly assigned, monotonicity).
The compliers cannot be singled out, but the means of their covariates are
identified. With pi_c = E[D | Z = 1] - E[D | Z = 0], pi_a = P(D = 1 | Z = 0)
(always-takers) and pi_n = P(D = 0 | Z = 1) (never-takers),

    E[X | complier] = (E[X] - E[X | D = 1, Z = 0] pi_a - E[X | D = 0, Z = 1] pi_n) / pi_c

(Marbach & Hangartner 2020; the lecture slide says "Marbach and Hainmueller").
Abadie's (2003) kappa weights, kappa = 1 - D(1 - Z) / P(Z = 0) - (1 - D) Z / P(Z = 1),
give the same number as E[kappa X] / E[kappa]: the two are equal in every
sample (checked by the tests). The always-takers' and never-takers' means are
E[X | D = 1, Z = 0] and E[X | D = 0, Z = 1]. The compliers' mean potential
outcomes are (Imbens & Rubin 1997)

    E[Y(1) | complier] = (E[YD | Z = 1] - E[YD | Z = 0]) / pi_c,
    E[Y(0) | complier] = (E[Y(1 - D) | Z = 0] - E[Y(1 - D) | Z = 1]) / pi_c,

whose difference is the Wald estimate. Standard errors by bootstrap (units
resampled).

Control function. Fit the first stage D = Z'pi + X'g + v, keep the residual
v_hat and regress Y on D, X and v_hat. In the linear model the coefficient on D
is algebraically the 2SLS estimate (checked by the tests); its OLS standard
error ignores that v_hat is estimated, so the standard error here is a
bootstrap of both stages. The t-test on v_hat is the regression form of the
Durbin-Wu-Hausman test of exogeneity of D (Hausman 1978), valid under its null
with a robust (HC1) standard error. With a binary D a probit first stage and
its generalized residual (Wooldridge 2015) give a non-linear control function:
consistent for the ATE when the errors are jointly normal with a constant
effect, but, as the lecture says, more sensitive to misspecification of the
first stage than 2SLS; the simulated world below shows it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from linearmodels.iv import IV2SLS
from scipy import stats

from causal_lab.estimators.common import Z_95
from causal_lab.utils.i18n import LocalizedError

DRAWS = 500
SEED = 0
MIN_SHARE = 1e-6


# ---------------------------------------------------------------- complier profile
def _binary(v, name: str) -> np.ndarray:
    v = np.asarray(v, float)
    if not np.isin(v, (0.0, 1.0)).all() or len(np.unique(v)) < 2:
        raise LocalizedError("err.compliers_binary", column=name)
    return v


def _profile_point(x: np.ndarray, y: np.ndarray | None, d: np.ndarray, z: np.ndarray) -> dict:
    """x: n x k covariates. Returns shares, means per type, compliers' potential outcomes."""
    z1, z0 = z == 1, z == 0
    if z1.sum() == 0 or z0.sum() == 0:
        raise LocalizedError("err.compliers_binary", column="Z")
    pi_a, pi_n = d[z0].mean(), 1 - d[z1].mean()
    pi_c = 1 - pi_a - pi_n
    if pi_c <= MIN_SHARE:
        raise LocalizedError("err.compliers_share", share=pi_c)
    a, nv = z0 & (d == 1), z1 & (d == 0)
    mean_a = x[a].mean(axis=0) if a.any() else np.full(x.shape[1], np.nan)
    mean_n = x[nv].mean(axis=0) if nv.any() else np.full(x.shape[1], np.nan)
    sample = x.mean(axis=0)
    complier = (sample - np.nan_to_num(mean_a) * pi_a - np.nan_to_num(mean_n) * pi_n) / pi_c
    out = dict(pi_c=pi_c, pi_a=pi_a, pi_n=pi_n, sample=sample, complier=complier, always=mean_a, never=mean_n)
    if y is not None:
        y1 = ((y * d)[z1].mean() - (y * d)[z0].mean()) / pi_c
        y0 = ((y * (1 - d))[z0].mean() - (y * (1 - d))[z1].mean()) / pi_c
        out.update(y1=y1, y0=y0, late=y1 - y0)
    return out


def kappa(d, z) -> np.ndarray:
    """Abadie's (2003) kappa weights (no covariates in the instrument's assignment)."""
    d, z = np.asarray(d, float), np.asarray(z, float)
    p1 = z.mean()
    return 1 - d * (1 - z) / (1 - p1) - (1 - d) * z / p1


def kappa_means(x, d, z) -> np.ndarray:
    k = kappa(d, z)
    x = np.asarray(x, float).reshape(len(k), -1)
    return (k[:, None] * x).sum(axis=0) / k.sum()


@dataclass(frozen=True)
class ComplierProfile:
    covariates: pd.DataFrame     # per covariate: means by type, SEs, complier / sample ratio
    shares: pd.DataFrame         # complier, always-taker, never-taker shares with SEs
    outcomes: pd.DataFrame       # E[Y(1) | C], E[Y(0) | C], LATE with SEs
    draws: int


def complier_profile(df: pd.DataFrame, outcome: str | None, treatment: str, instrument: str,
                     covariates: list[str], draws: int = DRAWS, seed: int = SEED) -> ComplierProfile:
    cols = [treatment, instrument] + list(covariates) + ([outcome] if outcome else [])
    data = df[cols].dropna()
    d, z = _binary(data[treatment], treatment), _binary(data[instrument], instrument)
    x = data[list(covariates)].to_numpy(float) if covariates else np.zeros((len(data), 0))
    y = data[outcome].to_numpy(float) if outcome else None
    point = _profile_point(x, y, d, z)
    rng = np.random.default_rng(seed)
    boots, n = [], len(d)
    for _ in range(draws):
        i = rng.integers(0, n, n)
        try:
            boots.append(_profile_point(x[i], None if y is None else y[i], d[i], z[i]))
        except LocalizedError:
            continue

    def se(key, j=None):
        vals = np.array([b[key] if j is None else b[key][j] for b in boots], float)
        vals = vals[np.isfinite(vals)]
        return float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan")

    rows = []
    for j, name in enumerate(covariates):
        rows.append(dict(covariate=name, sample=point["sample"][j], complier=point["complier"][j],
                         complier_se=se("complier", j), always=point["always"][j], always_se=se("always", j),
                         never=point["never"][j], never_se=se("never", j),
                         ratio=point["complier"][j] / point["sample"][j]
                         if x[:, j].min() >= 0 and point["sample"][j] > 0 else np.nan))   # for non-negative X only
    shares = pd.DataFrame([dict(type=t, share=point[k], se=se(k))
                           for t, k in (("complier", "pi_c"), ("always", "pi_a"), ("never", "pi_n"))])
    outcomes = pd.DataFrame([dict(quantity=q, estimate=point[q], se=se(q),
                                  ci_low=point[q] - Z_95 * se(q), ci_high=point[q] + Z_95 * se(q))
                             for q in ("y1", "y0", "late")]) if y is not None else pd.DataFrame()
    return ComplierProfile(pd.DataFrame(rows), shares, outcomes, len(boots))


# ---------------------------------------------------------------- control function
def _design(*blocks) -> np.ndarray:
    return np.column_stack([np.ones(len(blocks[0]))] + [np.asarray(b, float).reshape(len(blocks[0]), -1)
                                                         for b in blocks])


def _cf_point(y, d, zs, xs, probit: bool, start=None, effect_only: bool = False):
    """(effect, coefficient on the control, its HC1 t-statistic, probit coefficients).

    The bootstrap draws need the effect only: their second stage is a least-squares
    solve (the same coefficient as statsmodels' fit, without its HC1 covariance), and
    their probit starts from the full sample's coefficients (start)."""
    first = _design(zs, xs)
    gamma = None
    if probit:
        fit = sm.Probit(d, first).fit(disp=0, start_params=start)
        gamma = fit.params
        index = first @ gamma
        phi, cdf = stats.norm.pdf(index), np.clip(stats.norm.cdf(index), 1e-12, 1 - 1e-12)
        control = d * phi / cdf - (1 - d) * phi / (1 - cdf)          # generalized residual
    else:
        control = d - first @ np.linalg.lstsq(first, d, rcond=None)[0]
    if effect_only:
        return float(np.linalg.lstsq(_design(d, xs, control), y, rcond=None)[0][1]), None, None, gamma
    second = sm.OLS(y, _design(d, xs, control)).fit(cov_type="HC1")
    return float(second.params[1]), float(second.params[-1]), float(second.tvalues[-1]), gamma


@dataclass(frozen=True)
class ControlFunctionResult:
    table: pd.DataFrame          # rows: 2sls, cf_linear, cf_probit (binary D), exogeneity test
    draws: int


def control_function(df: pd.DataFrame, outcome: str, treatment: str, instruments: list[str],
                     controls: list[str] | None = None, draws: int = DRAWS, seed: int = SEED) -> ControlFunctionResult:
    controls = list(controls or [])
    data = df[[outcome, treatment] + list(instruments) + controls].dropna().astype(float)
    y, d = data[outcome].to_numpy(), data[treatment].to_numpy()
    zs = data[list(instruments)].to_numpy()
    xs = data[controls].to_numpy() if controls else np.zeros((len(y), 0))
    if len(y) <= zs.shape[1] + xs.shape[1] + 3:
        raise LocalizedError("err.iv_too_few", n=len(y), minimum=zs.shape[1] + xs.shape[1] + 4)
    exog = sm.add_constant(data[controls], has_constant="add")
    tsls = IV2SLS(data[outcome], exog, data[[treatment]], data[list(instruments)]).fit(cov_type="robust")
    binary = bool(np.isin(d, (0.0, 1.0)).all())
    kinds = ["linear"] + (["probit"] if binary else [])
    point = {k: _cf_point(y, d, zs, xs, k == "probit") for k in kinds}
    rng = np.random.default_rng(seed)
    boots = {k: [] for k in kinds}
    n = len(y)
    for _ in range(draws):
        i = rng.integers(0, n, n)
        for k in kinds:
            try:
                boots[k].append(_cf_point(y[i], d[i], zs[i], xs[i], k == "probit", start=point[k][3],
                                          effect_only=True)[0])
            except (np.linalg.LinAlgError, ValueError, Exception):     # noqa: BLE001 - separation in a draw
                continue
    rows = [dict(estimator="2sls", estimate=float(tsls.params[treatment]), se=float(tsls.std_errors[treatment]),
                 ci_low=float(tsls.conf_int().loc[treatment, "lower"]),
                 ci_high=float(tsls.conf_int().loc[treatment, "upper"]),
                 p_value=float(tsls.pvalues[treatment]))]
    for k in kinds:
        est = point[k][0]
        se = float(np.std(boots[k], ddof=1)) if len(boots[k]) > 1 else float("nan")
        rows.append(dict(estimator=f"cf_{k}", estimate=est, se=se, ci_low=est - Z_95 * se, ci_high=est + Z_95 * se,
                         p_value=float(2 * stats.norm.sf(abs(est / se))) if se > 0 else float("nan")))
    coef, t = point["linear"][1], point["linear"][2]
    rows.append(dict(estimator="exogeneity", estimate=coef, se=abs(coef / t) if t else float("nan"),
                     ci_low=np.nan, ci_high=np.nan, p_value=float(2 * stats.norm.sf(abs(t)))))
    return ControlFunctionResult(pd.DataFrame(rows), min(len(b) for b in boots.values()))


# ---------------------------------------------------------------- world
@dataclass(frozen=True)
class ComplierWorldConfig:
    n: int = 2000
    strength: float = 1.0          # effect of Z on the latent index of D
    selection_on_x: float = 1.0    # X raises the chance of taking D: always-takers have high X
    endogeneity: float = 1.0       # the first-stage error V enters Y
    effect: float = 1.0
    heterogeneity: float = 0.0     # effect = effect + heterogeneity * X
    skewed: int = 0                # 1: V is a centred chi-square(1) / sqrt(2) instead of normal
    seed: int = 42


def complier_world(cfg: ComplierWorldConfig) -> tuple[pd.DataFrame, dict]:
    """D(z) = 1[strength z + selection X + V > strength / 2]; monotone by construction."""
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n
    x = rng.standard_normal(n)
    w = rng.binomial(1, 0.5, n).astype(float)        # a second, binary covariate
    v = (rng.chisquare(1, n) - 1) / np.sqrt(2) if cfg.skewed else rng.standard_normal(n)
    z = rng.binomial(1, 0.5, n)
    index = cfg.selection_on_x * x + 0.5 * w + v - cfg.strength / 2
    d1, d0 = (index + cfg.strength > 0).astype(int), (index > 0).astype(int)
    d = np.where(z == 1, d1, d0)
    beta = cfg.effect + cfg.heterogeneity * x
    y0 = x + w + cfg.endogeneity * v + rng.standard_normal(n)
    y = y0 + beta * d
    complier = (d1 == 1) & (d0 == 0)
    truth = dict(complier_share=float(complier.mean()), always_share=float(d0.mean()),
                 never_share=float((1 - d1).mean()),
                 complier_x=float(x[complier].mean()), complier_w=float(w[complier].mean()),
                 always_x=float(x[d0 == 1].mean()), never_x=float(x[d1 == 0].mean()),
                 late=float(beta[complier].mean()), ate=float(beta.mean()),
                 complier_y0=float(y0[complier].mean()), complier_y1=float((y0 + beta)[complier].mean()))
    return pd.DataFrame({"Y": y, "D": d, "Z": z, "X": x, "W": w}), truth
