"""
Summary indices for a family of outcomes (course lecture 22, slides 18-26).

One directional test of "the treatment moved this family of outcomes"
instead of K separate tests. The outcomes must be oriented so that the same
sign means the same direction. Four methods, as compared in the lecture:

Sum score.  Each outcome standardized by the control mean and SD; the index
    is their average; its effect is a difference in means (Neyman SE).

Inverse-covariance weighting (Anderson 2008).  Same standardization; the
    index is s_i = (1' S^-1 1)^-1 (1' S^-1 y~_i), S the covariance of the
    standardized outcomes among the controls, so redundant outcomes count
    less. The difference in means treats S as known; a bootstrap that
    re-estimates S and the standardization is reported too ("bootstrap if
    you want to be honest").

Latent outcome (the scaled index of Fu & Green, as presented in the lecture):
    the outcomes measure one latent variable eta,
        Y_ij = nu_j + lambda_j eta_i + e_ij,   eta_i = beta D_i + zeta_i,
    lambda_1 = 1 (the first outcome is the anchor: chosen before seeing the
    data, it should be the primary outcome), fitted by maximum likelihood
    given D (a one-factor MIMIC model, as lavaan's sem with fixed.x). beta is
    the latent treatment effect in units of the anchor; SE from the expected
    information. The IV loadings Cov(D, Y_j) / Cov(D, Y_1) start the fit.

Inverse regression (Zhang, Li & Ding, as presented in the lecture): regress
    D on the outcomes, D = a + gamma' Y + u. In a randomized experiment
    gamma = 0 exactly when every average effect is zero, so the Wald test of
    gamma = 0 with an HC2 covariance tests the whole family; gamma' tau (tau
    the per-outcome effects on the standardized outcomes) is the composite
    effect. No measurement model, no anchor. The chi-square (K degrees of
    freedom) p-value over-rejected in small samples here (16% at n = 50, 11%
    at n = 100 under the null, 2,000 RCT worlds with four outcomes), so the
    reported p-value is a randomization test of the same Wald statistic
    (PERMUTATIONS re-randomizations of D, seed 0), exact under the sharp null
    of no effect on any outcome; the chi-square one is kept as p_asymptotic.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import optimize, stats

from causal_lab.utils.i18n import LocalizedError

BOOT_DRAWS = 500
PERMUTATIONS = 1000
BOOT_SEED = 0


def standardize(y: np.ndarray, d: np.ndarray) -> np.ndarray:
    control = y[d == 0]
    return (y - control.mean(axis=0)) / control.std(axis=0, ddof=1)


def _diff(index: np.ndarray, d: np.ndarray) -> tuple[float, float]:
    a, b = index[d == 1], index[d == 0]
    return float(a.mean() - b.mean()), float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))


def icw_weights(z: np.ndarray, d: np.ndarray) -> np.ndarray:
    w = np.linalg.solve(np.cov(z[d == 0], rowvar=False), np.ones(z.shape[1]))
    return w / w.sum()


# --------------------------------------------------------------------------
# One-factor MIMIC model (latent outcome)
# --------------------------------------------------------------------------
def _unpack(theta, k):
    lam = np.concatenate([[1.0], theta[:k - 1]])
    beta = theta[k - 1]
    nu = theta[k:2 * k]
    log_psi = theta[2 * k]
    log_err = theta[2 * k + 1:3 * k + 1]
    return lam, beta, nu, np.exp(log_psi), np.exp(log_err)


def _negloglik(theta, y, d):
    """Negative log-likelihood (up to a constant) and its gradient."""
    n, k = y.shape
    lam, beta, nu, psi, err = _unpack(theta, k)
    sigma = psi * np.outer(lam, lam) + np.diag(err)
    sign, logdet = np.linalg.slogdet(sigma)
    if sign <= 0 or not np.isfinite(logdet):
        return 1e100, np.zeros_like(theta)
    inv = np.linalg.inv(sigma)
    resid = y - nu - np.outer(d, lam * beta)
    a = resid @ inv                                   # n x k, rows Sigma^-1 r_i
    value = 0.5 * (n * logdet + np.einsum("ij,ij->", a, resid))
    m = 0.5 * (n * inv - a.T @ a)                      # d value / d Sigma (symmetric)
    grad = np.zeros_like(theta)
    da = a.T @ d                                       # sum_i d_i Sigma^-1 r_i
    for j in range(1, k):
        grad[j - 1] = -beta * da[j] + 2 * psi * (m[j] @ lam)
    grad[k - 1] = -lam @ da
    grad[k:2 * k] = -a.sum(axis=0)
    grad[2 * k] = psi * lam @ m @ lam
    grad[2 * k + 1:] = np.diag(m) * err
    return value, grad


def latent_effect(y: np.ndarray, d: np.ndarray) -> dict:
    """ML fit of the MIMIC model; beta, its SE and the implied index weights."""
    n, k = y.shape
    cov_dy = np.array([np.cov(d, y[:, j])[0, 1] for j in range(k)])
    if abs(cov_dy[0]) < 1e-12:
        raise LocalizedError("err.index_anchor")
    lam0 = cov_dy / cov_dy[0]
    beta0 = cov_dy[0] / np.var(d, ddof=1)
    resid = y - y.mean(axis=0) - np.outer(d - d.mean(), lam0 * beta0)
    theta0 = np.concatenate([lam0[1:], [beta0], y[d == 0].mean(axis=0),
                             [np.log(max(np.var(resid[:, 0]) / 2, 1e-3))],
                             np.log(np.maximum(resid.var(axis=0) / 2, 1e-3))])
    # Log-variances bounded below at 1e-6 times the outcome variance: an outcome
    # that is (almost) the latent variable itself would otherwise drive its
    # error variance to zero (a Heywood case) and the fit to overflow.
    floor = np.log(1e-6 * y.var(axis=0).min())
    ceiling = np.log(1e3 * y.var(axis=0).max())
    bounds = [(None, None)] * (2 * k) + [(floor, ceiling)] * (k + 1)
    theta0[2 * k:] = np.clip(theta0[2 * k:], floor, ceiling)
    fit = optimize.minimize(_negloglik, theta0, args=(y, d), jac=True, method="L-BFGS-B", bounds=bounds,
                            options={"ftol": 1e-15, "gtol": 1e-9, "maxiter": 20000, "maxfun": 100000})
    theta = fit.x
    if not np.any(np.isclose(theta[2 * k:], floor)):        # interior: polish without bounds
        polish = optimize.minimize(_negloglik, theta, args=(y, d), jac=True, method="BFGS",
                                   options={"gtol": 1e-9, "maxiter": 10000})
        if np.isfinite(polish.fun) and polish.fun <= fit.fun:
            theta = polish.x
    lam, beta, nu, psi, err = _unpack(theta, k)
    se = _expected_se(lam, beta, psi, err, d)
    weights = lam / err
    boundary = bool(np.any(np.isclose(theta[2 * k:], floor)))
    return dict(beta=float(beta), se=se, loadings=lam, weights=weights / weights.sum(),
                converged=bool(fit.success), boundary=boundary)


def _expected_se(lam, beta, psi, err, d) -> float:
    """SE of beta from the expected information of the conditional model.
    Parameters: lambda_2..K, beta, nu, psi, theta (natural scale)."""
    k = len(lam)
    n = len(d)
    sigma = psi * np.outer(lam, lam) + np.diag(err)
    inv = np.linalg.inv(sigma)
    # Mean mu_i = nu + d_i beta lam; covariance sigma(lam, psi, err).
    p = (k - 1) + 1 + k + 1 + k
    info = np.zeros((p, p))
    dmu = np.zeros((n, k, p))
    for j in range(1, k):
        dmu[:, j, j - 1] = d * beta
    dmu[:, :, k - 1] = np.outer(d, lam)
    for j in range(k):
        dmu[:, j, k + j] = 1.0
    dsig = np.zeros((p, k, k))
    for j in range(1, k):
        e = np.zeros(k)
        e[j] = 1.0
        dsig[j - 1] = psi * (np.outer(e, lam) + np.outer(lam, e))
    dsig[2 * k] = np.outer(lam, lam)
    for j in range(k):
        dsig[2 * k + 1 + j, j, j] = 1.0
    info += np.einsum("nja,jk,nkb->ab", dmu, inv, dmu)
    a = np.einsum("jk,akl->ajl", inv, dsig)
    info += 0.5 * n * np.einsum("ajl,blj->ab", a, a)
    cov = np.linalg.inv(info)
    return float(np.sqrt(cov[k - 1, k - 1]))


# --------------------------------------------------------------------------
# Inverse regression
# --------------------------------------------------------------------------
def _wald(x: np.ndarray, xtx_inv: np.ndarray, h: np.ndarray, d: np.ndarray) -> np.ndarray:
    """HC2 Wald statistics of the outcome coefficients for each column of d."""
    coef = xtx_inv @ x.T @ d                           # p x B
    resid = d - x @ coef
    w = resid ** 2 / (1 - h)[:, None]
    out = np.empty(d.shape[1])
    for b in range(d.shape[1]):
        cov = (xtx_inv @ ((x * w[:, b][:, None]).T @ x) @ xtx_inv)[1:, 1:]
        g = coef[1:, b]
        out[b] = g @ np.linalg.solve(cov, g)
    return out


def inverse_regression(z: np.ndarray, d: np.ndarray, draws: int = PERMUTATIONS, seed: int = BOOT_SEED) -> dict:
    n, k = z.shape
    x = np.column_stack([np.ones(n), z])
    xtx_inv = np.linalg.inv(x.T @ x)
    h = ((x @ xtx_inv) * x).sum(axis=1)
    gamma = (xtx_inv @ x.T @ d)[1:]
    wald = float(_wald(x, xtx_inv, h, d[:, None])[0])
    rng = np.random.default_rng(seed)
    # the permuted treatments in blocks of columns, drawn in the same order (an n x draws
    # matrix and two copies took about 480 MB at 20,000 units)
    exceed, block = 0, max(1, int(2e6 // max(1, n)))
    for start in range(0, draws, block):
        perm = np.column_stack([rng.permutation(d) for _ in range(min(block, draws - start))])
        exceed += int(np.sum(_wald(x, xtx_inv, h, perm) >= wald - 1e-12))
    p_perm = float((1 + exceed) / (draws + 1))
    tau = z[d == 1].mean(axis=0) - z[d == 0].mean(axis=0)
    return dict(gamma=gamma, wald=wald, df=k, p_asymptotic=float(stats.chi2.sf(wald, k)), p_value=p_perm,
                draws=draws, composite=float(gamma @ tau), weights=gamma / np.abs(gamma).sum())


# --------------------------------------------------------------------------
# All four
# --------------------------------------------------------------------------
@dataclass
class IndexResult:
    table: pd.DataFrame            # method, estimate, se, statistic, p_value
    weights: pd.DataFrame          # outcome x method: shares summing to one (inverse regression: |shares|)
    n: int
    draws: int


def summary_indices(df: pd.DataFrame, outcomes: list[str], treatment: str, draws: int = BOOT_DRAWS,
                    seed: int = BOOT_SEED) -> IndexResult:
    if len(outcomes) < 2:
        raise LocalizedError("err.index_outcomes")
    data = df[outcomes + [treatment]].dropna()
    d = data[treatment].to_numpy(float)
    if set(np.unique(d)) != {0.0, 1.0}:
        raise LocalizedError("err.mediation_binary_treatment", column=treatment)
    y = data[outcomes].to_numpy(float)
    z = standardize(y, d)
    n, k = z.shape
    rows = []

    est, se = _diff(z.mean(axis=1), d)
    rows.append(dict(method="sum_score", estimate=est, se=se, statistic=est / se,
                     p_value=float(2 * stats.norm.sf(abs(est / se)))))
    w = icw_weights(z, d)
    est, se = _diff(z @ w, d)
    rows.append(dict(method="icw", estimate=est, se=se, statistic=est / se,
                     p_value=float(2 * stats.norm.sf(abs(est / se)))))
    rng = np.random.default_rng(seed)
    boot = []
    while len(boot) < draws:
        i = rng.integers(0, n, n)
        if len(np.unique(d[i])) < 2:
            continue
        zb = standardize(y[i], d[i])
        boot.append(_diff(zb @ icw_weights(zb, d[i]), d[i])[0])
    se_b = float(np.std(boot, ddof=1))
    rows.append(dict(method="icw_bootstrap", estimate=est, se=se_b, statistic=est / se_b,
                     p_value=float(2 * stats.norm.sf(abs(est / se_b)))))
    lat = latent_effect(y, d)
    rows.append(dict(method="latent", estimate=lat["beta"], se=lat["se"], statistic=lat["beta"] / lat["se"],
                     p_value=float(2 * stats.norm.sf(abs(lat["beta"] / lat["se"])))))
    inv = inverse_regression(z, d)
    rows.append(dict(method="inverse_regression", estimate=inv["composite"], se=np.nan, statistic=inv["wald"],
                     p_value=inv["p_value"]))
    rows.append(dict(method="inverse_regression_chi2", estimate=inv["composite"], se=np.nan,
                     statistic=inv["wald"], p_value=inv["p_asymptotic"]))
    weights = pd.DataFrame({"outcome": outcomes, "sum_score": np.full(k, 1 / k), "icw": w,
                            "latent": lat["weights"], "inverse_regression": inv["weights"]})
    return IndexResult(pd.DataFrame(rows), weights, n, len(boot))
