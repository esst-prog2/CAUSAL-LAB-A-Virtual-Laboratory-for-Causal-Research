"""
Nearest-neighbour matching, the choices of lecture 7: how many neighbours,
calipers, which distance, bias correction, and how to check balance.

ATT by matching each treated unit, with replacement, to its M nearest
controls (all controls tied with the M-th within TIE_TOLERANCE are kept and
share the weight 1 / number of matches, as R Matching with ties = TRUE).

* Distance: Mahalanobis on the covariates; the estimated propensity score
  (logit, matched on the score itself); or "genetic" weights in the spirit of
  GenMatch (Diamond & Sekhon 2013): a diagonal weight per covariate on the
  Mahalanobis coordinates, chosen by an evolutionary search (scipy's
  differential evolution) to minimize the largest absolute standardized
  difference after matching. GenMatch itself maximizes the smallest p-value of
  t and Kolmogorov-Smirnov balance tests, and its genetic optimizer differs:
  the weights found here are not GenMatch's.
* Caliper c (as R Matching): a control may be matched only if every covariate
  (the score, for propensity matching) is within c standard deviations of the
  treated unit's; treated units with no such control are dropped, which
  changes the estimand to the ATT of the treated kept.
* Bias correction (Abadie & Imbens 2011): Y0hat_i = mean of the matches' Y +
  mu0(X_i) - mean of mu0 at the matches, mu0 a regression of Y on the
  covariates among the controls used, weighted by use (R Matching, BiasAdjust).
* Standard error: Abadie & Imbens (2006) for the ATT, with sigma^2 of each unit
  from its nearest other unit of the same group in the matching metric
  (Var.calc = 1). It ignores that the propensity score or the genetic weights
  were estimated (Abadie & Imbens 2016 for the score: conservative there).
  With a caliper the SE here is that of the treated kept. R Matching instead
  divides by the number of all treated units, the dropped ones included, each
  adding est^2 (its Rmatch code: iot.t, YCAUS = 0); R_CALIPER_SE = True
  reproduces that exactly for one matching variable, and to about 1e-3 with
  several covariates (a further difference in R's C code was not traced).

Balance after matching, per covariate: the standardized difference (treated
SD), a paired t-test, and the equivalence test of Hartman & Hidalgo (2018):
two one-sided tests that the standardized difference lies in (-delta, delta),
i.e. the 90% CI inside the range; the smallest delta for which balance is
established at 5% is also reported. A non-significant t-test is not evidence of
balance (Imai, King & Stuart 2008: the "balance test fallacy").

Equal to R Matching 4.10.15 Match(estimand = "ATT", M, caliper, BiasAdjust,
Weight = 2 or Weight.matrix, ties = TRUE, Var.calc = 1) on reference data
(tests/test_course_match_options.py): estimates and treated dropped to 1e-8 in
every case, standard errors to 1e-8 without a caliper.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import optimize, stats

from causal_lab.estimators.common import Z_95
from causal_lab.estimators.matching import _mahalanobis_coordinates
from causal_lab.utils.i18n import LocalizedError, Msg

TIE_TOLERANCE = 1e-5          # R Matching's distance.tolerance
METRICS = ("mahalanobis", "pscore", "genetic")
EQUIVALENCE_DELTA = 0.2       # in treated SDs; agent's default, to be confirmed
GENETIC_ITER = 12
GENETIC_POP = 6
CHUNK = 2000
CHUNK_CELLS = 4_000_000   # at most this many row x candidate x covariate cells per block (32 MB a temporary)
R_CALIPER_SE = False      # True reproduces R Matching's SE with a caliper (see the docstring)


# ---------------------------------------------------------------- core
def _pscore(d: np.ndarray, x: np.ndarray) -> np.ndarray:
    fit = sm.Logit(d, sm.add_constant(x, has_constant="add")).fit(disp=0)
    return np.asarray(fit.predict(sm.add_constant(x, has_constant="add")))


def _chunk(candidates: int, dims: int) -> int:
    """Rows per block: CHUNK, fewer when the candidates are many (each row is computed on its
    own, so the block size does not change the result; 2,000 rows x 10,000 controls x 3
    covariates took about 1.5 GB)."""
    return max(1, min(CHUNK, CHUNK_CELLS // max(1, candidates * dims)))


def _matches(z: np.ndarray, raw: np.ndarray, t_idx: np.ndarray, c_idx: np.ndarray, m: int,
             caliper: float | None, sd: np.ndarray) -> list[np.ndarray]:
    """For each treated unit, the indices of its matched controls (empty if none within the caliper)."""
    out = []
    zc, rc = z[c_idx], raw[c_idx]
    chunk = _chunk(len(c_idx), z.shape[1])
    for start in range(0, len(t_idx), chunk):
        rows = t_idx[start:start + chunk]
        dist = ((z[rows][:, None, :] - zc[None, :, :]) ** 2).sum(axis=2)        # squared, as R Matching
        far = (np.abs(raw[rows][:, None, :] - rc[None, :, :]) > caliper * sd[None, None, :]).any(axis=2) \
            if caliper is not None else None
        if far is not None:
            dist[far] = np.inf             # only controls within the caliper are candidates
        k = min(m, dist.shape[1])
        kth = np.partition(dist, k - 1, axis=1)[:, k - 1:k]
        chosen = np.isfinite(dist) & (dist <= kth + TIE_TOLERANCE)
        enough = np.isfinite(dist).sum(axis=1) >= k        # fewer than M controls within the caliper: dropped (R)
        rows_i, cols_j = np.nonzero(chosen & enough[:, None])
        split = np.searchsorted(rows_i, np.arange(1, len(rows)))
        out.extend(c_idx[cols] for cols in np.split(cols_j, split))
    return out


def _sigma2(y: np.ndarray, z: np.ndarray, group: np.ndarray) -> np.ndarray:
    """Var.calc = 1: half the squared difference with the nearest other unit of the group (ties averaged)."""
    out = np.zeros(len(y))
    zg = z[group]
    chunk = _chunk(len(group), z.shape[1])
    for start in range(0, len(group), chunk):
        rows = group[start:start + chunk]
        dist = ((z[rows][:, None, :] - zg[None, :, :]) ** 2).sum(axis=2)
        dist[np.arange(len(rows)), np.arange(start, start + len(rows))] = np.inf
        near = dist <= dist.min(axis=1, keepdims=True) + TIE_TOLERANCE
        yg = y[group]
        cnt = near.sum(axis=1) + 1                        # the unit and its tied nearest neighbours
        s1 = near @ yg + y[rows]
        s2 = near @ yg ** 2 + y[rows] ** 2
        out[rows] = (s2 - s1 ** 2 / cnt) / (cnt - 1)      # their sample variance, as R (ties included)
    return out


@dataclass(frozen=True)
class MatchFit:
    att: float
    se: float
    n_treated: int               # treated kept (within the caliper)
    n_dropped: int
    n_controls_used: int
    weights: np.ndarray          # weight of each unit in the matched comparison (treated 1, controls K)
    pairs: list                  # (treated index, matched control indices)


def nn_att(y, d, x, m: int = 1, caliper: float | None = None, bias_adjust: bool = True,
           metric: str = "mahalanobis", genetic_weights: np.ndarray | None = None) -> MatchFit:
    y, d, x = np.asarray(y, float), np.asarray(d, int), np.asarray(x, float).reshape(len(y), -1)
    if metric not in METRICS:
        raise LocalizedError("err.match_metric", value=metric, allowed=", ".join(METRICS))
    if m < 1:
        raise LocalizedError("err.match_m")
    t_idx, c_idx = np.flatnonzero(d == 1), np.flatnonzero(d == 0)
    if len(c_idx) < 2 or len(t_idx) < 1:
        raise LocalizedError("err.matching_two_controls")
    if metric == "pscore":
        raw = _pscore(d, x)[:, None]
        z = raw / raw.std(ddof=1)          # one dimension: scaling does not change the matches
    else:
        raw = x
        z = _mahalanobis_coordinates(x)
        if metric == "genetic":
            w = np.ones(x.shape[1]) if genetic_weights is None else np.asarray(genetic_weights, float)
            z = z * np.sqrt(w)[None, :]
    sd = raw.std(axis=0)                  # population SD, as R Matching's ecaliper
    matches = _matches(z, raw, t_idx, c_idx, m, caliper, sd)
    kept = [(t, j) for t, j in zip(t_idx, matches) if len(j)]
    if not kept:
        raise LocalizedError("err.match_caliper_empty", caliper=caliper)
    k, kk = np.zeros(len(y)), np.zeros(len(y))
    y_match, x_match = [], []
    for t, j in kept:
        k[j] += 1 / len(j)
        kk[j] += 1 / len(j) ** 2
        y_match.append(y[j].mean())
        x_match.append(x[j].mean(axis=0))
    t_kept = np.array([t for t, _ in kept])
    y0 = np.array(y_match)
    if bias_adjust:
        used = np.flatnonzero(k > 0)
        root = np.sqrt(k[used])
        design = np.column_stack([np.ones(len(used)), x[used]])
        beta = np.linalg.lstsq(design * root[:, None], y[used] * root, rcond=None)[0]
        mu = lambda rows: np.column_stack([np.ones(len(rows)), rows]) @ beta
        y0 = y0 + mu(x[t_kept]) - mu(np.array(x_match))
    tau = y[t_kept] - y0
    att = float(tau.mean())
    n1 = len(t_kept)
    sigma2 = _sigma2(y, z, c_idx)
    var = (np.sum((tau - att) ** 2) + np.sum(((k ** 2 - kk) * sigma2)[c_idx])) / n1 ** 2
    if R_CALIPER_SE and len(t_idx) > n1:     # R Matching's convention, for the reference test only
        var = (np.sum((tau - att) ** 2) + (len(t_idx) - n1) * att ** 2
               + np.sum(((k ** 2 - kk) * sigma2)[c_idx])) / len(t_idx) ** 2
    weights = k.copy()
    weights[t_kept] = 1.0
    return MatchFit(att, float(np.sqrt(var)), n1, len(t_idx) - n1, int((k > 0).sum()), weights, kept)


# ---------------------------------------------------------------- balance
def balance(x: np.ndarray, names: list[str], d: np.ndarray, fit: MatchFit | None,
            delta: float = EQUIVALENCE_DELTA) -> pd.DataFrame:
    """Per covariate: standardized difference, t-test p-value, 90% CI, equivalence at delta."""
    x, d = np.asarray(x, float).reshape(len(d), -1), np.asarray(d, int)
    t_all, c_all = np.flatnonzero(d == 1), np.flatnonzero(d == 0)
    rows = []
    for j, name in enumerate(names):
        sd = float(np.std(x[t_all, j], ddof=1))
        sd = sd if sd > 0 else 1.0
        if fit is None:                    # before matching: Welch difference of means
            a, b = x[t_all, j], x[c_all, j]
            diff = (a.mean() - b.mean()) / sd
            se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)) / sd
            dof = len(a) + len(b) - 2
        else:                              # after: paired differences, treated minus its matches
            pd_ = np.array([x[t, j] - x[c, j].mean() for t, c in fit.pairs]) / sd
            diff, se, dof = pd_.mean(), pd_.std(ddof=1) / np.sqrt(len(pd_)), len(pd_) - 1
        tq = stats.t.ppf(0.95, max(dof, 1))
        lo, hi = diff - tq * se, diff + tq * se
        p_t = float(2 * stats.t.sf(abs(diff / se), max(dof, 1))) if se > 0 else float("nan")
        p_eq = float(max(stats.t.sf((diff + delta) / se, max(dof, 1)), stats.t.cdf((diff - delta) / se, max(dof, 1)))) \
            if se > 0 else float("nan")
        rows.append(dict(covariate=name, std_diff=float(diff), p_ttest=p_t, ci90_low=float(lo), ci90_high=float(hi),
                         p_equivalence=p_eq, smallest_delta=float(max(abs(lo), abs(hi))),
                         equivalent=bool(max(abs(lo), abs(hi)) < delta)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- genetic weights
def genetic_weights(y, d, x, m: int = 1, caliper: float | None = None, seed: int = 0,
                    maxiter: int = GENETIC_ITER, popsize: int = GENETIC_POP) -> np.ndarray:
    """Diagonal weights (on Mahalanobis coordinates) minimizing the largest |standardized difference|."""
    y, d, x = np.asarray(y, float), np.asarray(d, int), np.asarray(x, float).reshape(len(y), -1)
    t_idx = np.flatnonzero(d == 1)
    sd = x[t_idx].std(axis=0, ddof=1)
    sd[sd == 0] = 1.0

    z0 = _mahalanobis_coordinates(x)
    sd_c = x.std(axis=0)
    c_idx = np.flatnonzero(d == 0)

    def loss(logw):
        matches = _matches(z0 * np.sqrt(np.exp(logw))[None, :], x, t_idx, c_idx, m, caliper, sd_c)
        kept = [(t, j) for t, j in zip(t_idx, matches) if len(j)]
        if not kept:
            return 1e6
        diff = np.mean([x[t] - x[j].mean(axis=0) for t, j in kept], axis=0)
        return float(np.max(np.abs(diff) / sd)) + 1e-3 * (len(t_idx) - len(kept)) / len(t_idx)

    k = x.shape[1]
    res = optimize.differential_evolution(loss, [(-3.0, 3.0)] * k, seed=seed, maxiter=maxiter, popsize=popsize,
                                          tol=1e-6, polish=False, init="latinhypercube", x0=np.zeros(k))
    return np.exp(res.x) if res.fun <= loss(np.zeros(k)) else np.ones(k)


# ---------------------------------------------------------------- everything
@dataclass(frozen=True)
class MatchOptionsResult:
    table: pd.DataFrame          # one row per variant
    balance: pd.DataFrame        # chosen variant: before / after per covariate
    weights: np.ndarray | None   # genetic weights when used
    delta: float


def match_options(df: pd.DataFrame, outcome: str, treatment: str, covariates: list[str], m: int = 1,
                  caliper: float | None = None, metric: str = "mahalanobis", bias_adjust: bool = True,
                  delta: float = EQUIVALENCE_DELTA, seed: int = 0) -> MatchOptionsResult:
    if not covariates:
        raise LocalizedError("err.needs_covariate", method=Msg("method.matching"))
    data = df[[outcome, treatment] + list(covariates)].dropna()
    y, d = data[outcome].to_numpy(float), data[treatment].to_numpy(int)
    x = data[list(covariates)].to_numpy(float)
    gw = genetic_weights(y, d, x, m, caliper, seed) if metric == "genetic" else None
    variants = [("chosen", m, caliper, metric, bias_adjust)]
    for v in (("m1", 1, None, "mahalanobis", True), ("m1_raw", 1, None, "mahalanobis", False),
              ("m4", 4, None, "mahalanobis", True), ("caliper", 1, 0.25, "mahalanobis", True),
              ("pscore", 1, None, "pscore", True)):
        if v[1:] != (m, caliper, metric, bias_adjust):
            variants.append(v)
    rows, chosen = [], None
    for name, mv, cv, metv, bav in variants:
        try:
            fit = nn_att(y, d, x, mv, cv, bav, metv, gw if metv == "genetic" else None)
        except LocalizedError:
            continue
        if name == "chosen":
            chosen = fit
        bal = balance(x, list(covariates), d, fit, delta)
        rows.append(dict(variant=name, metric=metv, m=mv, caliper=np.nan if cv is None else cv, bias_adjust=bav,
                         estimate=fit.att, se=fit.se, ci_low=fit.att - Z_95 * fit.se, ci_high=fit.att + Z_95 * fit.se,
                         n_treated=fit.n_treated, n_dropped=fit.n_dropped, controls_used=fit.n_controls_used,
                         max_abs_std_diff=float(bal["std_diff"].abs().max())))
    if chosen is None:
        raise LocalizedError("err.match_caliper_empty", caliper=caliper)
    before = balance(x, list(covariates), d, None, delta).add_suffix("_before").rename(
        columns={"covariate_before": "covariate"})
    after = balance(x, list(covariates), d, chosen, delta)
    return MatchOptionsResult(pd.DataFrame(rows), before.merge(after, on="covariate"), gw, delta)
