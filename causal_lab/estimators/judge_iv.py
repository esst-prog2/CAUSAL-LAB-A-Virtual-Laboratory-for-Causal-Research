"""
Judge (leniency) designs (course lecture 10).

Units are assigned at random, possibly within locations, to one of K judges
whose leniency differs; the judge is the instrument for the treatment D the
judge decides. Estimators of the effect of D on Y, all with location fixed
effects W (a constant when there are no locations):

* OLS of Y on D and W (confounded by what the judge sees);
* 2SLS with one dummy per judge as instruments (many instruments: biased
  towards OLS when judges have few cases);
  This is exactly IV with the judge's leniency (the mean of D among the
  judge's cases) as the instrument: that leniency contains the unit's own D,
  so it inherits its confounding (identity checked by the tests);
* the leave-one-out leniency (the mean of D among the judge's other cases),
  the usual instrument of leniency designs, in IV with W. It is exactly JIVE1
  (Angrist, Imbens & Krueger 1999), the leave-one-out first-stage fit
  (Z pi_hat - h_i D_i) / (1 - h_i) on all judge and location dummies, because
  the judge dummies span the location dummies when each judge sits in one
  location (checked by the tests); otherwise JIVE1 is reported on its own;
* UJIVE (Kolesár's unbiased JIVE; Goldsmith-Pinkham, Hull & Kolesár 2025):
  the leave-one-out fit on judges and locations minus the leave-one-out fit
  on the locations alone, then beta = D_hat'Y / D_hat'D. It removes the bias
  JIVE has with many location effects.
The jackknife estimators use heteroskedasticity-robust standard errors, as
Goldsmith-Pinkham et al. advise when assignment is as good as random.

When judges are nested in locations the projections on the dummies are group
means, computed in closed form (the same numbers as the dense regressions,
checked by the tests, and fast with hundreds of judges).

Checks of the design: the first-stage F of the judge dummies (classical F of
the judge dummies beyond W); balance, by a
regression of each covariate on the leave-one-out leniency and W (random
assignment implies a zero slope); and average monotonicity, by the slope of D
on the leave-one-out leniency within subgroups, which should be positive in
every subgroup (Goldsmith-Pinkham et al. 2025 give a formal test; this is the
informal version the lecture describes).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from causal_lab.estimators.common import Z_95
from causal_lab.utils.i18n import LocalizedError

MIN_CASES = 2


def _dummies(codes: np.ndarray) -> np.ndarray:
    levels, inv = np.unique(codes, return_inverse=True)
    out = np.zeros((len(codes), len(levels)))
    out[np.arange(len(codes)), inv] = 1.0
    return out


def _proj(x: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fitted values of v on x and the leverages h_i (collinear columns dropped)."""
    q, r = np.linalg.qr(x)
    q = q[:, np.abs(np.diag(r)) > 1e-10 * np.abs(r).max()]
    return q @ (q.T @ v), np.sum(q ** 2, axis=1)


def _group_fit(v: np.ndarray, codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The same for x = the dummies of codes: group means and h_i = 1 / group size."""
    s = pd.Series(v).groupby(codes)
    return s.transform("mean").to_numpy(), 1.0 / s.transform("count").to_numpy()


def _loo_fit(x: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Leave-one-out fitted values of v on x: (H v - h_i v_i) / (1 - h_i)."""
    fit, h = _proj(x, v)
    return (fit - h * v) / (1 - h)


def leave_one_out_leniency(d: np.ndarray, judge: np.ndarray) -> np.ndarray:
    s = pd.Series(d).groupby(judge)
    total, count = s.transform("sum").to_numpy(), s.transform("count").to_numpy()
    return (total - d) / (count - 1)


def _within(v: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """v minus its mean within each code: the residual of v on the dummies of codes."""
    return v - pd.Series(v).groupby(codes).transform("mean").to_numpy()


def _slope_hc1(v, x1, codes) -> tuple[float, float, float] | None:
    """Coefficient on x1 of OLS(v ~ x1 + dummies of codes), its HC1 SE and normal p-value.

    Frisch-Waugh-Lovell: the coefficient's row of (X'X)^-1 X' is x1~' / x1~'x1~, with
    x1~ = x1 demeaned within codes, so the HC1 sandwich of that coefficient is
    sum(x1~^2 e^2) / (x1~'x1~)^2 * n / (n - k), k = 1 + the number of codes. The same
    numbers as statsmodels on the dense dummies (checked by the tests) without the
    n x (locations + 1) matrix. None when x1 is (almost) constant within the codes."""
    xr, vr = _within(x1, codes), _within(v, codes)
    sxx = float(xr @ xr)
    if not sxx > 1e-10 * float(x1 @ x1):
        return None
    b = float(xr @ vr) / sxx
    e = vr - b * xr
    n, k = len(v), 1 + len(np.unique(codes))
    se = float(np.sqrt(np.sum(xr ** 2 * e ** 2) * n / (n - k))) / sxx
    return b, se, float(2 * stats.norm.sf(abs(b / se)))


def _ols_slope(v, x1, codes) -> tuple[float, float, float]:
    fast = _slope_hc1(v, x1, codes)
    if fast is not None:
        return fast
    fit = sm.OLS(v, np.column_stack([x1, _dummies(codes)])).fit(cov_type="HC1")
    return float(fit.params[0]), float(fit.bse[0]), float(fit.pvalues[0])


def _robust_iv_within(y, d, codes, inst) -> tuple[float, float]:
    """_robust_iv with w = the dummies of codes, by Frisch-Waugh-Lovell: the row of
    (Z'X)^-1 Z' for d is z~' / z~'d (z~ = inst demeaned within codes), and the residual
    is y~ - beta d~, so the HC0 variance is sum(z~^2 e^2) / (z~'d)^2."""
    zr = _within(inst, codes)
    zd = float(zr @ d)
    if not float(zr @ zr) > 1e-10 * float(inst @ inst) or zd == 0:
        return _robust_iv(y, d, _dummies(codes), inst)
    beta = float(zr @ y) / zd
    e = _within(y, codes) - beta * _within(d, codes)
    return beta, float(np.sqrt(np.sum(zr ** 2 * e ** 2))) / abs(zd)


def _robust_iv(y, d, w, inst) -> tuple[float, float]:
    """Just-identified IV of y on d with exogenous w, instrument inst; HC0 SE."""
    x = np.column_stack([d, w])
    zz = np.column_stack([inst, w])
    beta = np.linalg.solve(zz.T @ x, zz.T @ y)
    e = y - x @ beta
    bread = np.linalg.inv(zz.T @ x)
    meat = (zz * e[:, None] ** 2).T @ zz
    v = bread @ meat @ bread.T
    return float(beta[0]), float(np.sqrt(v[0, 0]))


@dataclass(frozen=True)
class JudgeResult:
    estimates: pd.DataFrame
    first_stage_f: float
    balance: pd.DataFrame
    monotonicity: pd.DataFrame
    n_judges: int
    n_locations: int


def judge_iv(df: pd.DataFrame, outcome: str, treatment: str, judge: str, location: str | None = None,
             covariates: list[str] | None = None) -> JudgeResult:
    covariates = list(covariates or [])
    cols = [outcome, treatment, judge] + ([location] if location else []) + covariates
    data = df[cols].dropna().reset_index(drop=True)
    counts = data[judge].value_counts()
    data = data[data[judge].map(counts) >= MIN_CASES].reset_index(drop=True)
    y, d = data[outcome].to_numpy(float), data[treatment].to_numpy(float)
    q = data[judge].to_numpy()
    if len(np.unique(q)) < 3:
        raise LocalizedError("err.judge_few", judges=len(np.unique(q)))
    loo = leave_one_out_leniency(d, q)

    # W = the location dummies (a constant without locations); every regression on W is
    # computed within locations (Frisch-Waugh-Lovell), so the dense n x locations matrix is
    # built only for the projections of the non-nested case.
    loc_codes = data[location].to_numpy() if location else np.zeros(len(y))
    n_loc = len(np.unique(loc_codes))
    nested = bool(pd.Series(loc_codes).groupby(q).nunique().max() == 1)
    rows = [("ols", *_ols_slope(y, d, loc_codes)[:2])]
    if nested:
        # judges sit in one location each: the projections on the judge (and location) dummies are group means
        fit_full, h_full = _group_fit(d, q)
        fit_w, h_w = _group_fit(d, loc_codes)
        k = len(np.unique(q)) - n_loc
        rows.append(("tsls_dummies", *_robust_iv_within(y, d, loc_codes, fit_full)))   # (tests: = IV2SLS)
    else:
        w = _dummies(loc_codes)
        zfull = np.column_stack([w, _dummies(q)])
        fit_full, h_full = _proj(zfull, d)
        fit_w, h_w = _proj(w, d)
        k = np.linalg.matrix_rank(zfull) - np.linalg.matrix_rank(w)
        rows.append(("tsls_dummies", *_robust_iv_within(y, d, loc_codes, fit_full)))
    loo_full = (fit_full - h_full * d) / (1 - h_full)
    loo_w = (fit_w - h_w * d) / (1 - h_w)
    rss_full, rss_w = float(np.sum((d - fit_full) ** 2)), float(np.sum((d - fit_w) ** 2))
    first_f = ((rss_w - rss_full) / k) / (rss_full / (len(y) - k - n_loc))
    rows.append(("leniency_loo", *_robust_iv_within(y, d, loc_codes, loo)))
    if not nested:
        rows.append(("jive", *_robust_iv_within(y, d, loc_codes, loo_full)))   # equals leniency_loo when nested
    ujive_inst = loo_full - loo_w
    b_u = float(ujive_inst @ y / (ujive_inst @ d))
    resid = y - d * b_u
    resid = _within(resid, loc_codes)
    se_u = float(np.sqrt(np.sum(ujive_inst ** 2 * resid ** 2)) / abs(ujive_inst @ d))
    rows.append(("ujive", b_u, se_u))
    est = pd.DataFrame(rows, columns=["estimator", "estimate", "se"])
    est["ci_low"], est["ci_high"] = est["estimate"] - Z_95 * est["se"], est["estimate"] + Z_95 * est["se"]

    bal = []
    for c in covariates:
        slope, se, p = _ols_slope(data[c].to_numpy(float), loo, loc_codes)
        bal.append(dict(covariate=c, slope=slope, se=se, p_value=p))
    mono = []
    for c in covariates:
        v = data[c].to_numpy(float)
        groups = [(f"{c} = {g:g}", v == g) for g in np.unique(v)] if len(np.unique(v)) <= 2 else \
            [(f"{c} below median", v <= np.median(v)), (f"{c} above median", v > np.median(v))]
        for name, mask in groups:
            if mask.sum() < 20:
                continue
            slope, se, _ = _ols_slope(d[mask], loo[mask], loc_codes[mask])
            mono.append(dict(subgroup=name, slope=slope, se=se, p_negative=float(stats.norm.cdf(slope / se))))
    return JudgeResult(est, first_f, pd.DataFrame(bal), pd.DataFrame(mono), len(np.unique(q)), n_loc)


# ---------------------------------------------------------------- world
@dataclass(frozen=True)
class JudgeWorldConfig:
    n: int = 5000
    judges: int = 50
    locations: int = 1             # judges are split evenly across locations; assignment is random within each
    leniency_sd: float = 0.5       # spread of the judges' thresholds (first-stage strength)
    endogeneity: float = 1.0       # what the judge sees (V) also drives Y
    effect: float = 1.0
    rank_reversal: float = 0.0     # > 0: judges lenient with W = 1 are strict with W = 0 (monotonicity fails)
    seed: int = 42


def judge_world(cfg: JudgeWorldConfig) -> tuple[pd.DataFrame, dict]:
    if cfg.judges < 3 or cfg.locations < 1 or cfg.judges < cfg.locations:
        raise LocalizedError("err.judge_few", judges=cfg.judges)
    rng = np.random.default_rng(cfg.seed)
    loc_of_judge = np.arange(cfg.judges) % cfg.locations
    loc = rng.integers(0, cfg.locations, cfg.n)
    judge = np.empty(cfg.n, int)
    for l in range(cfg.locations):
        pool = np.flatnonzero(loc_of_judge == l)
        idx = np.flatnonzero(loc == l)
        judge[idx] = rng.choice(pool, len(idx))
    mu = rng.normal(0, cfg.leniency_sd, cfg.judges)
    loc_effect = rng.normal(0, 0.5, cfg.locations)
    x = rng.standard_normal(cfg.n)
    wbin = rng.binomial(1, 0.5, cfg.n)
    v = rng.standard_normal(cfg.n)
    shift = mu[judge] * np.where(wbin == 1, 1.0, 1.0 - 2 * cfg.rank_reversal)
    d = (shift + 0.5 * x + loc_effect[loc] + v > 0).astype(int)
    y = cfg.effect * d + cfg.endogeneity * v + x + loc_effect[loc] + rng.standard_normal(cfg.n)
    df = pd.DataFrame({"Y": y, "D": d, "judge": judge, "location": loc, "X": x, "W": wbin})
    return df, dict(effect=cfg.effect, monotone=bool(cfg.rank_reversal == 0))
