"""
Counterfactuals from a factor model (course lecture 15, slides 15-20).

Both estimators impute the untreated outcome of the treated observations
under the interactive fixed-effects model

    Y_it(0) = mu + alpha_i + xi_t + lambda_i' f_t + e_it,

which lets units respond differently to common shocks (heterogeneous trends);
plain TWFE is the case without factors. Y is a periods x units matrix and
`observed` marks the untreated observations (D_it = 0) used for the fit.

Generalized synthetic control (Xu 2017), rank r fixed.
  1. On the never-treated units, which are fully observed, fit the two-way
     fixed effects and r factors. For a balanced panel without covariates the
     least-squares fit is closed form: the fixed effects are the row and column
     means, and F (normalized F'F / T = I) and the loadings are the leading r
     singular vectors of the double-demeaned matrix (Bai 2009).
  2. For each treated unit, regress its pre-treatment outcomes net of mu + xi_t
     on a constant (its fixed effect alpha_i) and the factors f_t of those
     periods: the loadings lambda_i.
  3. Impute Y_it(0) = mu + xi_t + alpha_i + lambda_i' f_t after adoption.
  r is chosen by leave-one-period-out cross-validation on the treated units'
  pre-treatment outcomes (each period held out in turn, the loadings
  re-estimated without it), from r = 0 (then the estimator is the
  two-way-fixed-effects imputation, i.e. DiD) to R_MAX, keeping the r with the
  smallest mean squared prediction error, as gsynth does.

Matrix completion with nuclear-norm penalty (Athey, Bayati, Doudchenko,
Imbens & Khosravi 2021), no fixed rank.
      min over (L, alpha, xi) of  1/|O| ||P_O(Y - L - alpha 1' - 1 xi')||_F^2 + lambda ||L||_*,
  the fixed effects unpenalized and ||L||_* the sum of singular values. Solved
  by soft-impute: fill the unobserved cells with the current fit, take the
  fixed effects as row and column means of the filled matrix and L as the
  double-demeaned filled matrix with its singular values shrunk by
  lambda |O| / 2. Each step lowers the objective (majorization-minimization).
  lambda = infinity gives L = 0 and the two-way-fixed-effects imputation.
  lambda is chosen by cross-validation: N_LAMBDA values on a geometric grid
  from the smallest lambda giving L = 0 down to LAMBDA_FLOOR times it;
  CV_FOLDS times, 20% of the observed cells are held out at random, the path
  is fitted on the rest (warm starts, tolerance CV_TOL), and the lambda with
  the smallest held-out mean squared error is kept. The path stops once the
  mean held-out error has risen PATIENCE grid points in a row past its
  minimum (a speed choice: the small penalties need ten times more
  iterations, and in noisy data the error only rises there; it gives the
  same lambda as the full grid whenever the error curve has a single dip).

The effect of each treated observation is Y_it - Y_it(0); the ATT averages
them. Inference is done by the callers: placebo standard error with one
treated unit (as for synthetic DiD), unit bootstrap with many. In each
placebo or bootstrap draw r and lambda stay at the values chosen on the
data (gsynth keeps r fixed in its bootstrap too), which keeps the draws fast
and ignores the uncertainty of the choice.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from causal_lab.estimators.common import estimate_row
from causal_lab.utils.i18n import LocalizedError, Msg

R_MAX = 5
BOOT_DRAWS = 200
BOOT_SEED = 0
N_LAMBDA = 30
LAMBDA_FLOOR = 1e-3
PATIENCE = 3
CV_TOL = 1e-7
CV_FOLDS = 5
CV_SEED = 0
MAX_ITER = 5000
TOL = 1e-9


# --------------------------------------------------------------------------
# Generalized synthetic control (interactive fixed effects, rank r)
# --------------------------------------------------------------------------
def control_factors(y_co: np.ndarray, r: int) -> tuple[np.ndarray, np.ndarray]:
    """Time effects xi (including mu) and factors F (T x r, F'F/T = I) from the
    fully observed controls y_co (periods x controls)."""
    n_periods = y_co.shape[0]
    xi = y_co.mean(axis=1)
    resid = y_co - xi[:, None] - y_co.mean(axis=0)[None, :] + y_co.mean()
    if r == 0:
        return xi, np.zeros((n_periods, 0))
    u = np.linalg.svd(resid, full_matrices=False)[0]
    return xi, u[:, :r] * np.sqrt(n_periods)


def _loading_design(factors_pre: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(factors_pre)), factors_pre])


def _loo_errors(target: np.ndarray, design: np.ndarray) -> np.ndarray:
    """Leave-one-out prediction errors of an OLS fit, e_i / (1 - h_ii)."""
    q, _ = np.linalg.qr(design)
    hat = (q ** 2).sum(axis=1)
    resid = target - q @ (q.T @ target)
    return resid / (1 - hat)


def gsynth_max_rank(n_pre_min: int, n_controls: int, n_periods: int) -> int:
    """Largest r for which every treated unit's loadings (r + 1 parameters with
    its fixed effect) can be cross-validated, and the controls carry r factors."""
    return max(0, min(R_MAX, n_pre_min - 2, n_controls - 1, n_periods - 1))


def gsynth_impute(y: np.ndarray, observed: np.ndarray, controls: np.ndarray, r: int) -> np.ndarray:
    """Y(0) for every cell: the fitted model for the controls, and the imputed
    counterfactual for the other units (estimated from their untreated cells)."""
    xi, factors = control_factors(y[:, controls], r)
    y0 = np.empty_like(y, dtype=float)
    full = _loading_design(factors)
    # Units with the same untreated periods (an adoption cohort) share the
    # design, so their loadings come from one least-squares solve.
    patterns, group = np.unique(observed.T, axis=0, return_inverse=True)
    for g, pre in enumerate(patterns):
        cols = np.flatnonzero(group.ravel() == g)
        coef = np.linalg.lstsq(full[pre], y[np.ix_(pre, cols)] - xi[pre, None], rcond=None)[0]
        y0[:, cols] = xi[:, None] + full @ coef
    return y0


def gsynth_cv(y: np.ndarray, observed: np.ndarray, controls: np.ndarray) -> tuple[int, np.ndarray]:
    """(r, mspe by r): leave-one-period-out cross-validation on the treated units."""
    treated = np.flatnonzero(~controls)
    r_max = gsynth_max_rank(int(observed[:, treated].sum(axis=0).min()), int(controls.sum()), y.shape[0])
    mspe = np.full(r_max + 1, np.nan)
    for r in range(r_max + 1):
        xi, factors = control_factors(y[:, controls], r)
        errors = [_loo_errors(y[observed[:, i], i] - xi[observed[:, i]],
                              _loading_design(factors[observed[:, i]])) for i in treated]
        mspe[r] = float(np.mean(np.concatenate(errors) ** 2))
    # Smallest r within rounding of the minimum: without noise every r above the
    # true one fits the held-out periods exactly too.
    best = np.nanmin(mspe)
    return int(np.flatnonzero(mspe <= best + 1e-9 * max(best, np.var(y))).min()), mspe


# --------------------------------------------------------------------------
# Matrix completion (nuclear norm)
# --------------------------------------------------------------------------
def _double_demean(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    row, col, grand = z.mean(axis=1), z.mean(axis=0), z.mean()
    effects = row[:, None] + col[None, :] - grand
    return z - effects, effects


def _shrink(z: np.ndarray, threshold: float) -> np.ndarray:
    """Singular value soft-thresholding, U max(S - threshold, 0) V'. Computed
    from the eigen-decomposition of the small Gram matrix A A' (A = z or z',
    whichever is wide), as U diag((s - threshold) / s) U' A over the kept s:
    the same matrix as from the SVD, about three times faster on a 30 x 500
    panel. Squaring costs relative accuracy eps (s_max / s)^2 on a singular
    value s, and every kept s exceeds the threshold, which the lambda grid
    keeps above 1e-3 s_max of the residual (mc_cv), so at most about 2e-10."""
    tall = z.shape[0] > z.shape[1]
    a = z.T if tall else z
    w, u = np.linalg.eigh(a @ a.T)
    s = np.sqrt(np.clip(w, 0.0, None))
    keep = s > threshold
    if not keep.any():
        return np.zeros_like(z)
    uk = u[:, keep]
    out = (uk * ((s[keep] - threshold) / s[keep])) @ (uk.T @ a)
    return out.T if tall else out


def mc_objective(y: np.ndarray, observed: np.ndarray, fit: np.ndarray, low_rank: np.ndarray,
                 lam: float) -> float:
    resid = np.where(observed, y - fit, 0.0)
    nuclear = np.linalg.svd(low_rank, compute_uv=False).sum() if low_rank.any() else 0.0
    return float((resid ** 2).sum() / observed.sum() + lam * nuclear)


def mc_fit(y: np.ndarray, observed: np.ndarray, lam: float, start: np.ndarray | None = None,
           max_iter: int = MAX_ITER, tol: float = TOL) -> tuple[np.ndarray, np.ndarray, int]:
    """(fit = fixed effects + L, L, iterations) of the penalized problem."""
    threshold = lam * observed.sum() / 2
    fit = np.where(observed, y, np.nanmean(np.where(observed, y, np.nan))) if start is None else start
    scale = max(1.0, float(np.abs(y[observed]).max()))
    low_rank = np.zeros_like(fit)
    for it in range(1, max_iter + 1):
        filled = np.where(observed, y, fit)
        centred, effects = _double_demean(filled)
        low_rank = _shrink(centred, threshold)
        new_fit = effects + low_rank
        change = float(np.abs(new_fit - fit)[~observed].max()) if (~observed).any() else 0.0
        fit = new_fit
        if change < tol * scale:
            return fit, low_rank, it
    return fit, low_rank, max_iter


def lambda_max(y: np.ndarray, observed: np.ndarray) -> float:
    """Smallest lambda for which L = 0 solves the problem (two-way fit, then
    2 sigma_max(P_O(residual)) / |O|)."""
    fit, _, _ = mc_fit(y, observed, np.inf)
    resid = np.where(observed, y - fit, 0.0)
    return float(2 * np.linalg.svd(resid, compute_uv=False)[0] / observed.sum())


def mc_cv(y: np.ndarray, observed: np.ndarray, folds: int = CV_FOLDS, n_lambda: int = N_LAMBDA,
          seed: int = CV_SEED) -> tuple[float, np.ndarray, np.ndarray]:
    """(lambda, grid, held-out MSE by lambda)."""
    top = lambda_max(y, observed)
    grid = top * np.geomspace(1.0, LAMBDA_FLOOR, n_lambda)
    rng = np.random.default_rng(seed)
    splits = []
    for _ in range(folds):
        held = observed & (rng.random(y.shape) < 0.2)
        train = observed & ~held
        # Every row and column keeps a training cell, so the fixed effects stay identified.
        held &= train.any(axis=0)[None, :] & train.any(axis=1)[:, None]
        if not held.any():                             # small panel: hold out one cell instead
            eligible = observed & (observed.sum(axis=0) > 1)[None, :] & (observed.sum(axis=1) > 1)[:, None]
            if not eligible.any():
                raise LocalizedError("err.mc_cv_small")
            held = np.zeros_like(observed)
            held.flat[rng.choice(np.flatnonzero(eligible))] = True
        splits.append((observed & ~held, held))
    starts = [None] * folds
    loss = np.full(n_lambda, np.nan)
    for k, lam in enumerate(grid):                     # warm starts down the path
        errors = []
        for f, (train, held) in enumerate(splits):
            starts[f] = mc_fit(y, train, lam, start=starts[f], tol=CV_TOL)[0]
            errors.append(float(((y - starts[f])[held] ** 2).mean()))
        loss[k] = np.mean(errors)
        best = int(np.nanargmin(loss))
        if k - best >= PATIENCE:
            break
    return float(grid[int(np.nanargmin(loss))]), grid, loss


# --------------------------------------------------------------------------
# Effects
# --------------------------------------------------------------------------
@dataclass
class FactorFit:
    y0: np.ndarray                 # periods x units, imputed untreated outcomes
    att: float
    tuning: float                  # r for gsynth, lambda for matrix completion
    rank: int                      # number of factors used (non-zero singular values for MC)


def att_from(y: np.ndarray, observed: np.ndarray, y0: np.ndarray) -> float:
    return float((y - y0)[~observed].mean())


def gsynth(y: np.ndarray, observed: np.ndarray, r: int | None = None) -> FactorFit:
    controls = observed.all(axis=0)
    if r is None:
        r = gsynth_cv(y, observed, controls)[0]
    y0 = gsynth_impute(y, observed, controls, r)
    return FactorFit(y0, att_from(y, observed, y0), float(r), int(r))


def matrix_completion(y: np.ndarray, observed: np.ndarray, lam: float | None = None) -> FactorFit:
    if lam is None:
        lam = mc_cv(y, observed)[0]
    fit, low_rank, _ = mc_fit(y, observed, lam)
    singular = np.linalg.svd(low_rank, compute_uv=False)
    rank = int((singular > 1e-8 * max(1.0, singular[0] if len(singular) else 0)).sum())
    return FactorFit(fit, att_from(y, observed, fit), float(lam), rank)


def block_observed(n_periods: int, n_units: int, n_treated: int, n_pre: int) -> np.ndarray:
    """Untreated cells of a block design: treated units (last) from period n_pre on."""
    observed = np.ones((n_periods, n_units), dtype=bool)
    observed[n_pre:, n_units - n_treated:] = False
    return observed


def placebo_se(y: np.ndarray, n_treated: int, n_pre: int, estimate, draws: int = 200,
               seed: int = 0) -> tuple[float, int]:
    """Placebo standard error (as for synthetic DiD): n_treated controls drawn at
    random play the treated, `estimate(y_controls, observed)` is re-run on the
    controls only; SD of the draws. y has the controls first."""
    n_co = y.shape[1] - n_treated
    if n_co <= n_treated + 1:
        return float("nan"), 0
    y_co = y[:, :n_co]
    observed = block_observed(y.shape[0], n_co, n_treated, n_pre)
    rng = np.random.default_rng(seed)
    values = [estimate(y_co[:, rng.permutation(n_co)], observed) for _ in range(draws)]
    return float(np.std(values, ddof=1) * np.sqrt((draws - 1) / draws)), draws


# --------------------------------------------------------------------------
# Staggered adoption (many treated units)
# --------------------------------------------------------------------------
@dataclass
class FactorEstimate:
    att: float
    se: float
    ci_low: float
    ci_high: float
    p_value: float
    tuning: float
    rank: int
    n_units: int
    n_treated: int
    n_dropped: int                 # treated units without enough untreated periods
    draws: int


def _inference(att: float, values: list[float]) -> tuple[float, float, float, float]:
    se = float(np.std(values, ddof=1)) if len(values) > 1 else float("nan")
    if not np.isfinite(se) or se == 0:
        return se, float("nan"), float("nan"), float("nan")
    z = stats.norm.ppf(0.975)
    return se, float(att - z * se), float(att + z * se), float(2 * stats.norm.sf(abs(att / se)))


def factor_staggered(df: pd.DataFrame, outcome_col: str = "Y", unit_col: str = "unit", time_col: str = "period",
                     treatment_col: str = "D", draws: int = BOOT_DRAWS,
                     seed: int = BOOT_SEED) -> dict[str, FactorEstimate]:
    """Generalized synthetic control and matrix completion on a staggered panel
    (binary absorbing treatment), with a unit bootstrap: units are drawn with
    replacement, r and lambda stay at their values on the data, and draws
    without a treated or with too few never-treated units are redrawn.
    gsynth needs at least two never-treated units and keeps the treated units
    with at least two untreated periods (its cross-validation leaves one out);
    matrix completion keeps every unit with an untreated period."""
    from causal_lab.estimators.staggered_did import _wide
    y, periods, first, _ = _wide(df, outcome_col, unit_col, time_col, treatment_col)
    y = y.T                                                 # periods x units
    observed = periods[:, None] < first[None, :]
    n_untreated = observed.sum(axis=0)
    treated = ~observed.all(axis=0)
    if not treated.any():
        raise LocalizedError("err.imputation_no_treated")
    rng = np.random.default_rng(seed)
    out = {}

    def run(keep, fit, label):
        yk, ok = y[:, keep], observed[:, keep]
        main = fit(yk, ok, None)
        n_units = yk.shape[1]
        values, attempts = [], 0
        while len(values) < draws and attempts < 5 * draws:
            attempts += 1
            pick = rng.integers(0, n_units, n_units)
            controls = ok[:, pick].all(axis=0)
            if controls.all() or controls.sum() < max(2, main.rank + 1):
                continue
            values.append(fit(yk[:, pick], ok[:, pick], main.tuning).att)
        se, low, high, p = _inference(main.att, values)
        out[label] = FactorEstimate(main.att, se, low, high, p, main.tuning, main.rank, n_units,
                                    int((~ok.all(axis=0)).sum()), int((treated & ~keep).sum()), len(values))

    keep_gs = ~treated | (n_untreated >= 2)
    if (~treated).sum() >= 2 and (treated & keep_gs).any():
        run(keep_gs, lambda yy, oo, r: gsynth(yy, oo, None if r is None else int(r)), "gsynth")
    keep_mc = n_untreated >= 1
    if (treated & keep_mc).any():
        run(keep_mc, lambda yy, oo, lam: matrix_completion(yy, oo, lam), "mc")
    if not out:
        raise LocalizedError("err.imputation_no_treated")
    return out


def factor_label(name: str, r: FactorEstimate) -> Msg:
    if name == "gsynth":
        return Msg("est.gsynth_staggered", r=r.rank, draws=r.draws)
    return Msg("est.mc_staggered", rank=r.rank, draws=r.draws)


def factor_row(name: str, r: FactorEstimate) -> dict:
    return estimate_row("att", factor_label(name, r), r.att, r.se, r.ci_low, r.ci_high, r.p_value, n=r.n_units)
