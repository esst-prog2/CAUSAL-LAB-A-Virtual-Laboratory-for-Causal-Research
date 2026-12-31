"""
Refinements of the synthetic control estimator for one treated unit (course lecture 14).

Demeaned synthetic control (Ferman & Pinto 2021). When no convex combination
of donors reproduces the treated unit's pre-treatment path, the SC weights
trade off two goals, matching the factor loadings and averaging away the
idiosyncratic noise, and they do not converge to the right loadings even as
T0 grows. Subtracting each unit's pre-treatment mean before fitting the
weights (equivalent to adding an intercept) removes level differences from
the problem:

    w = argmin_{w in simplex} || (y1_pre - m1) - (Y0_pre - m0) w ||^2,
    gap_t = (y1_t - m1) - (Y0_t - m0) w.

Penalized synthetic control (Abadie & L'Hour 2021). When the treated unit
lies inside the convex hull of the donors (for instance with fewer
pre-treatment periods than donors) the SC weights are not unique, and
solutions with the same pre-treatment fit can give different estimates. The
penalty adds the distance of each donor that receives weight,

    w(lambda) = argmin || y1_pre - Y0_pre w ||^2 + lambda * sum_j w_j || y1_pre - y_j,pre ||^2,

which makes the solution unique for lambda > 0, moves from the SC (lambda -> 0)
to nearest-neighbour matching (lambda -> inf), and favours donors close to
the treated unit. Here both terms are sums of squares over the same
pre-treatment periods, so lambda has no unit.

Sensitivity of the placebo test (after Firpo & Possebom 2018). The placebo
p-value gives every unit the same probability of being the treated one. The
lecture describes their proposal as a perturbation of these permutation
weights; here they are tilted exponentially, pi_j proportional to
exp(phi * v_j) with v_j in {0, 1}, and the worst case (largest p-value) puts
v_j = 1 on the units whose post/pre RMSPE ratio is at least the treated
unit's. phi* is the smallest tilt at which the test no longer rejects at
level alpha; exp(phi*) is the odds of being treated such units must have to
overturn the conclusion. This exponential parametrisation is the agent's
reading of the lecture's description (the article itself could not be read
when this was written): to be confirmed against Firpo & Possebom (2018).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from causal_lab.utils.i18n import LocalizedError

LAMBDAS = (0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, np.inf)
WEIGHT_FLOOR = 0.01


def _simplex_fit(a: np.ndarray, b: np.ndarray, pen: np.ndarray | None = None,
                 start: np.ndarray | None = None) -> np.ndarray:
    """argmin_w ||b - a w||^2 + pen'w over the simplex, by SLSQP."""
    j = a.shape[1]
    pen = np.zeros(j) if pen is None else pen
    x0 = np.full(j, 1 / j) if start is None else start

    def loss(w):
        r = b - a @ w
        return r @ r + pen @ w

    def grad(w):
        return -2 * a.T @ (b - a @ w) + pen

    res = minimize(loss, x0, jac=grad, method="SLSQP", bounds=[(0.0, 1.0)] * j,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones_like(w)}],
                   options={"maxiter": 500, "ftol": 1e-12})
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def _check(y1: np.ndarray, y0: np.ndarray, n_pre: int) -> None:
    if y0.ndim != 2 or y0.shape[1] < 2 or n_pre < 2 or n_pre >= len(y1) or len(y1) != y0.shape[0]:
        raise LocalizedError("err.scr_shapes")


def _rmspe(g: np.ndarray) -> float:
    return float(np.sqrt(np.mean(g ** 2)))


def sc_fit(y1: np.ndarray, y0: np.ndarray, n_pre: int, lam: float = 0.0, demean: bool = False,
           start: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(weights, gaps over all periods) of the standard, demeaned or penalized SC."""
    _check(y1, y0, n_pre)
    m1 = y1[:n_pre].mean() if demean else 0.0
    m0 = y0[:n_pre].mean(axis=0) if demean else np.zeros(y0.shape[1])
    b, a = y1[:n_pre] - m1, y0[:n_pre] - m0
    dist = ((b[:, None] - a) ** 2).sum(axis=0)
    if np.isinf(lam):                                 # the limit: nearest neighbour
        w = np.zeros(y0.shape[1])
        w[np.argmin(dist)] = 1.0
    else:
        w = _simplex_fit(a, b, lam * dist if lam > 0 else None, start)
    return w, (y1 - m1) - (y0 - m0) @ w


def estimates(y1: np.ndarray, y0: np.ndarray, n_pre: int, lam: float = 0.1) -> pd.DataFrame:
    """Average post-treatment gap, pre-treatment RMSPE and donors used, for the three estimators."""
    rows = []
    for name, kw in (("standard", {}), ("demeaned", {"demean": True}), ("penalized", {"lam": lam})):
        w, g = sc_fit(y1, y0, n_pre, **kw)
        rows.append({"estimator": name, "estimate": float(g[n_pre:].mean()), "pre_rmspe": _rmspe(g[:n_pre]),
                     "donors_used": int((w > WEIGHT_FLOOR).sum()), "max_weight": float(w.max())})
    return pd.DataFrame(rows)


def lambda_path(y1: np.ndarray, y0: np.ndarray, n_pre: int, lambdas=LAMBDAS) -> pd.DataFrame:
    """The penalized SC from lambda = 0 (SC) to lambda = inf (nearest neighbour)."""
    rows = []
    for lam in lambdas:
        w, g = sc_fit(y1, y0, n_pre, lam=lam)
        rows.append({"lambda": lam, "estimate": float(g[n_pre:].mean()), "pre_rmspe": _rmspe(g[:n_pre]),
                     "donors_used": int((w > WEIGHT_FLOOR).sum()), "max_weight": float(w.max())})
    return pd.DataFrame(rows)


def multiple_solutions(y1: np.ndarray, y0: np.ndarray, n_pre: int, starts: int = 30, seed: int = 0,
                       tol: float = 1e-4) -> pd.DataFrame:
    """SC (lambda = 0) from random starting weights; keeps the solutions whose pre-treatment
    loss is within tol (relative) of the best, so their spread shows whether w is unique."""
    rng = np.random.default_rng(seed)
    out = []
    for s in range(starts):
        w, g = sc_fit(y1, y0, n_pre, start=rng.dirichlet(np.ones(y0.shape[1])))
        out.append({"start": s, "estimate": float(g[n_pre:].mean()), "pre_loss": float((g[:n_pre] ** 2).sum()),
                    "donors_used": int((w > WEIGHT_FLOOR).sum())})
    df = pd.DataFrame(out)
    best = df["pre_loss"].min()
    return df[df["pre_loss"] <= best + tol * max(best, 1e-8) + 1e-10].reset_index(drop=True)


@dataclass(frozen=True)
class SensitivityResult:
    ratios: pd.DataFrame          # unit index (0 = treated) and post/pre RMSPE ratio
    p_uniform: float
    curve: pd.DataFrame           # phi, worst-case p-value
    phi_star: float               # smallest phi at which the worst-case p exceeds alpha (nan if never rejects)
    alpha: float


def placebo_sensitivity(y1: np.ndarray, y0: np.ndarray, n_pre: int, alpha: float = 0.10,
                        phis=None) -> SensitivityResult:
    """RMSPE-ratio placebo test of the SC and its worst-case exponential tilt."""
    _check(y1, y0, n_pre)
    panel = np.column_stack([y1, y0])
    ratios = []
    for k in range(panel.shape[1]):
        others = np.delete(panel, k, axis=1)[:, 1:] if k > 0 else panel[:, 1:]
        _, g = sc_fit(panel[:, k], others, n_pre)
        pre = _rmspe(g[:n_pre])
        ratios.append(_rmspe(g[n_pre:]) / pre if pre > 0 else np.inf)
    r = np.asarray(ratios)
    above = r >= r[0]                                  # the treated unit is always in this set
    n_above, n_below = int(above.sum()), int((~above).sum())
    p_uniform = n_above / len(r)
    phis = np.linspace(0, 5, 101) if phis is None else np.asarray(phis, float)
    p_worst = n_above * np.exp(phis) / (n_above * np.exp(phis) + n_below)
    if p_uniform > alpha:
        phi_star = 0.0
    elif n_below == 0:
        phi_star = np.nan
    else:                                               # closed form: p_worst(phi) = alpha
        phi_star = float(np.log(alpha * n_below / (n_above * (1 - alpha))))
    return SensitivityResult(pd.DataFrame({"unit": np.arange(len(r)), "ratio": r}), p_uniform,
                             pd.DataFrame({"phi": phis, "p_worst": p_worst}), phi_star, alpha)


# ---------------------------------------------------------------- worlds
@dataclass(frozen=True)
class RefineWorldConfig:
    """A treated unit whose level lies outside the donors' range (imperfect fit) or
    inside their convex hull with few pre-periods (non-unique weights)."""
    scenario: str = "level_outside"      # or "inside_hull"
    donors: int = 15
    pre_periods: int = 20
    post_periods: int = 8
    noise: float = 0.3
    effect: float = 1.0
    seed: int = 7


SCENARIOS = ("level_outside", "inside_hull")


def refine_world(cfg: RefineWorldConfig) -> tuple[np.ndarray, np.ndarray, int, float]:
    """y_jt = a_j + l_j f_t + e_jt with a trending factor f_t. In "level_outside" the treated unit's
    a is above every donor's while its loading is an average one; in "inside_hull" the treated unit is
    a mix of the observed donors (plus a little noise), so with fewer pre-periods than donors
    several weight vectors fit its pre-treatment path exactly."""
    if cfg.scenario not in SCENARIOS or cfg.donors < 3 or cfg.pre_periods < 3 or cfg.post_periods < 1:
        raise LocalizedError("err.scr_shapes")
    rng = np.random.default_rng(cfg.seed)
    t = cfg.pre_periods + cfg.post_periods
    f = 0.15 * np.arange(t) + rng.normal(0, 0.3, t)
    a = rng.uniform(0, 2, cfg.donors)
    lam = rng.uniform(0.2, 1.8, cfg.donors)
    y0 = a + np.outer(f, lam) + rng.normal(0, cfg.noise, (t, cfg.donors))
    if cfg.scenario == "level_outside":
        y1 = (a.max() + 1.5) + f * 1.0 + rng.normal(0, cfg.noise, t)
    else:
        w0 = rng.dirichlet(np.ones(cfg.donors))       # a mix of the observed donors, as in Abadie & L'Hour
        y1 = y0 @ w0 + 0.1 * cfg.noise * rng.standard_normal(t)
    y1[cfg.pre_periods:] += cfg.effect
    return y1, y0, cfg.pre_periods, cfg.effect


def refine_study(cfg: RefineWorldConfig, reps: int = 200, lam: float = 0.1) -> pd.DataFrame:
    """Bias, SD and RMSE of the three estimators over fresh draws of the world."""
    rows = []
    for rep in range(reps):
        y1, y0, n_pre, tau = refine_world(RefineWorldConfig(**{**cfg.__dict__, "seed": cfg.seed + 1000 * (rep + 1)}))
        e = estimates(y1, y0, n_pre, lam)
        rows.append(e.assign(error=e["estimate"] - tau))
    df = pd.concat(rows)
    g = df.groupby("estimator", sort=False)["error"]
    return pd.DataFrame({"bias": g.mean(), "sd": g.std(ddof=1), "rmse": g.apply(lambda e: float(np.sqrt((e ** 2).mean())))}
                        ).reset_index()


def nonunique_study(cfg: RefineWorldConfig, reps: int = 100, starts: int = 10, lam: float = 0.1) -> dict:
    """Average range of the estimates over exact SC solutions, and the error of SC and penalized SC."""
    spans, err_sc, err_pen = [], [], []
    for rep in range(reps):
        y1, y0, n_pre, tau = refine_world(RefineWorldConfig(**{**cfg.__dict__, "seed": cfg.seed + 1000 * (rep + 1)}))
        m = multiple_solutions(y1, y0, n_pre, starts=starts, seed=rep, tol=1e-3)
        spans.append(float(m["estimate"].max() - m["estimate"].min()))
        err_sc.append(float(m["estimate"].iloc[0]) - tau)
        _, g = sc_fit(y1, y0, n_pre, lam=lam)
        err_pen.append(float(g[n_pre:].mean()) - tau)
    rmse = lambda e: float(np.sqrt(np.mean(np.square(e))))
    return {"mean_span": float(np.mean(spans)), "rmse_sc": rmse(err_sc), "rmse_pen": rmse(err_pen),
            "bias_sc": float(np.mean(err_sc)), "bias_pen": float(np.mean(err_pen)), "reps": reps}
