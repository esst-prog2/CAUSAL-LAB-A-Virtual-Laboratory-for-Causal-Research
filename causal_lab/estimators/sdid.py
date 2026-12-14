"""
Synthetic difference-in-differences (Arkhangelsky, Athey, Hirshberg, Imbens
& Wager 2021; course lecture 15, slides 27-30).

SDID is a DiD weighted in both directions:

    (tau, mu, alpha, beta) = argmin sum_it (Y_it - mu - alpha_i - beta_t - D_it tau)^2 w_i l_t,

with unit weights w (on the controls; 1/N1 on the treated) and time weights l
(on the pre-periods; 1/T1 on the post-periods). Equivalently,

    tau = [mean_post(Y_tr) - sum_t l_t Y_tr,t] - sum_i w_i [mean_post(Y_i) - sum_t l_t Y_it].

Weights (Algorithm 1 of the paper), with Y_tr the mean of the treated units:
  unit weights   min over w0, w in the simplex of
                 sum_{t pre} (w0 + sum_i w_i Y_it - Y_tr,t)^2 + zeta_w^2 T0 ||w||^2,
                 zeta_w = (N1 T1)^(1/4) sigma, sigma the standard deviation of
                 the controls' first differences over the pre-periods: the
                 penalty pulls the weights toward equal ones (then SDID is
                 close to DiD) when the controls are noisy;
  time weights   min over l0, l in the simplex of
                 sum_{i control} (l0 + sum_t l_t Y_it - mean_post(Y_i))^2 + zeta_l^2 N0 ||l||^2,
                 zeta_l = 1e-6 sigma.
The intercepts w0 and l0 let the controls differ from the treated by a
constant (unit fixed effects), which the synthetic control does not allow.
Each problem is solved exactly (active-set non-negative least squares, then
the KKT equations on the support found); R synthdid stops its Frank-Wolfe iterations earlier and
then drops small weights, so its numbers can differ in the third decimal.

Inference with one treated unit (Algorithm 4, placebo variance): each of 200
draws picks N1 controls at random, treats them as if treated, re-estimates
SDID with weights on the other controls; the variance of these placebo
effects is the variance of tau, and the interval is tau +- 1.96 sqrt(V).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import nnls

PLACEBO_DRAWS = 200
PLACEBO_SEED = 0
TOL = 1e-12
MAX_ITER = 100000


def project_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection onto {w >= 0, sum w = 1} (Duchi et al. 2008)."""
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - 1
    k = np.nonzero(u - css / np.arange(1, len(v) + 1) > 0)[0][-1]
    return np.maximum(v - css[k] / (k + 1), 0.0)


def _kkt_on_support(q: np.ndarray, c: np.ndarray, support: np.ndarray) -> np.ndarray | None:
    """Minimizer of w'Qw - 2c'w with sum w = 1 and w = 0 off the support."""
    k = len(support)
    kkt = np.zeros((k + 1, k + 1))
    kkt[:k, :k] = 2 * q[np.ix_(support, support)]
    kkt[:k, k] = kkt[k, :k] = 1.0
    try:
        sol = np.linalg.solve(kkt, np.r_[2 * c[support], 1.0])
    except np.linalg.LinAlgError:
        return None
    w = np.zeros(len(c))
    w[support] = sol[:k]
    return w


def simplex_ridge(a: np.ndarray, b: np.ndarray, penalty: float) -> np.ndarray:
    """argmin over the simplex of ||A_c w - b_c||^2 + penalty ||w||^2, where A_c
    and b_c are centred over the rows (an intercept is profiled out)."""
    a = a - a.mean(axis=0)
    b = b - b.mean()
    n = a.shape[1]
    q = a.T @ a + penalty * np.eye(n)
    c = a.T @ b
    # Active set: NNLS with the ridge rows and a heavy row for sum w = 1.
    scale = max(np.sqrt(np.trace(q) / n), 1e-12)
    heavy = 1e4 * scale
    aug_a = np.vstack([a, np.sqrt(penalty) * np.eye(n), heavy * np.ones((1, n))])
    aug_b = np.r_[b, np.zeros(n), heavy]
    w, _ = nnls(aug_a, aug_b, maxiter=50 * n)
    # Exact solution on the support, then check optimality (KKT) and refine.
    objective = lambda v: v @ q @ v - 2 * c @ v
    for _ in range(n + 1):
        support = np.flatnonzero(w > 1e-12)
        exact = _kkt_on_support(q, c, support)
        if exact is None or exact.min() < -1e-12:
            break
        w = exact
        grad = 2 * (q @ w - c)
        nu = grad[support].mean()
        violators = np.flatnonzero(grad < nu - 1e-10 * max(1.0, abs(nu)))
        violators = violators[w[violators] == 0]
        if not len(violators):
            return w
        w = w.copy()
        w[violators[np.argmin(grad[violators])]] = 1e-9      # enter the most negative
    # fallback: accelerated projected gradient from the best point found
    hess = 2 * q
    step = 1 / np.linalg.eigvalsh(hess)[-1]
    w = project_simplex(w)
    z, t = w.copy(), 1.0
    for _ in range(MAX_ITER):
        w_new = project_simplex(z - step * (hess @ z - 2 * c))
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        z = w_new + (t - 1) / t_new * (w_new - w)
        if np.max(np.abs(w_new - w)) < TOL:
            return w_new
        w, t = w_new, t_new
    return w


def noise_level(y_co_pre: np.ndarray) -> float:
    """SD of the controls' first differences over the pre-periods (periods x controls)."""
    return float(np.std(np.diff(y_co_pre, axis=0), ddof=1))


def sdid_weights(y: np.ndarray, n_treated: int, n_pre: int) -> tuple[np.ndarray, np.ndarray]:
    """Unit weights (controls) and time weights (pre-periods). y is periods x
    units with the controls first, then the n_treated treated units."""
    n_periods, n_units = y.shape
    n_co = n_units - n_treated
    n_post = n_periods - n_pre
    y_co, y_tr = y[:, :n_co], y[:, n_co:].mean(axis=1)
    sigma = noise_level(y_co[:n_pre])
    zeta_w = (n_treated * n_post) ** 0.25 * sigma
    zeta_l = 1e-6 * sigma
    omega = simplex_ridge(y_co[:n_pre], y_tr[:n_pre], zeta_w ** 2 * n_pre)
    lam = simplex_ridge(y_co[:n_pre].T, y_co[n_pre:].mean(axis=0), zeta_l ** 2 * n_co)
    return omega, lam


def sdid_estimate(y: np.ndarray, n_treated: int, n_pre: int) -> tuple[float, np.ndarray, np.ndarray]:
    omega, lam = sdid_weights(y, n_treated, n_pre)
    n_co = y.shape[1] - n_treated
    y_co, y_tr = y[:, :n_co], y[:, n_co:].mean(axis=1)
    treated_change = y_tr[n_pre:].mean() - lam @ y_tr[:n_pre]
    control_change = omega @ (y_co[n_pre:].mean(axis=0) - lam @ y_co[:n_pre])
    return float(treated_change - control_change), omega, lam


def did_estimate(y: np.ndarray, n_treated: int, n_pre: int) -> float:
    """Equal-weight DiD on the same matrix (SDID with uniform weights)."""
    n_co = y.shape[1] - n_treated
    gap = y[:, n_co:].mean(axis=1) - y[:, :n_co].mean(axis=1)
    return float(gap[n_pre:].mean() - gap[:n_pre].mean())


def placebo_se(y: np.ndarray, n_treated: int, n_pre: int, draws: int = PLACEBO_DRAWS,
               seed: int = PLACEBO_SEED) -> tuple[float, int]:
    """Placebo standard error (Algorithm 4): SD of SDID re-estimated with
    n_treated controls, drawn at random, playing the treated."""
    n_co = y.shape[1] - n_treated
    if n_co <= n_treated + 1:
        return float("nan"), 0
    y_co = y[:, :n_co]
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(draws):
        perm = rng.permutation(n_co)
        estimates.append(sdid_estimate(y_co[:, perm], n_treated, n_pre)[0])
    return float(np.std(estimates, ddof=1) * np.sqrt((draws - 1) / draws)), draws
