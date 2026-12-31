"""
Testing full mediation without identifying the mediator's effect (course lecture 20; Kwon & Roth 2026).

Treatment D randomized, binary mediator M, outcome Y, potential outcomes
Y(d, m) and M(d). The sharp null of full mediation is

    Y(0, m) = Y(1, m) for m in {0, 1}:   D affects Y only through M.

Under the sharp null, randomization and monotonicity (M(1) >= M(0)), D is a
valid instrument for M, so the testable implications of the LATE
assumptions (Kitagawa 2015) are testable implications of full mediation: for
every set A,

    P(Y in A, M = 0 | D = 0) >= P(Y in A, M = 0 | D = 1)   (never-takers unaffected),
    P(Y in A, M = 1 | D = 1) >= P(Y in A, M = 1 | D = 0)   (always-takers unaffected).

The test here is Kitagawa's variance-weighted statistic with the bootstrap
p-value of estimators/late_tests.py, with M as the treatment and D as the
instrument. None of this needs M to be as good as randomly assigned, which
the sequential-ignorability mediation estimators do.

When the null is rejected, Kwon & Roth (2026, Proposition 3.1, binary M under
monotonicity, where the type shares are point identified:
theta_NT = P(M = 0 | D = 1), theta_AT = P(M = 1 | D = 0), theta_C = 1 - both)
give sharp lower bounds on the share of each group whose outcome the
treatment moves although their mediator does not change. With
Delta_m(A) = P(Y in A, M = m | D = 1) - P(Y in A, M = m | D = 0),

    nu_NT >= sup_A Delta_0(A) / theta_NT,
    nu_AT >= (sup_A Delta_1(A) - theta_C)_+ / theta_AT.

For discrete Y, sup_A Delta_m(A) is the sum of the positive parts of
Delta_m({y}). A continuous Y is cut into quantile bins first; coarser sets A
give a lower bound that is still valid but not sharp.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from causal_lab.estimators.late_tests import kitagawa_test
from causal_lab.utils.i18n import LocalizedError

BINS = 10


def _discretize(y: np.ndarray, bins: int) -> np.ndarray:
    values = np.unique(y)
    if len(values) <= bins:
        return y
    edges = np.unique(np.quantile(y, np.linspace(0, 1, bins + 1))[1:-1])
    return np.searchsorted(edges, y, side="right").astype(float)


@dataclass(frozen=True)
class MechanismResult:
    shares: dict           # never_takers, compliers, always_takers
    sup_delta: dict        # 0 and 1
    nu_never: float        # lower bound on the share of never-takers affected
    nu_always: float       # lower bound on the share of always-takers affected
    kitagawa: dict         # statistic, p_value, ...
    cells: pd.DataFrame    # y, m, P(Y = y, M = m | D = 1), | D = 0, difference
    discretized: bool


def mechanism_test(y, d, m, bins: int = BINS, draws: int = 300, seed: int = 0) -> MechanismResult:
    y, d, m = np.asarray(y, float), np.asarray(d, float), np.asarray(m, float)
    for v, name in ((d, "D"), (m, "M")):
        if not np.isin(v, (0.0, 1.0)).all() or len(np.unique(v)) < 2:
            raise LocalizedError("err.mech_binary", column=name)
    d, m = d.astype(int), m.astype(int)
    p1, p0 = m[d == 1].mean(), m[d == 0].mean()
    if p1 < p0:
        raise LocalizedError("err.mech_monotone", p1=float(p1), p0=float(p0))
    yd = _discretize(y, bins)
    rows = []
    for mv in (0, 1):
        for yv in np.unique(yd):
            a = float(np.mean((yd[d == 1] == yv) & (m[d == 1] == mv)))
            b = float(np.mean((yd[d == 0] == yv) & (m[d == 0] == mv)))
            rows.append({"y": yv, "m": mv, "p_treated": a, "p_control": b, "difference": a - b})
    cells = pd.DataFrame(rows)
    sup = {mv: float(cells.loc[cells["m"] == mv, "difference"].clip(lower=0).sum()) for mv in (0, 1)}
    shares = {"never_takers": float(1 - p1), "compliers": float(p1 - p0), "always_takers": float(p0)}
    nu_n = sup[0] / shares["never_takers"] if shares["never_takers"] > 0 else np.nan
    nu_a = max(sup[1] - shares["compliers"], 0.0) / shares["always_takers"] if shares["always_takers"] > 0 else np.nan
    kt = kitagawa_test(yd, m, d, draws=draws, seed=seed)
    return MechanismResult(shares, sup, float(min(nu_n, 1.0)), float(min(nu_a, 1.0)), kt, cells,
                           bool(len(np.unique(y)) > bins))


# ---------------------------------------------------------------- world
@dataclass(frozen=True)
class MechanismWorldConfig:
    """Binary Y. Types: always-takers, never-takers, compliers of M. M is endogenous:
    a latent u raises both taking M and Y. direct_never / direct_always: chance that the
    treatment flips a never-taker's / always-taker's outcome from 0 to 1 (0: full mediation)."""
    n: int = 2000
    always_share: float = 0.4
    never_share: float = 0.45
    m_effect: float = 0.3          # effect of M on Pr(Y = 1)
    direct_never: float = 0.0
    direct_always: float = 0.0
    seed: int = 0


def mechanism_world(cfg: MechanismWorldConfig):
    """(y, d, m, truth) with truth = shares of never- and always-takers whose Y(1, m) != Y(0, m)."""
    if cfg.n < 100 or cfg.always_share + cfg.never_share >= 1 or min(cfg.always_share, cfg.never_share) <= 0:
        raise LocalizedError("err.mech_config")
    rng = np.random.default_rng(cfg.seed)
    u = rng.uniform(0, 1, cfg.n)
    # types ordered by u: low u -> never-taker, high u -> always-taker (selection on u)
    g = np.where(u < cfg.never_share, 0, np.where(u > 1 - cfg.always_share, 2, 1))
    m0 = (g == 2).astype(int)
    m1 = (g >= 1).astype(int)
    base = 0.15 + 0.4 * u                                 # u also raises Y: M is not ignorable
    v = rng.uniform(0, 1, cfg.n)
    flip = rng.uniform(0, 1, cfg.n)

    def y_of(dd, mm):
        direct = np.where(g == 0, cfg.direct_never, np.where(g == 2, cfg.direct_always, 0.0))
        p = base + cfg.m_effect * mm
        y = (v < p).astype(int)
        return np.where((dd == 1) & (flip < direct), 1, y)

    d = rng.permutation(np.r_[np.ones(cfg.n // 2, int), np.zeros(cfg.n - cfg.n // 2, int)])
    m = np.where(d == 1, m1, m0)
    y = y_of(d, m)
    affected = y_of(np.ones(cfg.n, int), m0) != y_of(np.zeros(cfg.n, int), m0)
    truth = {"nu_never": float(affected[g == 0].mean()), "nu_always": float(affected[g == 2].mean())}
    return y.astype(float), d, m, truth


def mechanism_study(cfg: MechanismWorldConfig, reps: int = 200, draws: int = 200, alpha: float = 0.05) -> dict:
    """Rejection rate of the Kitagawa test and mean lower bounds against the truth."""
    rej, nn, na, tn, ta, bk, bk_rej = [], [], [], [], [], [], []
    for rep in range(reps):
        y, d, m, truth = mechanism_world(MechanismWorldConfig(**{**cfg.__dict__, "seed": cfg.seed + rep + 1}))
        r = mechanism_test(y, d, m, draws=draws, seed=rep)
        b, se = baron_kenny_direct(y, d, m)
        bk.append(b)
        bk_rej.append(abs(b / se) > 1.959963984540054)
        rej.append(r.kitagawa["p_value"] <= alpha)
        nn.append(r.nu_never)
        na.append(r.nu_always)
        tn.append(truth["nu_never"])
        ta.append(truth["nu_always"])
    return {"reject": float(np.mean(rej)), "nu_never": float(np.mean(nn)), "nu_always": float(np.mean(na)),
            "true_never": float(np.mean(tn)), "true_always": float(np.mean(ta)), "baron_kenny": float(np.mean(bk)),
            "baron_kenny_reject": float(np.mean(bk_rej)), "reps": reps}


def baron_kenny_direct(y, d, m) -> tuple[float, float]:
    """Coefficient of D in the OLS of Y on (1, D, M) and its HC1 SE: the direct effect if M were as
    good as randomly assigned given D, which it is not in the world above."""
    x = np.column_stack([np.ones(len(y)), d, m]).astype(float)
    xtx = np.linalg.inv(x.T @ x)
    b = xtx @ x.T @ y
    e = y - x @ b
    v = xtx @ (x.T * e ** 2) @ x @ xtx * len(y) / (len(y) - 3)
    return float(b[1]), float(np.sqrt(v[1, 1]))
