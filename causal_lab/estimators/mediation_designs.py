"""
Experimental designs for causal mechanisms (course lecture 20; Imai, Tingley & Yamamoto 2013).

Binary treatment T and mediator M, potential mediators M(t) and outcomes
Y(t, m). The average causal mediation effect is

    ACME(t) = E[Y(t, M(1)) - Y(t, M(0))].

Randomizing T identifies the total effect and the effect on M, not the ACME
(sequential ignorability is an assumption about M, which T's randomization
does not make true). Three designs that manipulate the mediator, each with its
own assumption:

* Two separate experiments: randomize T and estimate its effect on M; in
  another sample randomize M (T held at t) and estimate the effect of M on Y;
  multiply. This is not the ACME when the effect of M on Y differs between the
  units whose mediator T moves (compliers, defiers) and the others, or when T
  moves M up for some and down for others: the product averages the M -> Y
  effect over everyone.
* Parallel design: split the sample at random (D). In D = 0 randomize T only:
  the total effect. In D = 1 randomize T and M: the controlled direct effect
  ACDE(m) = E[Y(1, m) - Y(0, m)]. Under "no interaction" (the effect of m on Y
  does not depend on t, unit by unit) ACME(1) = ACME(0) = delta and
  delta = ATE - sum_m Pr(M = m | D = 1) ACDE(m).
* Crossover design: period 1 randomizes T and records M; period 2 gives 1 - T
  with the mediator set to its period-1 value. Under consistency and no
  carry-over, delta(1) = E[Y1 | T = 1] - E[Y2 | T = 0] and
  delta(0) = E[Y2 | T = 1] - E[Y1 | T = 0].

Simulated world: principal strata of the mediator (never, complier, always,
defier), Y(t, m) = a_i + b_t t + (b_m + h 1[complier]) m + b_tm t m + e, a
carry-over c added in period 2 for units treated in period 1. Each design is
run on its own sample of n units. Standard errors: difference in means across
independent groups (unequal variances); for the parallel design the ACDE
weights Pr(M = m | D = 1) are the design's (M randomized with probability 1/2)
and the two parts are independent.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from causal_lab.utils.i18n import LocalizedError

Z95 = float(stats.norm.ppf(0.975))
STRATA = ("never", "complier", "always", "defier")


@dataclass(frozen=True)
class MediationDesignConfig:
    n: int = 2000
    complier_share: float = 0.4
    always_share: float = 0.2
    defier_share: float = 0.0
    effect_t: float = 0.5               # b_t: direct effect of T at m = 0
    effect_m: float = 1.0               # b_m: effect of M on Y (non-compliers)
    complier_extra: float = 0.0         # h: extra effect of M on Y among compliers
    interaction: float = 0.0            # b_tm
    carryover: float = 0.0              # c (crossover design, period 2)
    noise: float = 1.0
    seed: int = 0


def _check(cfg: MediationDesignConfig) -> None:
    shares = (cfg.complier_share, cfg.always_share, cfg.defier_share)
    if cfg.n < 80 or min(shares) < 0 or sum(shares) > 1 or cfg.noise < 0:
        raise LocalizedError("err.mdes_config")


def true_acme(cfg: MediationDesignConfig) -> tuple[float, float]:
    """Population ACME(1), ACME(0): compliers' M moves 0 -> 1, defiers' 1 -> 0."""
    out = []
    for t in (1, 0):
        slope = cfg.effect_m + cfg.interaction * t
        out.append(cfg.complier_share * (slope + cfg.complier_extra) - cfg.defier_share * slope)
    return out[0], out[1]


def _units(cfg: MediationDesignConfig, n: int, rng):
    """Strata (M(0), M(1)), the complier flag and the unit effect a_i."""
    s = rng.choice(4, size=n, p=[1 - cfg.complier_share - cfg.always_share - cfg.defier_share,
                                 cfg.complier_share, cfg.always_share, cfg.defier_share])
    m0 = np.isin(s, (2, 3)).astype(int)
    m1 = np.isin(s, (1, 2)).astype(int)
    return m0, m1, (s == 1).astype(int), rng.standard_normal(n)


def _y(cfg, a, complier, t, m, rng):
    return (a + cfg.effect_t * t + (cfg.effect_m + cfg.complier_extra * complier) * m
            + cfg.interaction * t * m + cfg.noise * rng.standard_normal(len(a)))


def _diff(y1: np.ndarray, y0: np.ndarray) -> tuple[float, float]:
    return float(y1.mean() - y0.mean()), float(np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0)))


def _half(n, rng):
    return rng.permutation(np.r_[np.ones(n // 2, int), np.zeros(n - n // 2, int)])


def two_experiments(cfg: MediationDesignConfig, rng) -> tuple[float, float]:
    """n/2 units: T randomized, effect on M. n/2 others: M randomized at T = 0, effect on Y. Product
    (delta-method SE), compared with ACME(0)."""
    n1 = cfg.n // 2
    m0, m1, _, _ = _units(cfg, n1, rng)
    t = _half(n1, rng)
    m = np.where(t == 1, m1, m0)
    tm, tm_se = _diff(m[t == 1].astype(float), m[t == 0].astype(float))
    n2 = cfg.n - n1
    _, _, comp, a = _units(cfg, n2, rng)
    mm = _half(n2, rng)
    y = _y(cfg, a, comp, np.zeros(n2, int), mm, rng)
    my, my_se = _diff(y[mm == 1], y[mm == 0])
    return tm * my, float(np.sqrt((my * tm_se) ** 2 + (tm * my_se) ** 2))


def parallel_design(cfg: MediationDesignConfig, rng) -> tuple[float, float]:
    """delta = ATE (D = 0) - sum_m Pr(M = m | D = 1) ACDE(m) (D = 1), with Pr(M = m | D = 1) = 1/2."""
    n0 = cfg.n // 2
    m0, m1, comp, a = _units(cfg, n0, rng)
    t = _half(n0, rng)
    y = _y(cfg, a, comp, t, np.where(t == 1, m1, m0), rng)
    ate, ate_se = _diff(y[t == 1], y[t == 0])
    n1 = cfg.n - n0
    _, _, comp, a = _units(cfg, n1, rng)
    cell = rng.permutation(np.arange(n1) % 4)            # (t, m) = (cell // 2, cell % 2), balanced
    t, m = cell // 2, cell % 2
    y = _y(cfg, a, comp, t, m, rng)
    acde, var = 0.0, 0.0
    for mv in (0, 1):
        dd, se = _diff(y[(t == 1) & (m == mv)], y[(t == 0) & (m == mv)])
        acde += 0.5 * dd
        var += 0.25 * se ** 2
    return ate - acde, float(np.sqrt(ate_se ** 2 + var))


def crossover_design(cfg: MediationDesignConfig, rng) -> tuple[tuple[float, float], tuple[float, float]]:
    """(delta(1), SE), (delta(0), SE). Period 2 keeps a_i and the period-1 mediator."""
    m0, m1, comp, a = _units(cfg, cfg.n, rng)
    t = _half(cfg.n, rng)
    m = np.where(t == 1, m1, m0)
    y1 = _y(cfg, a, comp, t, m, rng)
    y2 = _y(cfg, a, comp, 1 - t, m, rng) + cfg.carryover * t
    return _diff(y1[t == 1], y2[t == 0]), _diff(y2[t == 1], y1[t == 0])


@dataclass(frozen=True)
class DesignResult:
    table: pd.DataFrame          # design, target, estimate, se, ci_low, ci_high, truth
    total_effect: float


def run_designs(cfg: MediationDesignConfig) -> DesignResult:
    _check(cfg)
    rng = np.random.default_rng(cfg.seed)
    acme1, acme0 = true_acme(cfg)
    two = two_experiments(cfg, rng)
    par = parallel_design(cfg, rng)
    cross1, cross0 = crossover_design(cfg, rng)
    rows = [("two_experiments", "acme0", *two, acme0), ("parallel", "acme1", *par, acme1),
            ("parallel", "acme0", *par, acme0), ("crossover", "acme1", *cross1, acme1),
            ("crossover", "acme0", *cross0, acme0)]
    t = pd.DataFrame(rows, columns=["design", "target", "estimate", "se", "truth"])
    t.insert(4, "ci_low", t["estimate"] - Z95 * t["se"])
    t.insert(5, "ci_high", t["estimate"] + Z95 * t["se"])
    p_c, p_a, p_d = cfg.complier_share, cfg.always_share, cfg.defier_share
    total = cfg.effect_t + acme1 + cfg.interaction * (p_a + p_d)      # E[Y(1, M(1)) - Y(0, M(0))]
    return DesignResult(t, float(total))


def design_study(cfg: MediationDesignConfig, reps: int = 300) -> pd.DataFrame:
    """Bias, RMSE and 95% coverage of each design's estimate of its target, fresh samples."""
    _check(cfg)
    acc: dict[tuple[str, str], dict[str, list]] = {}
    for rep in range(reps):
        r = run_designs(MediationDesignConfig(**{**cfg.__dict__, "seed": cfg.seed + rep + 1}))
        for _, row in r.table.iterrows():
            a = acc.setdefault((row["design"], row["target"]), {"err": [], "cov": []})
            a["err"].append(row["estimate"] - row["truth"])
            a["cov"].append(row["ci_low"] <= row["truth"] <= row["ci_high"])
    return pd.DataFrame([{"design": k[0], "target": k[1], "bias": float(np.mean(v["err"])),
                          "rmse": float(np.sqrt(np.mean(np.square(v["err"])))), "coverage": float(np.mean(v["cov"]))}
                         for k, v in acc.items()])
