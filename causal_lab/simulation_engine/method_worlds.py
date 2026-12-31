"""
Virtual worlds for the Causal Methods page: one synthetic data
generator per identification strategy (RCT, Matching, IV, RDD,
Synthetic Control, DML, Interrupted Time Series).

Each generator builds data that satisfies its method's identifying
assumption, with an explicitly known true effect, and exposes the
parameters that make the method succeed or fail (instrument strength,
confounding strength, non-linearity...). Like `dgp.generate`, each
returns `(df, truth)`, where `truth["true_effect"]` is what the
estimator should recover.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from causal_lab.utils.i18n import LocalizedError, Msg


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


# --------------------------------------------------------------------------
# Randomized Controlled Trial
# --------------------------------------------------------------------------
@dataclass
class RCTWorldConfig:
    n: int = 500
    ate: float = 1.0
    effect_heterogeneity: float = 0.5   # sd of individual effects
    covariate_strength: float = 1.0     # how much X predicts Y
    share_treated: float = 0.5
    noise_sd: float = 1.0
    attrition: float = 0.0              # share of untreated units whose outcome goes missing
    other_outcomes: int = 0             # extra outcomes Y2, Y3, ...: the even-numbered ones have no effect
    seed: int = 42


def rct_world(cfg: RCTWorldConfig) -> tuple[pd.DataFrame, dict]:
    """With attrition a > 0, a unit's outcome is observed without treatment
    only if its Y(0) is above the a-quantile (with noise), and always with
    treatment: monotone attrition, the setting of Lee (2009) bounds. The
    effect identified by the bounds is then the one for the always-observed."""
    if not 0 <= cfg.attrition < 1:
        raise LocalizedError("err.rct_attrition", value=cfg.attrition)
    rng = np.random.default_rng(cfg.seed)
    x = rng.normal(size=(cfg.n, 3))
    d = (rng.random(cfg.n) < cfg.share_treated).astype(int)
    tau = cfg.ate + cfg.effect_heterogeneity * x[:, 0]
    y0 = cfg.covariate_strength * (x @ np.array([1.0, 0.5, -0.5])) + rng.normal(0, cfg.noise_sd, cfg.n)
    y = y0 + d * tau
    truth = dict(true_effect=float(tau.mean()), estimand=Msg("estimand.ate"),
                 roles=dict(outcome="Y", treatment="D", covariates=["X1", "X2", "X3"]))
    if cfg.attrition > 0:
        latent = y0 + rng.normal(0, 0.5 * np.std(y0), cfg.n)
        observed_untreated = latent > np.quantile(latent, cfg.attrition)
        y = np.where((d == 1) | observed_untreated, y, np.nan)
        truth["true_effect_always_observed"] = float(tau[observed_untreated].mean())
    df = pd.DataFrame({"Y": y, "D": d, "X1": x[:, 0], "X2": x[:, 1], "X3": x[:, 2]})
    if cfg.other_outcomes:
        # Correlated with Y(0) through a shared factor; Y2, Y4, ... unaffected,
        # Y3, Y5, ... moved by a third of the ATE.
        shared = (y0 - y0.mean()) / y0.std()
        effects = {}
        for j in range(2, cfg.other_outcomes + 2):
            effect = 0.0 if j % 2 == 0 else cfg.ate / 3
            df[f"Y{j}"] = 0.6 * shared + rng.normal(0, 0.8, cfg.n) + d * effect
            effects[f"Y{j}"] = effect
        truth["roles"]["other_outcomes"] = list(effects)
        truth["other_effects"] = effects
    return df, truth


# --------------------------------------------------------------------------
# Matching / Propensity Score (selection on observables)
# --------------------------------------------------------------------------
@dataclass
class MatchingWorldConfig:
    n: int = 1000
    att: float = 1.0
    confounding_strength: float = 1.0   # how strongly X drives selection and Y
    effect_heterogeneity: float = 0.5   # effect varies with X1 -> ATT != ATE
    noise_sd: float = 1.0
    seed: int = 42


def matching_world(cfg: MatchingWorldConfig) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(cfg.seed)
    x = rng.normal(size=(cfg.n, 3))
    index = cfg.confounding_strength * (0.8 * x[:, 0] + 0.5 * x[:, 1] - 0.3 * x[:, 2]) - 0.5
    d = (rng.random(cfg.n) < _sigmoid(index)).astype(int)
    tau = cfg.att + cfg.effect_heterogeneity * (x[:, 0] - x[d == 1, 0].mean())
    y0 = cfg.confounding_strength * (1.5 * x[:, 0] + x[:, 1] + 0.5 * x[:, 2]) + rng.normal(0, cfg.noise_sd, cfg.n)
    y = y0 + d * tau
    df = pd.DataFrame({"Y": y, "D": d, "X1": x[:, 0], "X2": x[:, 1], "X3": x[:, 2]})
    overlap = _sigmoid(index) * (1 - _sigmoid(index))
    return df, dict(true_effect=float(tau[d == 1].mean()), estimand=Msg("estimand.att"),
                    true_ate=float(tau.mean()), true_ato=float(np.sum(overlap * tau) / np.sum(overlap)),
                    roles=dict(outcome="Y", treatment="D", covariates=["X1", "X2", "X3"]))


# --------------------------------------------------------------------------
# Instrumental Variables
# --------------------------------------------------------------------------
@dataclass
class IVWorldConfig:
    n: int = 1000
    effect: float = 1.0
    instrument_strength: float = 1.0    # first-stage coefficient of Z on D
    endogeneity: float = 1.0            # unobserved U drives both D and Y
    noise_sd: float = 1.0
    seed: int = 42


def iv_world(cfg: IVWorldConfig) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(cfg.seed)
    u = rng.normal(size=cfg.n)                 # unobserved confounder
    x = rng.normal(size=cfg.n)                 # observed exogenous control
    z = rng.binomial(1, 0.5, cfg.n)            # randomly assigned instrument
    d = (cfg.instrument_strength * z + cfg.endogeneity * u + 0.3 * x
         + rng.normal(size=cfg.n) > 0.5).astype(int)
    y = cfg.effect * d + 1.5 * cfg.endogeneity * u + 0.5 * x + rng.normal(0, cfg.noise_sd, cfg.n)
    df = pd.DataFrame({"Y": y, "D": d, "Z": z, "X": x})
    return df, dict(true_effect=float(cfg.effect), estimand=Msg("estimand.late_constant"),
                    roles=dict(outcome="Y", treatment="D", instruments=["Z"], controls=["X"]))


# --------------------------------------------------------------------------
# Regression Discontinuity (sharp, or fuzzy when compliance < 1)
# --------------------------------------------------------------------------
@dataclass
class RDDWorldConfig:
    n: int = 2000
    effect: float = 1.0
    cutoff: float = 0.0
    curvature: float = 1.0              # non-linearity of E[Y|X]
    noise_sd: float = 0.5
    compliance: float = 1.0             # share following the cutoff rule; the others take D at random
    seed: int = 42


def rdd_world(cfg: RDDWorldConfig) -> tuple[pd.DataFrame, dict]:
    if not 0 < cfg.compliance <= 1:
        raise LocalizedError("err.rdd_compliance", value=cfg.compliance)
    rng = np.random.default_rng(cfg.seed)
    x = rng.uniform(cfg.cutoff - 1, cfg.cutoff + 1, cfg.n)
    xc = x - cfg.cutoff
    d = (x >= cfg.cutoff).astype(int)
    mu = 0.5 + 0.8 * xc + cfg.curvature * (-0.6 * xc ** 2 + 0.4 * xc ** 3)
    noise = rng.normal(0, cfg.noise_sd, cfg.n)
    if cfg.compliance < 1:              # drawn after the sharp world's draws, which stay unchanged
        complier = rng.uniform(size=cfg.n) < cfg.compliance
        d = np.where(complier, d, rng.integers(0, 2, cfg.n))
    y = mu + cfg.effect * d + noise
    df = pd.DataFrame({"Y": y, "X": x, "D": d})
    roles = dict(outcome="Y", running="X", cutoff=cfg.cutoff)
    if cfg.compliance < 1:
        roles["treatment"] = "D"        # fuzzy: the effect is the jump in Y over the jump in D
    return df, dict(true_effect=float(cfg.effect),
                    estimand=Msg("estimand.rdd_fuzzy" if cfg.compliance < 1 else "estimand.rdd"), roles=roles)


# --------------------------------------------------------------------------
# Synthetic Control
# --------------------------------------------------------------------------
@dataclass
class SyntheticControlWorldConfig:
    n_donors: int = 20
    n_periods: int = 30
    treatment_period: int = 20
    effect: float = -2.0
    n_factors: int = 2
    noise_sd: float = 0.3
    n_covariates: int = 0               # time-invariant unit traits that reflect the factor loadings
    seed: int = 42


def synthetic_control_world(cfg: SyntheticControlWorldConfig) -> tuple[pd.DataFrame, dict]:
    if not 2 <= cfg.treatment_period < cfg.n_periods:
        raise LocalizedError("err.sc_world_period")
    rng = np.random.default_rng(cfg.seed)
    n_units = cfg.n_donors + 1
    trend = np.cumsum(rng.normal(0.1, 0.2, cfg.n_periods))
    factors = np.cumsum(rng.normal(0, 0.5, (cfg.n_periods, cfg.n_factors)), axis=0)
    donor_loadings = rng.uniform(0, 2, (cfg.n_donors, cfg.n_factors))
    donor_fe = rng.normal(5, 1, cfg.n_donors)
    # The treated unit is a sparse convex combination of donors, so a
    # synthetic control that reproduces it exists by construction.
    true_w = np.zeros(cfg.n_donors)
    support = rng.choice(cfg.n_donors, size=min(4, cfg.n_donors), replace=False)
    true_w[support] = rng.dirichlet(np.ones(len(support)))
    loadings = np.vstack([true_w @ donor_loadings, donor_loadings])
    unit_fe = np.concatenate([[true_w @ donor_fe], donor_fe])

    y0 = (unit_fe[None, :] + trend[:, None] + factors @ loadings.T
          + rng.normal(0, cfg.noise_sd, (cfg.n_periods, n_units)))
    effect_path = np.where(np.arange(cfg.n_periods) >= cfg.treatment_period, cfg.effect, 0.0)
    y = y0.copy()
    y[:, 0] += effect_path

    names = ["treated"] + [f"donor_{j:02d}" for j in range(1, cfg.n_donors + 1)]
    df = pd.DataFrame({
        "unit": np.tile(names, cfg.n_periods),
        "period": np.repeat(np.arange(cfg.n_periods), n_units),
        "Y": y.ravel(),
    })
    roles = dict(unit="unit", period="period", outcome="Y", treated_unit="treated",
                 treatment_period=cfg.treatment_period)
    if cfg.n_covariates:                # drawn after the outcome, which stays unchanged
        mixing = rng.normal(0, 1, (cfg.n_factors, cfg.n_covariates))
        traits = loadings @ mixing + rng.normal(0, 0.1, (n_units, cfg.n_covariates))
        names_x = [f"X{k + 1}" for k in range(cfg.n_covariates)]
        for k, name in enumerate(names_x):
            df[name] = np.tile(traits[:, k], cfg.n_periods)
        roles["covariates"] = names_x
    return df, dict(true_effect=float(cfg.effect), estimand=Msg("estimand.sc"),
                    true_weights=dict(zip(names[1:], true_w.round(4))), roles=roles)


# --------------------------------------------------------------------------
# Double Machine Learning (partially linear model)
# --------------------------------------------------------------------------
@dataclass
class DMLWorldConfig:
    n: int = 1000
    theta: float = 0.5
    n_covariates: int = 10
    nonlinearity: float = 1.0           # 0 = linear confounding, 1+ = strongly non-linear
    noise_sd: float = 1.0
    binary_treatment: int = 0           # 1: D drawn as 0/1 with probability e(X) in [0.05, 0.95]
    heterogeneity: float = 0.0          # effect theta + h (X2^2 - 4/3): its mean over X is theta
    seed: int = 42


def dml_world(cfg: DMLWorldConfig) -> tuple[pd.DataFrame, dict]:
    """theta(X) = theta + heterogeneity * (X2^2 - 4/3), so the ATE is theta
    (E[X2^2] = 4/3 for X2 uniform on [-2, 2]). Treatment intensity depends on
    X2^2 too, so with heterogeneity the partially linear theta, which weights
    each X by Var(D | X), is not the ATE; AIPW (binary treatment) targets it."""
    if cfg.n_covariates < 3:
        raise LocalizedError("err.dml_world_covariates")
    rng = np.random.default_rng(cfg.seed)
    x = rng.uniform(-2, 2, (cfg.n, cfg.n_covariates))
    a = cfg.nonlinearity
    m = 0.5 * x[:, 0] + a * (np.sin(2 * x[:, 0]) + 0.5 * x[:, 1] ** 2) + 0.3 * x[:, 2]
    g = x[:, 0] + a * (2 * np.cos(x[:, 0]) * x[:, 1] + x[:, 1] ** 2 + np.abs(x[:, 2]))
    if cfg.binary_treatment:
        e = np.clip(1 / (1 + np.exp(-(m - 0.5 * a))), 0.05, 0.95)
        d = (rng.uniform(size=cfg.n) < e).astype(float)
    else:
        d = m + rng.normal(0, 1, cfg.n)
    effect = cfg.theta + cfg.heterogeneity * (x[:, 1] ** 2 - 4 / 3)
    y = effect * d + g + rng.normal(0, cfg.noise_sd, cfg.n)
    cols = {f"X{k + 1}": x[:, k] for k in range(cfg.n_covariates)}
    df = pd.DataFrame({"Y": y, "D": d, **cols})
    return df, dict(true_effect=float(cfg.theta), estimand=Msg("estimand.dml"),
                    roles=dict(outcome="Y", treatment="D", covariates=list(cols)))


# --------------------------------------------------------------------------
# Interrupted Time Series (one series, no control group)
# --------------------------------------------------------------------------
@dataclass
class ITSWorldConfig:
    n_pre: int = 24
    n_post: int = 12
    level_change: float = -2.0          # jump at the first treated period
    slope_change: float = 0.0           # change of slope per period after it
    pre_trend: float = 0.1              # underlying slope, which continues without treatment
    autocorrelation: float = 0.3        # AR(1) coefficient of the errors
    curvature: float = 0.0              # threat: the untreated path bends, so the line extrapolates wrongly
    noise_sd: float = 1.0               # stationary sd of the errors
    seed: int = 42


def its_world(cfg: ITSWorldConfig) -> tuple[pd.DataFrame, dict]:
    if cfg.n_pre < 3 or cfg.n_post < 2:
        raise LocalizedError("err.its_too_short", pre=cfg.n_pre, post=cfg.n_post, min_pre=3, min_post=2)
    if not -1 < cfg.autocorrelation < 1:
        raise LocalizedError("err.its_autocorrelation", value=cfg.autocorrelation)
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n_pre + cfg.n_post
    k = np.arange(n) - cfg.n_pre                       # periods since the intervention
    innovations = rng.normal(0, cfg.noise_sd * np.sqrt(1 - cfg.autocorrelation ** 2), n)
    e = np.empty(n)
    e[0] = rng.normal(0, cfg.noise_sd)                 # drawn from the stationary distribution
    for t in range(1, n):
        e[t] = cfg.autocorrelation * e[t - 1] + innovations[t]
    y0 = 10 + cfg.pre_trend * k + cfg.curvature * (k / cfg.n_pre) ** 2 + e
    effect = np.where(k >= 0, cfg.level_change + cfg.slope_change * k, 0.0)
    df = pd.DataFrame({"period": np.arange(n), "Y": y0 + effect})
    return df, dict(true_effect=float(effect[k >= 0].mean()), estimand=Msg("estimand.its"),
                    roles=dict(outcome="Y", period="period", treatment_period=cfg.n_pre))

# --------------------------------------------------------------------------
# Triple differences (course lecture 12)
# --------------------------------------------------------------------------
@dataclass
class DDDWorldConfig:
    n_states: int = 40
    share_treated_states: float = 0.5
    units_per_cell: int = 5             # individuals per state and subgroup
    n_periods: int = 10
    treatment_period: int = 5
    effect: float = 1.0                 # on the targeted subgroup G in treated states
    state_trend: float = 0.0            # per-period drift of the treated states, G and B alike
    group_trend: float = 0.0            # per-period drift of G relative to B, in every state
    state_shock_sd: float = 0.2         # state x period shocks, shared by G and B
    noise_sd: float = 1.0
    seed: int = 42


def ddd_world(cfg: DDDWorldConfig) -> tuple[pd.DataFrame, dict]:
    """A policy in the treated states S reaches subgroup G only. The state
    drift biases the DiD across states, the group drift the DiD within the
    treated states; the triple difference removes both."""
    if cfg.n_states < 4 or not 0 < cfg.share_treated_states < 1 or cfg.units_per_cell < 1             or not 1 <= cfg.treatment_period < cfg.n_periods:
        raise LocalizedError("err.ddd_world")
    rng = np.random.default_rng(cfg.seed)
    n_treated = min(cfg.n_states - 2, max(2, int(round(cfg.n_states * cfg.share_treated_states))))
    treated_state = np.zeros(cfg.n_states, dtype=int)
    treated_state[rng.choice(cfg.n_states, n_treated, replace=False)] = 1
    state_fe = rng.normal(0, 1, cfg.n_states)
    shocks = rng.normal(0, cfg.state_shock_sd, (cfg.n_states, cfg.n_periods))
    time_fe = np.cumsum(rng.normal(0.05, 0.1, cfg.n_periods))
    rows = []
    unit = 0
    centred = np.arange(cfg.n_periods) - cfg.treatment_period
    post = (np.arange(cfg.n_periods) >= cfg.treatment_period).astype(int)
    for s in range(cfg.n_states):
        for g in (0, 1):
            for _ in range(cfg.units_per_cell):
                y0 = (state_fe[s] + rng.normal(0, 1) + 0.5 * g + time_fe + shocks[s]
                      + cfg.state_trend * treated_state[s] * centred + cfg.group_trend * g * centred
                      + rng.normal(0, cfg.noise_sd, cfg.n_periods))
                d = treated_state[s] * g * post
                rows.append(pd.DataFrame({"unit": unit, "period": np.arange(cfg.n_periods), "state": s, "G": g,
                                          "S": treated_state[s], "D": d, "Y": y0 + cfg.effect * d}))
                unit += 1
    df = pd.concat(rows, ignore_index=True)
    return df, dict(true_effect=float(cfg.effect), treatment_period=cfg.treatment_period)


# --------------------------------------------------------------------------
# Regression kink (course lecture 17)
# --------------------------------------------------------------------------
@dataclass
class KinkWorldConfig:
    n: int = 3000
    effect: float = 1.5                 # dY/dB: the causal effect of the benefit
    slope_below: float = 0.8            # benefit schedule: slope of B in X below the kink
    slope_above: float = 0.2            # ... and above it
    benefit_noise: float = 0.0          # > 0: B deviates from the rule (fuzzy kink)
    curvature: float = 0.4              # smooth (quadratic) direct effect of X on Y
    noise_sd: float = 0.3
    seed: int = 42


def kink_world(cfg: KinkWorldConfig) -> tuple[pd.DataFrame, dict]:
    """X uniform on [-1, 1], kink at 0. The benefit follows the rule
    B = 0.5 + slope_below * min(X, 0) + slope_above * max(X, 0) (plus noise if
    fuzzy); Y = effect * B + 0.5 X + curvature X^2 + e, so the outcome's slope
    changes by effect * (slope_above - slope_below) at the kink and nowhere
    else."""
    rng = np.random.default_rng(cfg.seed)
    x = rng.uniform(-1, 1, cfg.n)
    rule = 0.5 + cfg.slope_below * np.minimum(x, 0) + cfg.slope_above * np.maximum(x, 0)
    b = rule + rng.normal(0, cfg.benefit_noise, cfg.n) if cfg.benefit_noise > 0 else rule
    y = cfg.effect * b + 0.5 * x + cfg.curvature * x ** 2 + rng.normal(0, cfg.noise_sd, cfg.n)
    df = pd.DataFrame({"X": x, "B": b, "Y": y})
    return df, dict(true_effect=float(cfg.effect), rule_kink=float(cfg.slope_above - cfg.slope_below),
                    outcome_kink=float(cfg.effect * (cfg.slope_above - cfg.slope_below)), cutoff=0.0)


# --------------------------------------------------------------------------
# Mediation (course lecture 20)
# --------------------------------------------------------------------------
@dataclass
class MediationWorldConfig:
    n: int = 1000
    t_on_m: float = 1.0                 # a: effect of T on M
    m_on_y: float = 0.5                 # b: effect of M on Y
    direct: float = 0.5                 # d: effect of T on Y not through M
    interaction: float = 0.0            # effect of T x M on Y
    binary_mediator: int = 0            # 1: M = 1(latent mediator > 0.5)
    error_correlation: float = 0.0      # corr of the M and Y errors: unmeasured M-Y confounder
    post_treatment: float = 0.0         # T -> Z, and Z -> M and Z -> Y: a post-treatment confounder
    seed: int = 42


def mediation_world(cfg: MediationWorldConfig) -> tuple[pd.DataFrame, dict]:
    """Randomized T, covariate X, mediator M, outcome Y; optional post-treatment
    confounder Z. The true effects are sample averages of the potential
    outcomes Y(t, M(t')) computed with each unit's own errors (Z following t
    in Y(t, m), the convention of the natural effects)."""
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n
    x = rng.normal(0, 1, n)
    t = rng.binomial(1, 0.5, n).astype(float)
    e_m = rng.normal(0, 1, n)
    e_y = cfg.error_correlation * e_m + np.sqrt(1 - cfg.error_correlation ** 2) * rng.normal(0, 1, n)
    e_z = rng.normal(0, 1, n)
    z_of = lambda tt: cfg.post_treatment * tt + e_z                                          # noqa: E731

    def m_of(tt):
        latent = 0.5 + cfg.t_on_m * tt + 0.5 * x + 0.5 * cfg.post_treatment * z_of(tt) + e_m
        return (latent > 0.5).astype(float) if cfg.binary_mediator else latent

    def y_of(tt, mm):
        return (1 + cfg.direct * tt + cfg.m_on_y * mm + cfg.interaction * tt * mm + 0.5 * x
                + 0.5 * cfg.post_treatment * z_of(tt) + e_y)

    m1, m0 = m_of(1.0), m_of(0.0)
    m = np.where(t == 1, m1, m0)
    y = y_of(t, m)
    m_ref = float(np.median(m))
    truth = dict(total=float(np.mean(y_of(1.0, m1) - y_of(0.0, m0))),
                 acme_1=float(np.mean(y_of(1.0, m1) - y_of(1.0, m0))),
                 acme_0=float(np.mean(y_of(0.0, m1) - y_of(0.0, m0))),
                 ande_1=float(np.mean(y_of(1.0, m1) - y_of(0.0, m1))),
                 ande_0=float(np.mean(y_of(1.0, m0) - y_of(0.0, m0))),
                 acde=float(np.mean(y_of(1.0, np.full(n, m_ref)) - y_of(0.0, np.full(n, m_ref)))),
                 m_ref=m_ref)
    df = pd.DataFrame({"T": t, "M": m, "Y": y, "X": x})
    if cfg.post_treatment:
        df["Z"] = z_of(t)
    return df, truth


# --------------------------------------------------------------------------
# Interference (course lecture 21)
# --------------------------------------------------------------------------
@dataclass
class NetworkWorldConfig:
    n: int = 300
    n_treated: int = 100
    radius: float = 0.065               # units closer than this (in the unit square) are neighbours
    direct: float = 1.0                 # effect of one's own treatment
    spillover: float = 0.5              # effect of having at least one treated neighbour
    noise_sd: float = 1.0
    seed: int = 42


def network_world(cfg: NetworkWorldConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """A random geometric network, one complete randomization, and outcomes
    Y = base + direct z + spillover 1[a neighbour is treated] (no interaction).
    Returns (y, z, adjacency, truth)."""
    if not 0 < cfg.n_treated < cfg.n:
        raise LocalizedError("err.network_treated", n=cfg.n, m=cfg.n_treated)
    rng = np.random.default_rng(cfg.seed)
    points = rng.uniform(size=(cfg.n, 2))
    dist = np.sqrt(((points[:, None] - points[None]) ** 2).sum(-1))
    adjacency = ((dist < cfg.radius) & (dist > 0)).astype(float)
    base = rng.normal(0, cfg.noise_sd, cfg.n)
    z = np.zeros(cfg.n)
    z[rng.choice(cfg.n, cfg.n_treated, replace=False)] = 1
    spill = (adjacency @ z) > 0
    y = base + cfg.direct * z + cfg.spillover * spill
    truth = dict(direct=cfg.direct, spillover=cfg.spillover, total=cfg.direct + cfg.spillover)
    return y, z, adjacency, truth


@dataclass
class TwoStageWorldConfig:
    n_groups: int = 40
    group_size: int = 20
    low: float = 0.25                   # saturation of half the groups
    high: float = 0.75                  # saturation of the other half
    direct: float = 1.0
    spillover: float = 1.0              # effect of the share of the other group members treated
    group_sd: float = 1.0
    noise_sd: float = 1.0
    seed: int = 42


def two_stage_world(cfg: TwoStageWorldConfig) -> tuple[pd.DataFrame, dict]:
    """Two-stage randomization: half the groups (at random) get the high
    saturation; within each group round(saturation x size) units are treated
    at random. Y = group effect + direct z + spillover x (share of the other
    members treated) + noise. True Hudgens-Halloran effects, with k the
    number treated and n the group size: direct(a) = direct - spillover/(n-1);
    indirect = spillover (k1 - k0)/(n-1); total = direct + spillover
    (k1 - 1 - k0)/(n-1); overall = (direct + spillover)(k1 - k0)/n."""
    rng = np.random.default_rng(cfg.seed)
    n = cfg.group_size
    if n < 2 or cfg.n_groups < 4:
        raise LocalizedError("err.two_stage_size")
    k_low, k_high = round(cfg.low * n), round(cfg.high * n)
    if not (1 <= k_low < n and 1 <= k_high < n) or k_low == k_high:
        raise LocalizedError("err.two_stage_saturations")
    high_groups = set(rng.permutation(cfg.n_groups)[:cfg.n_groups // 2])
    rows = []
    for g in range(cfg.n_groups):
        k = k_high if g in high_groups else k_low
        z = np.zeros(n)
        z[rng.choice(n, k, replace=False)] = 1
        share_others = (k - z) / (n - 1)
        y = (rng.normal(0, cfg.group_sd) + cfg.direct * z + cfg.spillover * share_others
             + rng.normal(0, cfg.noise_sd, n))
        rows.append(pd.DataFrame({"group": g, "saturation": k / n, "Z": z, "Y": y}))
    df = pd.concat(rows, ignore_index=True)
    s = cfg.spillover
    truth = dict(direct_low=cfg.direct - s / (n - 1), direct_high=cfg.direct - s / (n - 1),
                 indirect=s * (k_high - k_low) / (n - 1), total=cfg.direct + s * (k_high - 1 - k_low) / (n - 1),
                 overall=(cfg.direct + s) * (k_high - k_low) / n)
    return df, truth

