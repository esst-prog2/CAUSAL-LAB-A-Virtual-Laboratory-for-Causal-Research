"""
Matched difference-in-differences (course lecture 13, slide 25).

Each treated unit is matched, without replacement, to its nearest
never-treated unit, and the event study is run on the matched sample with
pair-by-period fixed effects:
    Y_mt = a_m + l_r(m),t + sum_{k != -1} theta_k 1{t = t*_m + k} Treated_m + e_mt.
With one treated and one control per pair, theta_k is the mean over pairs of
the within-pair DiD between period t* + k and t* - 1; SEs are clustered by
pair. The lecture's warning, after Daw & Hatfield (2018): match on
covariates that predict outcome trends, not on pre-period outcomes. When the
treated and control populations differ in level and outcomes have a
transitory component, controls matched on a pre-period outcome are chosen
for an unusually high (or low) draw, which regresses to the mean afterwards
and biases the DiD, even when parallel trends hold in the full sample.

The simulated world: Y_it = mu_i + beta X_i t + effect D_it + u_it, u an
AR(1) with correlation rho, mu higher for the treated population, X (which
drives trends) also more common among the treated. Unmatched DiD is biased by
the X-driven trends; matching on X removes that bias; matching on the last
pre-period outcome (alone or with X) adds regression to the mean.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from causal_lab.utils.i18n import LocalizedError

MATCH_ON = ("none", "covariate", "pre_outcome", "both")


def _match(treated_x: np.ndarray, control_x: np.ndarray) -> np.ndarray:
    """Greedy nearest-neighbour matching without replacement on standardized columns; returns control indices."""
    allx = np.vstack([treated_x, control_x])
    scale = allx.std(axis=0, ddof=1)
    scale[scale == 0] = 1.0
    t, c = treated_x / scale, control_x / scale
    if len(c) < len(t):
        raise LocalizedError("err.mdid_controls", treated=len(t), controls=len(c))
    dist = ((t[:, None, :] - c[None, :, :]) ** 2).sum(axis=2)
    out = np.full(len(t), -1)
    used = np.zeros(len(c), bool)
    for i in np.argsort(dist.min(axis=1)):                       # closest treated units first
        d = np.where(used, np.inf, dist[i])
        j = int(np.argmin(d))
        out[i], used[j] = j, True
    return out


@dataclass(frozen=True)
class MatchedDiDResult:
    event_study: pd.DataFrame     # rel_period, estimate, se, ci_low, ci_high
    att: float                    # mean of the post-period coefficients
    att_se: float
    n_pairs: int
    pre_gap: float                # mean treated-minus-control outcome in the last pre-period


def matched_did(y: np.ndarray, treated: np.ndarray, event: int, covariates: np.ndarray | None,
                match_on: str = "covariate") -> MatchedDiDResult:
    """y: units x periods; treated: bool per unit (all treated at period index `event`)."""
    if match_on not in MATCH_ON:
        raise LocalizedError("err.mdid_match_on")
    if not 1 <= event < y.shape[1]:
        raise LocalizedError("err.mdid_event")
    ti, ci = np.flatnonzero(treated), np.flatnonzero(~treated)
    if len(ti) < 2:
        raise LocalizedError("err.mdid_controls", treated=len(ti), controls=len(ci))
    if match_on == "none":
        yt, yc = y[ti], y[ci]
        diff = (yt - yt[:, [event - 1]]).mean(axis=0) - (yc - yc[:, [event - 1]]).mean(axis=0)
        vt = (yt - yt[:, [event - 1]]).var(axis=0, ddof=1) / len(ti)
        vc = (yc - yc[:, [event - 1]]).var(axis=0, ddof=1) / len(ci)
        se, n_cl = np.sqrt(vt + vc), len(ti) + len(ci)
        post = (yt[:, event:].mean(axis=1) - yt[:, event - 1]), (yc[:, event:].mean(axis=1) - yc[:, event - 1])
        att = float(post[0].mean() - post[1].mean())
        att_se = float(np.sqrt(post[0].var(ddof=1) / len(ti) + post[1].var(ddof=1) / len(ci)))
        gap = float(yt[:, event - 1].mean() - yc[:, event - 1].mean())
        pairs = len(ti)
    else:
        parts = []
        if match_on in ("covariate", "both"):
            if covariates is None:
                raise LocalizedError("err.mdid_match_on")
            parts.append(np.asarray(covariates, float).reshape(len(y), -1))
        if match_on in ("pre_outcome", "both"):
            parts.append(y[:, [event - 1]])
        x = np.column_stack(parts)
        m = ci[_match(x[ti], x[ci])]
        pair = (y[ti] - y[ti][:, [event - 1]]) - (y[m] - y[m][:, [event - 1]])
        diff = pair.mean(axis=0)
        se, n_cl = pair.std(axis=0, ddof=1) / np.sqrt(len(ti)), len(ti)
        post = pair[:, event:].mean(axis=1)
        att, att_se = float(post.mean()), float(post.std(ddof=1) / np.sqrt(len(ti)))
        gap = float((y[ti, event - 1] - y[m, event - 1]).mean())
        pairs = len(ti)
    crit = stats.t.ppf(0.975, n_cl - 1)
    rel = np.arange(y.shape[1]) - event
    keep = rel != -1
    es = pd.DataFrame({"rel_period": rel[keep], "estimate": diff[keep], "se": se[keep]})
    es["ci_low"], es["ci_high"] = es["estimate"] - crit * es["se"], es["estimate"] + crit * es["se"]
    return MatchedDiDResult(es, att, att_se, pairs, gap)


# ---------------------------------------------------------------- world
@dataclass(frozen=True)
class MatchedWorldConfig:
    treated: int = 100
    controls: int = 400
    periods: int = 8
    event: int = 4
    effect: float = 1.0
    level_gap: float = 1.0        # treated population's mean level above the controls'
    trend_on_x: float = 0.3       # trend per period per unit of X
    x_gap: float = 1.0            # mean X of the treated above the controls'
    rho: float = 0.5              # persistence of the transitory component
    transitory_sd: float = 1.0
    seed: int = 42


def matched_world(cfg: MatchedWorldConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    if not 1 <= cfg.event < cfg.periods or cfg.treated < 2 or cfg.controls < cfg.treated:
        raise LocalizedError("err.mdid_controls", treated=cfg.treated, controls=cfg.controls)
    rng = np.random.default_rng(cfg.seed)
    n = cfg.treated + cfg.controls
    treated = np.arange(n) < cfg.treated
    x = rng.standard_normal(n) + cfg.x_gap * treated
    mu = rng.standard_normal(n) + cfg.level_gap * treated
    rho = float(np.clip(cfg.rho, -0.99, 0.99))
    u = np.empty((n, cfg.periods))
    u[:, 0] = rng.normal(0, cfg.transitory_sd, n)
    for t in range(1, cfg.periods):
        u[:, t] = rho * u[:, t - 1] + np.sqrt(1 - rho ** 2) * rng.normal(0, cfg.transitory_sd, n)
    t_idx = np.arange(cfg.periods)
    d = treated[:, None] & (t_idx[None, :] >= cfg.event)
    y = mu[:, None] + cfg.trend_on_x * x[:, None] * t_idx[None, :] + cfg.effect * d + u
    return y, treated, x, dict(effect=cfg.effect)
