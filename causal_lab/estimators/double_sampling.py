"""
Double sampling for nonignorable attrition (course lecture 23; Coppock, Gerber, Green & Kern 2017).

In a randomized experiment, outcomes are missing for the attriters (R = 0),
possibly because of their outcome. By total probability, in each arm d,

    E[Y | D = d] = E[Y | D = d, R = 1] Pr(R = 1 | d) + E[Y | D = d, R = 0] Pr(R = 0 | d),

and the second term is not identified. Double sampling: follow up a random
share f of the attriters at extra cost and obtain the outcome of those who
respond to the follow-up (S = 1). Because the follow-up sample is random
among attriters, each follow-up respondent stands for 1/f attriters, and
only the attriters who were followed up and still did not respond remain
unknown. The unknown share falls from Pr(R = 0) to

    Pr(R = 0) * Pr(S = 0 | R = 0, followed up).

With a bounded outcome Y in [y_min, y_max], worst-case (Manski) bounds on
each arm's mean put the unknown outcomes at y_min or y_max:

    low_d  = [sum_{R=1} Y + w sum_{followed, S=1} Y + w n_{followed, S=0} y_min] / n_d,

with w = (attriters / followed-up attriters) in arm d, the realized follow-up
share (a ratio estimator, equal to 1/f when exactly a share f is followed up;
an arm with no attriter followed up keeps all its attriters unknown), and the bounds on the ATE are low_1 - high_0 and high_1 - low_0. Without
follow-up they are the plain Manski bounds; with a complete follow-up they
collapse to a point. Inference: bootstrap standard errors of each bound and
the Imbens-Manski interval.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from causal_lab.estimators.bounds import imbens_manski_ci
from causal_lab.utils.i18n import LocalizedError

DRAWS = 300


def _arm_bounds(y, r, followed, s, use_followup: bool, y_min, y_max) -> tuple[float, float]:
    """Each followed-up attriter stands for (attriters / followed-up attriters) of the arm: the
    realized follow-up share, so an arm whose attriters were not followed up keeps them all unknown."""
    n = len(y)
    known = np.sum(y[r == 1])
    attriters = int(np.sum(r == 0))
    fu = (r == 0) & (followed == 1)
    if use_followup and fu.any():
        weight = attriters / int(fu.sum())
        known += np.sum(y[fu & (s == 1)]) * weight
        unknown = np.sum(fu & (s == 0)) * weight
    else:
        unknown = float(attriters)
    return (known + unknown * y_min) / n, (known + unknown * y_max) / n


def _bounds(y, d, r, followed, s, use_followup, y_min, y_max) -> tuple[float, float]:
    lo1, hi1 = _arm_bounds(y[d == 1], r[d == 1], followed[d == 1], s[d == 1], use_followup, y_min, y_max)
    lo0, hi0 = _arm_bounds(y[d == 0], r[d == 0], followed[d == 0], s[d == 0], use_followup, y_min, y_max)
    return lo1 - hi0, hi1 - lo0


@dataclass(frozen=True)
class DoubleSamplingResult:
    table: pd.DataFrame        # design, low, high, width, se_low, se_high, ci_low, ci_high
    complete_case: float
    missing_share: float
    unknown_share: float


def double_sampling_bounds(y, d, r, followed, s, f: float, y_min: float, y_max: float, draws: int = DRAWS,
                           seed: int = 0, level: float = 0.95) -> DoubleSamplingResult:
    """y is used only where observed: R = 1, or followed up with S = 1. `followed` marks the
    attriters drawn for follow-up (planned share f of them; the realized share in each arm is
    used as the weight), `s` the follow-up respondents."""
    y = np.asarray(y, float)
    d, r, followed, s = (np.asarray(v, int) for v in (d, r, followed, s))
    if d.min() == d.max() or not 0 <= f <= 1 or y_min >= y_max:
        raise LocalizedError("err.dsamp_config")
    seen = (r == 1) | ((followed == 1) & (s == 1))
    if np.any((y[seen] < y_min) | (y[seen] > y_max)):
        raise LocalizedError("err.dsamp_range", low=y_min, high=y_max)
    y = np.where(seen, y, 0.0)                            # unseen values are never read
    designs = {"no_followup": False, "double_sampling": f > 0}
    point = {k: _bounds(y, d, r, followed, s, v, y_min, y_max) for k, v in designs.items()}
    rng = np.random.default_rng(seed)
    boot = {k: [] for k in designs}
    n = len(y)
    for _ in range(draws):
        i = rng.integers(0, n, n)
        if d[i].min() == d[i].max():
            continue
        for k, v in designs.items():
            boot[k].append(_bounds(y[i], d[i], r[i], followed[i], s[i], v, y_min, y_max))
    rows = []
    for k, (lo, hi) in point.items():
        sd = np.asarray(boot[k]).std(axis=0, ddof=1)
        ci = imbens_manski_ci(lo, hi, float(sd[0]), float(sd[1]), level)
        rows.append({"design": k, "low": lo, "high": hi, "width": hi - lo, "se_low": float(sd[0]),
                     "se_high": float(sd[1]), "ci_low": float(ci[0]), "ci_high": float(ci[1])})
    cc = float(y[(d == 1) & (r == 1)].mean() - y[(d == 0) & (r == 1)].mean())
    unknown = float(np.mean(r == 0) * (1 - np.mean(s[(r == 0) & (followed == 1)])) if f > 0 else np.mean(r == 0))
    return DoubleSamplingResult(pd.DataFrame(rows), cc, float(np.mean(r == 0)), unknown)


# ---------------------------------------------------------------- world
@dataclass(frozen=True)
class DoubleSamplingConfig:
    """Binary outcome; attrition depends on the outcome and on treatment (nonignorable).
    A share f of attriters is followed up; each responds with probability `followup_response`."""
    n: int = 1000
    effect: float = 0.1               # on Pr(Y = 1)
    base_rate: float = 0.5
    attrition_if_0: float = 0.15      # Pr(R = 0) for Y = 0 ...
    attrition_if_1: float = 0.35      # ... and for Y = 1 (more attrition among Y = 1)
    treated_attrition_shift: float = -0.2   # treatment changes attrition among Y = 1 only (differential)
    followup_share: float = 0.3
    followup_response: float = 0.8
    seed: int = 0


def double_sampling_world(cfg: DoubleSamplingConfig):
    """(y, d, r, followed, s, true ATE); y holds every unit's outcome but only seen values are used."""
    if cfg.n < 40 or not 0 <= cfg.followup_share <= 1 or not 0 <= cfg.followup_response <= 1:
        raise LocalizedError("err.dsamp_config")
    rng = np.random.default_rng(cfg.seed)
    d = rng.permutation(np.r_[np.ones(cfg.n // 2, int), np.zeros(cfg.n - cfg.n // 2, int)])
    p = np.clip(cfg.base_rate + cfg.effect * d, 0, 1)
    y = (rng.uniform(size=cfg.n) < p).astype(float)
    miss = np.clip(np.where(y == 1, cfg.attrition_if_1 + cfg.treated_attrition_shift * d, cfg.attrition_if_0), 0, 1)
    r = (rng.uniform(size=cfg.n) >= miss).astype(int)
    followed = ((r == 0) & (rng.uniform(size=cfg.n) < cfg.followup_share)).astype(int)
    s = ((followed == 1) & (rng.uniform(size=cfg.n) < cfg.followup_response)).astype(int)
    return y, d, r, followed, s, float(cfg.effect)


def double_sampling_study(cfg: DoubleSamplingConfig, reps: int = 300, draws: int = 100) -> pd.DataFrame:
    """Containment of the true ATE by the bounds and intervals, mean width, and complete-case bias."""
    hits = {k: {"bounds": [], "ci": [], "width": []} for k in ("no_followup", "double_sampling")}
    cc = []
    for rep in range(reps):
        y, d, r, fol, s, tau = double_sampling_world(DoubleSamplingConfig(**{**cfg.__dict__, "seed": cfg.seed + rep + 1}))
        res = double_sampling_bounds(y, d, r, fol, s, cfg.followup_share, 0.0, 1.0, draws=draws, seed=rep)
        cc.append(res.complete_case - tau)
        for _, row in res.table.iterrows():
            h = hits[row["design"]]
            h["bounds"].append(row["low"] <= tau <= row["high"])
            h["ci"].append(row["ci_low"] <= tau <= row["ci_high"])
            h["width"].append(row["width"])
    return pd.DataFrame([{"design": k, "bounds_contain": float(np.mean(v["bounds"])), "ci_cover": float(np.mean(v["ci"])),
                          "mean_width": float(np.mean(v["width"]))} for k, v in hits.items()]
                        ).assign(complete_case_bias=float(np.mean(cc)))
