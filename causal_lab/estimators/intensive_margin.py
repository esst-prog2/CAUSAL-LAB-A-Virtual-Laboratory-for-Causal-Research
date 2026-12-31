"""
Extensive and intensive margins of a nonnegative outcome with a mass at zero (course lecture 11).

Hours, spending, tax payments: treatment can move units into or out of
Y > 0 (extensive margin) and change the level among those with Y > 0
(intensive margin). With potential outcomes (Y0, Y1) there are four groups
(Staub 2014): never-participants (0, 0), switchers in (0, +), switchers out
(+, 0) and always-participants P (+, +). The intensive-margin effect is

    tau_P = E[Y1 - Y0 | Y0 > 0, Y1 > 0].

Comparing E[Y | Y > 0, D = 1] with E[Y | Y > 0, D = 0] mixes tau_P with a
change in who is positive. Under monotonicity, 1{Y1 > 0} >= 1{Y0 > 0}, the
positive controls are all in P and the positive treated are P plus a share
q = (p1 - p0) / p1 of switchers, so Lee's (2009) trimming bounds tau_P:
drop the top (lower bound) or bottom (upper bound) q of the positive treated
outcomes. This is bounds._lee with "observed" = Y > 0.

With a discrete covariate X the same trimming can be done within each cell
and the cell bounds averaged with weights Pr(X = x | P), proportional to
Pr(X = x) * min(p1(x), p0(x)). Two gains (Lee 2009; Semenova 2025; Samii,
Wang & Zhou 2026): the bounds are tighter when X predicts the outcome, and
monotonicity is only needed within cells, so its direction may differ across
cells (the trimmed arm is chosen cell by cell). Inference: bootstrap standard
errors of each bound and the Imbens-Manski interval.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from causal_lab.estimators.bounds import _lee, imbens_manski_ci
from causal_lab.utils.i18n import LocalizedError

DRAWS = 300


def _check(y, d):
    if np.any(y < 0) or np.isnan(y).any():
        raise LocalizedError("err.imarg_negative")
    if d.min() == d.max():
        raise LocalizedError("err.no_variation", column="D")
    if not (y[d == 1] > 0).any() or not (y[d == 0] > 0).any():
        raise LocalizedError("err.imarg_no_positive")


def _unconditional(y, d) -> tuple[float, float]:
    r = _lee(y, d, y > 0)
    return r["low"], r["high"]


def _conditional(y, d, x) -> tuple[float, float] | None:
    lows, highs, weights = [], [], []
    for v in np.unique(x):
        c = x == v
        yc, dc = y[c], d[c]
        if dc.min() == dc.max() or not (yc[dc == 1] > 0).any() or not (yc[dc == 0] > 0).any():
            return None                                  # a cell without both arms positive: not defined
        r = _lee(yc, dc, yc > 0)
        lows.append(r["low"])
        highs.append(r["high"])
        weights.append(c.mean() * min(r["p1"], r["p0"]))
    w = np.asarray(weights) / np.sum(weights)
    return float(w @ lows), float(w @ highs)


def _naive(y, d) -> float:
    return float(y[(d == 1) & (y > 0)].mean() - y[(d == 0) & (y > 0)].mean())


@dataclass(frozen=True)
class MarginResult:
    table: pd.DataFrame        # estimand, low, high, se_low, se_high, ci_low, ci_high
    p1: float
    p0: float
    ate: float
    extensive: float           # p1 - p0
    naive: float               # difference in means among the positive


def margin_bounds(y, d, x=None, draws: int = DRAWS, seed: int = 0, level: float = 0.95) -> MarginResult:
    y, d = np.asarray(y, float), np.asarray(d, int)
    _check(y, d)
    x = None if x is None else np.asarray(x)
    rows = {"unconditional": _unconditional(y, d)}
    if x is not None:
        cond = _conditional(y, d, x)
        if cond is None:
            raise LocalizedError("err.imarg_cell")
        rows["conditional"] = cond
    rng = np.random.default_rng(seed)
    boot = {k: [] for k in rows}
    n = len(y)
    for _ in range(draws):
        i = rng.integers(0, n, n)
        yb, db = y[i], d[i]
        if db.min() == db.max() or not (yb[db == 1] > 0).any() or not (yb[db == 0] > 0).any():
            continue
        boot["unconditional"].append(_unconditional(yb, db))
        if x is not None:
            c = _conditional(yb, db, x[i])
            if c is not None:
                boot["conditional"].append(c)
    out = []
    for k, (lo, hi) in rows.items():
        b = np.asarray(boot[k])
        se_lo, se_hi = (b.std(axis=0, ddof=1) if len(b) > 2 else (np.nan, np.nan))
        ci = imbens_manski_ci(lo, hi, float(se_lo), float(se_hi), level)
        out.append({"estimand": k, "low": lo, "high": hi, "se_low": float(se_lo), "se_high": float(se_hi),
                    "ci_low": float(ci[0]), "ci_high": float(ci[1])})
    p1, p0 = float((y[d == 1] > 0).mean()), float((y[d == 0] > 0).mean())
    return MarginResult(pd.DataFrame(out), p1, p0, float(y[d == 1].mean() - y[d == 0].mean()), p1 - p0, _naive(y, d))


# ---------------------------------------------------------------- world
@dataclass(frozen=True)
class MarginWorldConfig:
    """A randomized experiment with a nonnegative outcome. X in {0, 1, 2} shifts both the
    chance of a positive outcome and its level. In "mixed" the treatment pushes cell X = 2
    out of participation (monotonicity holds within cells, in opposite directions)."""
    n: int = 2000
    scenario: str = "monotone"          # or "mixed"
    intensive_effect: float = 0.5       # effect on the level for always-participants
    extensive_effect: float = 0.15      # shift in the participation probability
    switcher_shift: float = 1.0         # switchers' level relative to always-participants (selection)
    seed: int = 0


SCENARIOS = ("monotone", "mixed")


def margin_world(cfg: MarginWorldConfig):
    """(y, d, x, tau_P) with tau_P the population intensive-margin effect (computed exactly from the units' types)."""
    if cfg.scenario not in SCENARIOS or cfg.n < 50 or not 0 <= cfg.extensive_effect < 0.5:
        raise LocalizedError("err.imarg_config")
    rng = np.random.default_rng(cfg.seed)
    x = rng.integers(0, 3, cfg.n)
    u = rng.uniform(0, 1, cfg.n)                       # latent participation propensity
    base = np.array([0.35, 0.5, 0.65])[x]
    shift = np.full(cfg.n, cfg.extensive_effect)
    if cfg.scenario == "mixed":
        shift = np.where(x == 2, -cfg.extensive_effect, shift)
    part0 = u < base
    part1 = u < base + shift                           # monotone within each cell
    level = np.exp(0.3 * x + rng.normal(0, 0.5, cfg.n))
    # units that participate in one state only sit lower in the level distribution (selection)
    switcher = part0 != part1
    level = np.where(switcher, level * np.exp(-cfg.switcher_shift * 0.5), level)
    y0 = np.where(part0, level, 0.0)
    y1 = np.where(part1, level + cfg.intensive_effect * (1 + 0.5 * x), 0.0)
    d = rng.permutation(np.r_[np.ones(cfg.n // 2, int), np.zeros(cfg.n - cfg.n // 2, int)])
    p = part0 & part1
    tau_p = float((y1[p] - y0[p]).mean())
    return np.where(d == 1, y1, y0), d, x, tau_p


def margin_study(cfg: MarginWorldConfig, reps: int = 200, draws: int = 100) -> pd.DataFrame:
    """Share of draws whose bounds and Imbens-Manski intervals contain tau_P, mean width, and the naive bias."""
    rows = {k: {"bounds_hit": [], "ci_hit": [], "width": []} for k in ("unconditional", "conditional")}
    naive = []
    for rep in range(reps):
        y, d, x, tau = margin_world(MarginWorldConfig(**{**cfg.__dict__, "seed": cfg.seed + rep + 1}))
        r = margin_bounds(y, d, x, draws=draws, seed=rep)
        naive.append(r.naive - tau)
        for _, row in r.table.iterrows():
            k = row["estimand"]
            rows[k]["bounds_hit"].append(row["low"] <= tau <= row["high"])
            rows[k]["ci_hit"].append(row["ci_low"] <= tau <= row["ci_high"])
            rows[k]["width"].append(row["high"] - row["low"])
    return pd.DataFrame([{"estimand": k, "bounds_contain": float(np.mean(v["bounds_hit"])),
                          "ci_cover": float(np.mean(v["ci_hit"])), "mean_width": float(np.mean(v["width"]))}
                         for k, v in rows.items()]).assign(naive_bias=float(np.mean(naive)))
