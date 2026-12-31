"""
Contagion in a placebo-controlled experiment (course lecture 21; Nickerson
2008; Imai & Jiang 2020; Manski 1993).

Two-voter households. Each household is assigned to a get-out-the-vote
canvass (G), a placebo canvass with an unrelated message (R), or no contact
(C). The canvasser speaks to whoever answers the door (person 1); person 2
is never spoken to. Answering the door is a household trait that the message
cannot change, so among answering households the G and R arms are
comparable, and they are comparable to the households that would have
answered in C, whom we cannot identify.

Nickerson's estimators:
    T = turnout of answerers in G - turnout of answerers in R   (direct effect)
    S = turnout of the other member in answered G households
        - the same in answered R households                     (secondary effect)
and S / T, the share of the effect passed on. Without the placebo arm the
answerers in G could only be compared with everyone in C, which mixes the
effect with the difference between households that answer and those that do
not.

Contagion is mediation (lecture): S is the total effect on person 2 of the
message, S = delta + zeta, with delta = E[y2(1, y1(1)) - y2(1, y1(0))] the
part that runs through person 1's turnout (contagion) and
zeta = E[y2(1, y1(0)) - y2(0, y1(0))] any other path (person 2 reads the
leaflet, overhears the canvasser). The design identifies S but not the
split: S is the contagion effect only if there is no other path, which
cannot be checked, so the module reports delta = S - zeta over a range of
assumed direct effects zeta (a sensitivity analysis on the scale of the
direct path, not Imai & Jiang's parameterization). The regression of y2 on
y1 among placebo households is shown as the naive estimate: household
members share unobservables, so it measures correlation, not contagion
(Manski's reflection problem).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from causal_lab.estimators.common import Z_95
from causal_lab.utils.i18n import LocalizedError

ARMS = ("gotv", "placebo", "control")


@dataclass(frozen=True)
class ContagionConfig:
    households: int = 3000          # per arm
    answer_rate: float = 0.3
    answerer_gap: float = 0.15      # turnout of answering households above the others (selection)
    base_turnout: float = 0.45
    direct: float = 0.10            # effect of the GOTV message on the answerer (T)
    contagion: float = 0.6          # effect of person 1 voting on person 2's turnout probability
    other_path: float = 0.0         # direct effect of the message on person 2 (zeta, not through person 1)
    household_corr: float = 0.5     # correlation of the two members' unobservables
    seed: int = 42


def _check(cfg: ContagionConfig) -> None:
    if cfg.households < 100 or not 0.05 <= cfg.answer_rate <= 0.95 or not -1 < cfg.household_corr < 1 \
            or not 0 <= cfg.contagion <= 1:
        raise LocalizedError("err.cont_design")


def _draw(cfg: ContagionConfig, n: int, rng):
    """Household traits and both members' potential turnout under each message and each value of y1."""
    answered = rng.random(n) < cfg.answer_rate
    h = rng.standard_normal(n)
    rho = np.sqrt(abs(cfg.household_corr)) * np.sign(cfg.household_corr)
    u1 = stats.norm.cdf(np.sqrt(abs(cfg.household_corr)) * h + np.sqrt(1 - abs(cfg.household_corr)) * rng.standard_normal(n))
    u2 = stats.norm.cdf(rho * h + np.sqrt(1 - abs(cfg.household_corr)) * rng.standard_normal(n))
    base = cfg.base_turnout + cfg.answerer_gap * (answered - cfg.answer_rate)
    y1 = {g: (u1 < np.clip(base + cfg.direct * g * answered, 0, 1)).astype(float) for g in (0, 1)}

    def y2(g, y1v):
        p = base * (1 - cfg.contagion) + cfg.contagion * y1v + cfg.other_path * g * answered
        return (u2 < np.clip(p, 0, 1)).astype(float)
    return answered, y1, y2


def contagion_truth(cfg: ContagionConfig) -> dict:
    """T, S, delta and zeta among answering households, on 2 million draws."""
    _check(cfg)
    a, y1, y2 = _draw(cfg, 2_000_000, np.random.default_rng(12345))
    s1, s0 = y2(1, y1[1])[a], y2(0, y1[0])[a]
    return dict(T=float((y1[1] - y1[0])[a].mean()), S=float((s1 - s0).mean()),
                delta=float((y2(1, y1[1]) - y2(1, y1[0]))[a].mean()),
                zeta=float((y2(1, y1[0]) - y2(0, y1[0]))[a].mean()))


def contagion_data(cfg: ContagionConfig) -> pd.DataFrame:
    _check(cfg)
    rng = np.random.default_rng(cfg.seed)
    rows = []
    for arm in ARMS:
        a, y1, y2 = _draw(cfg, cfg.households, rng)
        g = 1 if arm == "gotv" else 0
        rows.append(pd.DataFrame({"arm": arm, "answered": a if arm != "control" else np.nan,
                                  "answered_true": a, "y1": y1[g], "y2": y2(g, y1[g])}))
    return pd.concat(rows, ignore_index=True)


def _diff(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    return float(a.mean() - b.mean()), float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))


def contagion_estimates(df: pd.DataFrame, zetas=(0.0, 0.01, 0.02, 0.05)) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Nickerson's T, S, S / T, the no-placebo comparison and the naive regression; then delta over assumed zeta."""
    need = {"arm", "answered", "y1", "y2"}
    if not need <= set(df.columns) or not {"gotv", "placebo"} <= set(df["arm"]):
        raise LocalizedError("err.cont_inputs")
    g = df[(df["arm"] == "gotv") & (df["answered"] == 1)]
    r = df[(df["arm"] == "placebo") & (df["answered"] == 1)]
    if len(g) < 10 or len(r) < 10:
        raise LocalizedError("err.cont_inputs")
    t, t_se = _diff(g["y1"].to_numpy(), r["y1"].to_numpy())
    s, s_se = _diff(g["y2"].to_numpy(), r["y2"].to_numpy())
    rows = [("T", t, t_se), ("S", s, s_se)]
    # S / T by the delta method with independent arms: Cov(T, S) from the within-arm covariances of (y1, y2)
    cov = np.cov(g["y1"], g["y2"])[0, 1] / len(g) + np.cov(r["y1"], r["y2"])[0, 1] / len(r)
    if abs(t) > 1e-9:
        ratio = s / t
        grad = np.array([-s / t ** 2, 1 / t])
        v = grad @ np.array([[t_se ** 2, cov], [cov, s_se ** 2]]) @ grad
        rows.append(("ratio", ratio, float(np.sqrt(max(v, 0)))))
    if "control" in set(df["arm"]):
        c = df[df["arm"] == "control"]
        rows.append(("no_placebo", *_diff(g["y1"].to_numpy(), c["y1"].to_numpy())))
    x = r["y1"].to_numpy()
    xc = x - x.mean()
    if xc @ xc > 0:
        b = float(xc @ r["y2"].to_numpy() / (xc @ xc))
        e = r["y2"].to_numpy() - r["y2"].mean() - b * xc
        rows.append(("naive_regression", b, float(np.sqrt(np.sum(xc ** 2 * e ** 2)) / (xc @ xc))))
    est = pd.DataFrame(rows, columns=["quantity", "estimate", "se"])
    est["ci_low"], est["ci_high"] = est["estimate"] - Z_95 * est["se"], est["estimate"] + Z_95 * est["se"]
    sens = pd.DataFrame({"zeta": list(zetas), "delta": [s - z for z in zetas]})
    sens["ci_low"], sens["ci_high"] = sens["delta"] - Z_95 * s_se, sens["delta"] + Z_95 * s_se
    sens["share_of_T"] = sens["delta"] / t if abs(t) > 1e-9 else np.nan
    return est, sens
