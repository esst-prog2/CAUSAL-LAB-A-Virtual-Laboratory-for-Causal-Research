"""
A Virtual World drawn by hand (teaching mode).

The student draws three average trajectories, one value per period:

    control         the untreated group's mean outcome
    treated         the treated group's mean outcome, as observed
    counterfactual  what the treated group would have done without the
                    treatment (from the treatment period on; before it,
                    it is the treated curve itself)

A panel is then generated around those curves, with the same columns as
the parametric Virtual World (simulation_engine.dgp), so every page of
the app can use it:

    Y0_it = curve_g(t) + alpha_i + eps_it,   Y1_it = Y0_it + (treated(t) - counterfactual(t))

with g the unit's group, alpha_i a unit fixed effect and eps_it noise.

The true effect is the gap the student drew between the treated curve and
its counterfactual. With one adoption date on a balanced panel, two-way
fixed effects estimate on average the 2x2 difference of period means:

    [mean_post(T) - mean_pre(T)] - [mean_post(C) - mean_pre(C)]

so its bias is the change in the treated-minus-control gap that the
counterfactual would have shown anyway: zero exactly when the drawn
counterfactual runs parallel to the control curve (on average, post
against pre). `expected_did` gives these numbers before any data are drawn.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from causal_lab.simulation_engine.dgp import VirtualWorldConfig
from causal_lab.utils.i18n import LocalizedError

CURVES = ("control", "treated", "counterfactual")


@dataclass
class Drawing:
    control: list[float]
    treated: list[float]
    counterfactual: list[float]

    def arrays(self, treatment_period: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The three curves as arrays, checked; before the treatment period the
        counterfactual is the treated curve (nothing has happened yet)."""
        c, t, cf = (np.asarray(getattr(self, name), dtype=float) for name in CURVES)
        if not (len(c) == len(t) == len(cf)) or len(c) < 2:
            raise LocalizedError("err.drawn_lengths")
        if not 1 <= treatment_period < len(c):
            raise LocalizedError("err.dgp_treatment_period")
        if not all(np.isfinite(a).all() for a in (c, t, cf)):
            raise LocalizedError("err.drawn_values")
        cf = cf.copy()
        cf[:treatment_period] = t[:treatment_period]
        return c, t, cf


def default_drawing(n_periods: int, treatment_period: int, effect: float = -1.0) -> Drawing:
    """A starting point: parallel trends, a step effect of `effect`."""
    t = np.arange(n_periods)
    control = 0.5 + 1.5 * t / max(n_periods - 1, 1)
    counterfactual = control + 1.5
    treated = counterfactual + np.where(t >= treatment_period, effect, 0.0)
    return Drawing(*(np.round(a, 3).tolist() for a in (control, treated, counterfactual)))


# Teaching cases, each with one lesson (names are locale keys drawn.preset.*).
PRESETS = ("parallel", "diverging", "hidden", "dip", "growing")


def preset_drawing(name: str, n_periods: int, treatment_period: int) -> Drawing:
    """A ready-made drawing for one teaching case:

    parallel   parallel trends, a step effect of -1: DiD finds it
    diverging  the treated group drifts away from the controls before and after
               the date: visible in the pre-period, DiD is biased
    hidden     parallel before the date, the counterfactual drifts only after it:
               nothing in the data shows it, DiD is biased
    dip        the treated group dips just before the date and would have
               recovered anyway (Ashenfelter's dip): DiD is biased
    growing    parallel trends, an effect that grows with time: DiD finds its
               average over the post-periods
    """
    t = np.arange(n_periods, dtype=float)
    post = t >= treatment_period
    control = 0.5 + 1.5 * t / max(n_periods - 1, 1)
    counterfactual = control + 1.5
    effect = np.where(post, -1.0, 0.0)
    if name == "diverging":
        counterfactual = control + 1.5 + 0.1 * (t - treatment_period)
    elif name == "hidden":
        counterfactual = control + 1.5 + np.where(post, 0.15 * (t - treatment_period + 1), 0.0)
    elif name == "dip":
        counterfactual = control + 1.5 - np.where((t >= treatment_period - 2) & ~post, 1.5, 0.0)
    elif name == "growing":
        effect = np.where(post, -0.3 * (t - treatment_period + 1), 0.0)
    elif name != "parallel":
        raise ValueError(name)
    treated = counterfactual + effect
    return Drawing(*(np.round(a, 3).tolist() for a in (control, treated, counterfactual)))


def assumed_counterfactual(drawing: Drawing, treatment_period: int) -> list[float]:
    """What difference-in-differences takes the treated group's untreated path to
    be: the control curve shifted by the average pre-period gap. The bias is the
    average post-period distance between this and the counterfactual drawn."""
    c, t, _ = drawing.arrays(treatment_period)
    return (c + np.mean(t[:treatment_period] - c[:treatment_period])).tolist()


def expected_did(drawing: Drawing, treatment_period: int) -> dict:
    """True effect, what two-way fixed effects estimate on average, and the bias."""
    c, t, cf = drawing.arrays(treatment_period)
    pre, post = slice(0, treatment_period), slice(treatment_period, None)
    true_att = float(np.mean(t[post] - cf[post]))
    did = float((t[post].mean() - t[pre].mean()) - (c[post].mean() - c[pre].mean()))
    return dict(true_att=true_att, expected_did=did, bias=did - true_att)


def generate_drawn(drawing: Drawing, config: VirtualWorldConfig) -> tuple[pd.DataFrame, dict]:
    """A panel whose group means follow the drawing; the columns are those of
    simulation_engine.dgp.generate. Uses n_units, treatment_period,
    share_treated, noise_sd and seed from `config`; n_periods is the drawing's."""
    c, t, cf = drawing.arrays(config.treatment_period)
    if config.n_units < 2:
        raise LocalizedError("err.dgp_n_units")
    if not 0 < config.share_treated < 1:
        raise LocalizedError("err.dgp_share_treated", value=config.share_treated)
    if not config.noise_sd > 0:
        raise LocalizedError("err.dgp_noise_sd", value=config.noise_sd)

    rng = np.random.default_rng(config.seed)
    n_units, n_periods = config.n_units, len(c)
    n_treated = min(n_units - 1, max(1, int(round(n_units * config.share_treated))))
    treated_arr = rng.choice(np.arange(n_units), size=n_treated, replace=False)
    is_treated = np.isin(np.arange(n_units), treated_arr)

    # Unit effects centred within each group, so the group means follow the
    # drawing in every sample, not only on average.
    alpha = rng.normal(0, 1, size=n_units)
    for group in (is_treated, ~is_treated):
        alpha[group] -= alpha[group].mean()
    eps = rng.normal(0, config.noise_sd, size=(n_periods, n_units))

    grid = np.arange(n_periods)[:, None]
    base = np.where(is_treated[None, :], cf[:, None], c[:, None])
    y0 = base + alpha[None, :] + eps
    effect = np.where(is_treated[None, :], (t - cf)[:, None], 0.0)
    y1 = y0 + effect
    treated_now = is_treated[None, :] & (grid >= config.treatment_period)
    y = np.where(treated_now, y1, y0)

    df = pd.DataFrame(dict(
        unit=np.tile(np.arange(n_units), n_periods),
        period=np.repeat(np.arange(n_periods), n_units),
        treated_unit=np.tile(is_treated.astype(int), n_periods),
        post=np.repeat((np.arange(n_periods) >= config.treatment_period).astype(int), n_units),
        treated_now=treated_now.ravel().astype(int),
        D=treated_now.ravel().astype(int),
        X1=np.tile(rng.normal(0, 1, size=n_units), n_periods),
        Y0=y0.ravel(),
        Y1=y1.ravel(),
        Y=y.ravel(),
    ))
    expected = expected_did(drawing, config.treatment_period)
    treated_units = sorted(int(u) for u in treated_arr)
    truth = dict(
        true_att=expected["true_att"],
        design_att=expected["true_att"],
        expected_did=expected["expected_did"],
        treated_units=treated_units,
        adoption_period={u: config.treatment_period for u in treated_units},
        staggered_adoption=False,
        drawn=True,
        drawing=dict(control=c.tolist(), treated=t.tolist(), counterfactual=cf.tolist()),
    )
    return df, truth
