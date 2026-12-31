"""What the audit of 14 December 2026 found missing, added the same day:
a wild cluster bootstrap p-value for the main DiD, an Interrupted Time Series
estimator, and the effective number of controls for matching and IPW.

Expected values come from algebra or from the design of the data, not from
the program's output: a bootstrap draw computed by the fast formula must equal
a full refit; a noise-free segmented series must give back the level and slope
drawn into it; equal weights have an effective size equal to their count.
"""
import sys
from dataclasses import replace
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd
import pytest

from causal_lab.estimators.did import WEBB_WEIGHTS, estimate_did, wild_cluster_bootstrap_p
from causal_lab.estimators.its import estimate_its, newey_west_lags
from causal_lab.estimators.matching import estimate_matching, kish_ess
from causal_lab.robustness_engine.method_stress import run_method_stress_test
from causal_lab.simulation_engine.dgp import VirtualWorldConfig, generate
from causal_lab.simulation_engine.method_worlds import ITSWorldConfig, MatchingWorldConfig, its_world, matching_world
from causal_lab.utils.i18n import LocalizedError

FEW = VirtualWorldConfig(n_units=12, n_periods=6, treatment_period=3, share_treated=0.25, true_att=0.0)


def _codes(df):
    return pd.factorize(df["unit"])[0], pd.factorize(df["period"])[0]


def test_one_wild_draw_equals_a_full_refit():
    df, _ = generate(replace(FEW, seed=1))
    uc, pc = _codes(df)
    y, d = df["Y"].to_numpy(float), df["D"].to_numpy(float)
    fe = np.column_stack([np.eye(uc.max() + 1)[uc], np.eye(pc.max() + 1)[pc]])
    fitted_fe = fe @ np.linalg.lstsq(fe, y, rcond=None)[0]
    w = np.random.default_rng(3).choice(WEBB_WEIGHTS, size=uc.max() + 1)

    def t_stat(outcome):
        x = np.column_stack([d, fe])
        b = np.linalg.lstsq(x, outcome, rcond=None)[0]
        d_within = d - fe @ np.linalg.lstsq(fe, d, rcond=None)[0]
        scores = np.bincount(uc, weights=d_within * (outcome - x @ b))
        return b[0] * (d_within @ d_within) / np.sqrt(np.sum(scores ** 2))

    t_obs, t_draw = t_stat(y), t_stat(fitted_fe + (y - fitted_fe) * w[uc])
    # With one draw, p = (1 + [|t*| >= |t|]) / 2: 1 exactly when the draw is as extreme.
    p = wild_cluster_bootstrap_p(y, d, uc, pc, uc, weights=w[:, None])
    assert p == (1.0 if abs(t_draw) >= abs(t_obs) else 0.5)
    # And the same draw with its sign flipped gives the same |t*| (symmetric weights).
    assert wild_cluster_bootstrap_p(y, d, uc, pc, uc, weights=-w[:, None]) == p


def test_wild_bootstrap_has_the_right_size_where_the_t_test_over_rejects():
    rejections = np.array([(r.p_value < 0.05, r.wild_p < 0.05)
                           for r in (estimate_did(generate(replace(FEW, seed=1000 + s))[0]) for s in range(200))])
    t_rate, wild_rate = rejections.mean(axis=0)
    sd = np.sqrt(0.05 * 0.95 / 200)
    assert abs(wild_rate - 0.05) < 3 * sd, wild_rate
    assert wild_rate <= t_rate


def test_wild_p_only_when_clusters_are_few():
    many, _ = generate(VirtualWorldConfig(n_units=100, n_periods=6, treatment_period=3, share_treated=0.5, seed=2))
    assert estimate_did(many).wild_p is None
    few = estimate_did(generate(replace(FEW, seed=2))[0])
    assert few.wild_p is not None and 0 < few.wild_p <= 1 and few.wild_draws == 9999


def test_its_recovers_a_noise_free_level_and_slope():
    df, truth = its_world(ITSWorldConfig(level_change=-3.0, slope_change=0.25, noise_sd=1e-9, autocorrelation=0.0))
    r = estimate_its(df, "Y", "period", truth["roles"]["treatment_period"])
    assert r.details["level_change"]["estimate"] == pytest.approx(-3.0, abs=1e-6)
    assert r.details["slope_change"]["estimate"] == pytest.approx(0.25, abs=1e-6)
    # 12 post periods, k = 0..11: average effect -3 + 0.25 * 5.5.
    assert r.estimate == pytest.approx(-3.0 + 0.25 * 5.5, abs=1e-6)
    assert truth["true_effect"] == pytest.approx(-3.0 + 0.25 * 5.5)
    assert r.details["lags"] == newey_west_lags(36) == 3


def test_its_estimand_is_level_plus_slope_times_mean_offset():
    df, truth = its_world(ITSWorldConfig(seed=7, slope_change=0.1))
    r = estimate_its(df, "Y", "period", 24)
    d = r.details
    assert r.estimate == pytest.approx(d["level_change"]["estimate"] + d["slope_change"]["estimate"] * d["mean_post_offset"])
    assert r.ci_low < r.estimate < r.ci_high


@pytest.mark.parametrize("frame, period", [
    (pd.DataFrame({"period": [0, 1, 1, 2, 3, 4], "Y": np.arange(6.0)}), 3),      # a repeated period
    (pd.DataFrame({"period": range(10), "Y": np.arange(10.0)}), 2),               # two points before
    (pd.DataFrame({"period": range(10), "Y": np.arange(10.0)}), 9),               # one point after
])
def test_its_refuses_series_it_cannot_estimate(frame, period):
    with pytest.raises(LocalizedError):
        estimate_its(frame, "Y", "period", period)


def test_its_pre_linearity_flags_a_strongly_bent_pre_trend():
    flagged = 0
    for seed in range(20):
        df, truth = its_world(ITSWorldConfig(seed=seed, curvature=20.0))
        report = run_method_stress_test("its", df, dict(truth["roles"]), {"treatment_period": 24})
        flagged += next(c.verdict for c in report.checks if c.slug == "its_pre_linearity") == "WARNING"
    assert flagged >= 15


def test_kish_effective_size():
    assert kish_ess(np.ones(40)) == pytest.approx(40)
    assert kish_ess(np.r_[np.ones(10), np.zeros(30)]) == pytest.approx(10)
    assert kish_ess(np.r_[9.0, np.ones(9)]) == pytest.approx(18 ** 2 / 90)
    df, truth = matching_world(MatchingWorldConfig(seed=3))
    d = estimate_matching(df, "Y", "D", truth["roles"]["covariates"], n_bootstrap=0).details
    assert 1 <= d["ess_matched_controls"] <= d["n_controls_used"]
    assert 1 <= d["ess_ipw_controls"] <= d["n_control"]
