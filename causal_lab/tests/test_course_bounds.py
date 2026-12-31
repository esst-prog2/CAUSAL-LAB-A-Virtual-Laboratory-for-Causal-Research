"""Manski and Lee bounds (course lecture 11, "Partial Identification and
Bounds", and lecture 23, "Missing Data").

Expected values come from the lecture's formulas computed by hand, and from
the design of simulated data: Manski's no-assumption set has width
y_max - y_min (1 for an outcome in [0, 1], the lecture's exercise); Lee's
bounds collapse to the difference in means when attrition is the same in both
arms, and their Imbens-Manski interval covers the effect for the
always-observed in at least 95% of simulated trials.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pytest
from scipy import stats

from causal_lab.estimators.bounds import imbens_manski_ci, lee_bounds, manski_bounds
from causal_lab.estimators.registry import run_method, virtual_options
from causal_lab.simulation_engine.method_worlds import MatchingWorldConfig, RCTWorldConfig, matching_world, rct_world


def test_manski_bounds_by_hand():
    # p = 0.5, m1 = 0.75, m0 = 0.25, Y in [0, 1].
    y, d = np.array([1, 1, 1, 0, 0, 0, 0, 1.0]), np.array([1, 1, 1, 1, 0, 0, 0, 0])
    b = manski_bounds(y, d, 0, 1, draws=50)["bounds"]
    assert (b["none"]["low"], b["none"]["high"]) == pytest.approx((0.375 - 0.5 - 0.125, 0.375 + 0.5 - 0.125))
    assert b["none"]["high"] - b["none"]["low"] == pytest.approx(1.0)                  # the lecture's exercise
    assert (b["mtr"]["low"], b["mtr"]["high"]) == pytest.approx((0.0, 0.75))
    assert (b["mts"]["low"], b["mts"]["high"]) == pytest.approx((-0.25, 0.5))
    assert (b["mtr_mts"]["low"], b["mtr_mts"]["high"]) == pytest.approx((0.0, 0.5))


def test_mtr_and_mts_together_can_contradict_the_data():
    y, d = np.array([0, 0, 1, 1.0]), np.array([1, 1, 0, 0])            # treated do worse on average
    b = manski_bounds(y, d, 0, 1, draws=50)["bounds"]["mtr_mts"]
    assert b["empty"] and np.isnan(b["ci_low"])


def test_imbens_manski_critical_values():
    lo, hi = imbens_manski_ci(0.0, 0.0, 1.0, 1.0)                       # a point: two-sided 1.96
    assert hi == pytest.approx(stats.norm.ppf(0.975))
    lo, hi = imbens_manski_ci(0.0, 100.0, 1.0, 1.0)                     # a wide set: one-sided 1.645 at each end
    assert -lo == pytest.approx(stats.norm.ppf(0.95), abs=1e-6)


def test_lee_bounds_collapse_without_differential_attrition():
    rng = np.random.default_rng(0)
    d = np.repeat([1, 0], 500)
    y = rng.normal(size=1000) + d
    y[rng.permutation(np.r_[np.flatnonzero(d == 1)[:100], np.flatnonzero(d == 0)[:100]])] = np.nan   # 20% in each arm
    r = lee_bounds(y, d, draws=50)
    assert r["q"] == pytest.approx(0.0)
    assert r["low"] == pytest.approx(r["high"])
    assert r["low"] == pytest.approx(np.nanmean(y[d == 1]) - np.nanmean(y[d == 0]))


def test_lee_bounds_by_hand():
    # Treated all observed: 1, 2, 3, 4; controls: 2 observed of 4 (p0 = 0.5), mean 1.
    y = np.array([1, 2, 3, 4, 0, 2, np.nan, np.nan])
    d = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    r = lee_bounds(y, d, draws=50)
    assert r["q"] == pytest.approx(0.5)
    assert (r["low"], r["high"]) == pytest.approx((1.5 - 1, 3.5 - 1))           # keep the bottom or top half


def test_lee_interval_covers_the_effect_for_the_always_observed():
    covered = []
    for seed in range(60):
        df, truth = rct_world(RCTWorldConfig(n=800, attrition=0.3, seed=1000 + seed))
        r = lee_bounds(df["Y"].to_numpy(), df["D"].to_numpy(), draws=199)
        covered.append(r["ci_low"] <= truth["true_effect_always_observed"] <= r["ci_high"])
    assert np.mean(covered) >= 0.95


def test_the_pages_carry_the_bounds():
    df, truth = rct_world(RCTWorldConfig(n=600, attrition=0.2, seed=2))
    r = run_method("rct", df, dict(truth["roles"]), virtual_options("rct", truth))
    assert r.details["lee"]["low"] <= r.details["lee"]["high"] and r.warnings
    df, truth = matching_world(MatchingWorldConfig(seed=1))
    m = run_method("matching", df, dict(truth["roles"]), virtual_options("matching", truth)).details["manski"]
    assert m["bounds"]["none"]["low"] <= truth["true_ate"] <= m["bounds"]["none"]["high"]
