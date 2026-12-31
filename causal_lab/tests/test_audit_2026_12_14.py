"""Regression tests for the audit of 2026-12-14.

Each test checks a correction against a value known in advance, from the
algebra or from simulation, not from the program's own output.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from causal_lab.estimators.did import estimate_did
from causal_lab.estimators.event_study import estimate_event_study, joint_wald_f
from causal_lab.estimators.matching import estimate_matching
from causal_lab.robustness_engine.robustness import run_robustness_battery
from causal_lab.simulation_engine.dgp import VirtualWorldConfig, generate


def _panel(n_units=40, n_periods=6, tp=3, pre_slope=0.0, seed=0):
    """Treated half from period tp, effect 1; `pre_slope` adds a treated-only linear trend."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_units):
        treated = int(i < n_units // 2)
        a = rng.normal()
        for t in range(n_periods):
            d = int(treated and t >= tp)
            y = a + 0.3 * t + treated * pre_slope * t + d + rng.normal()
            rows.append(dict(unit=i, period=t, treated_unit=treated, D=d, Y=y))
    return pd.DataFrame(rows)


def test_with_one_lead_the_joint_test_is_the_squared_t_test():
    # Periods 0..2, treatment at 2: the only lead is k = -2, so F(1, G-1) = t^2.
    es = estimate_event_study(_panel(n_periods=3, tp=2), fixed_treatment_period=2)
    row = es.coefficients.set_index("rel_period").loc[-2]
    t = row["estimate"] / row["se"]
    assert es.pretrend_df == (1, 39)
    assert es.pretrend_f == pytest.approx(t ** 2, rel=1e-9)
    assert es.pretrend_p == pytest.approx(2 * stats.t.sf(abs(t), 39), rel=1e-9)


def test_the_joint_test_keeps_its_size_and_detects_a_pre_trend():
    # Under parallel trends a 5% test rejects about 5% of the time: over 200
    # panels the count lies within 3 binomial standard deviations of 10.
    rejections = sum(estimate_event_study(_panel(seed=s), fixed_treatment_period=3).pretrend_p < 0.05
                     for s in range(200))
    assert 10 - 3 * np.sqrt(200 * 0.05 * 0.95) <= rejections <= 10 + 3 * np.sqrt(200 * 0.05 * 0.95)
    # A treated-only slope of 2 per period: the leads are -4 and -2 with SE about
    # sqrt(2 * 2 / 20) = 0.45 each, so the pre-trend is many SEs away from zero.
    assert estimate_event_study(_panel(pre_slope=2.0, seed=1), fixed_treatment_period=3).pretrend_p < 0.001


def test_a_singular_covariance_uses_its_rank():
    f, dof, p = joint_wald_f(np.array([1.0, 1.0]), np.array([[1.0, 1.0], [1.0, 1.0]]), 20)
    assert dof == (1, 19) and f == pytest.approx(1.0) and 0 < p < 1


def test_event_study_intervals_are_student_t_with_g_minus_1_df():
    es = estimate_event_study(_panel(n_units=12), fixed_treatment_period=3)
    c = es.coefficients[es.coefficients["se"] > 0]
    crit = stats.t.ppf(0.975, 11)
    assert np.allclose(c["ci_high"] - c["estimate"], crit * c["se"])
    assert crit > 1.96 + 0.2       # the +/- 1.96 SE bars drawn until now were too narrow here


def test_robustness_rows_carry_the_did_interval():
    df = _panel(n_units=12)
    rows = run_robustness_battery(df, 3, ids_encode_neighbourhood=False)
    base = estimate_did(df)
    assert (rows[0].ci_low, rows[0].ci_high) == (base.ci_low, base.ci_high)
    loo = [r for r in rows if np.isnan(r.se)]
    assert all(np.isnan(r.ci_low) and np.isnan(r.ci_high) for r in loo)


def test_matching_balance_uses_the_treated_sd_before_and_after():
    rng = np.random.default_rng(4)
    x = rng.normal(size=400)
    d = (rng.uniform(size=400) < 1 / (1 + np.exp(-x))).astype(int)
    df = pd.DataFrame(dict(X1=x, D=d, Y=x + d + rng.normal(size=400)))
    res = estimate_matching(df, covariate_cols=["X1"], n_bootstrap=0)
    row = res.details["balance"].iloc[0]
    sd_t = np.std(x[d == 1], ddof=1)
    assert row["std_diff_before"] == pytest.approx((x[d == 1].mean() - x[d == 0].mean()) / sd_t)
    assert abs(row["std_diff_after"]) < abs(row["std_diff_before"])


def test_the_event_study_on_a_virtual_world_reports_the_joint_test():
    df, _ = generate(VirtualWorldConfig(n_units=60, n_periods=8, treatment_period=4, seed=2))
    es = estimate_event_study(df, fixed_treatment_period=4)
    assert es.pretrend_df[0] == 3 and 0 <= es.pretrend_p <= 1
