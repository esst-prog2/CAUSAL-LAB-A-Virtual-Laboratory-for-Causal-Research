"""Conformal inference for one treated unit (course lecture 14).

No implementation of Chernozhukov, Wuthrich & Zhu (2021) is installed (their R
code is not on CRAN). The checks are exact properties of the method: the
p-value is a rank among the T moving-block shifts, the test is exact when the
residuals are exchangeable, the confidence set is the set of nulls the test
does not reject. Coverage studies are in docs/reviews/course-coverage.md.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from causal_lab.estimators.conformal import (
    PERMUTATIONS,
    _simplex_ls,
    conformal,
    fitted,
    p_value,
    panel_arrays,
    residuals,
    statistic,
    null_test,
)
from causal_lab.simulation_engine import method_worlds as mw
from causal_lab.utils.i18n import LocalizedError


def _twfe(seed, t=30, t0=20, j=10, effect=0.0, noise=1.0):
    rng = np.random.default_rng(seed)
    y = rng.normal(size=j + 1)[None, :] + rng.normal(size=t)[:, None] + noise * rng.standard_normal((t, j + 1))
    y[t0:, 0] += effect
    return y[:, 0], y[:, 1:], t0


def test_statistics():
    u = np.array([3.0, -4.0])
    assert statistic(u, 1) == pytest.approx(7 / np.sqrt(2))
    assert statistic(u, 2) == pytest.approx(np.sqrt(25 / np.sqrt(2)))
    assert statistic(u, np.inf) == 4.0


def test_moving_block_p_value_is_a_rank_among_the_shifts():
    u = np.array([0.1, -0.3, 0.2, 0.05, 1.5, -2.0])        # T = 6, last two post
    s0 = statistic(u[4:], 1)
    shifts = [statistic(np.roll(u, -j)[4:], 1) for j in range(6)]
    assert p_value(u, 4, 1) == pytest.approx(np.mean([s >= s0 for s in shifts]))
    assert p_value(u, 4, 1) == pytest.approx(1 / 6)
    p = p_value(np.random.default_rng(0).normal(size=30), 20, 1, "iid")
    assert 1 / (PERMUTATIONS + 1) <= p <= 1 and (p * (PERMUTATIONS + 1)) == pytest.approx(round(p * (PERMUTATIONS + 1)))


def test_the_true_effect_is_never_rejected_without_noise():
    y1, y0, t0 = _twfe(1, effect=-2.0, noise=0.0)
    for method in ("did", "sc"):
        assert null_test(y1, y0, t0, -2.0, method, 1) == 1.0
        assert null_test(y1, y0, t0, 0.0, method, 1) < 0.2


def test_did_residuals_ignore_unit_levels_and_common_shocks():
    y1, y0, t0 = _twfe(2, effect=1.0)
    u = residuals(y1, y0, t0, 1.0, "did")
    shock = np.linspace(0, 5, len(y1))
    assert residuals(y1 + 7 + shock, y0 + shock[:, None], t0, 1.0, "did") == pytest.approx(u, abs=1e-10)
    assert abs(u.sum()) < 1e-10


def test_sc_weights_are_on_the_simplex():
    y1, y0, _ = _twfe(3)
    w = _simplex_ls(y1, y0)
    assert w.min() >= 0 and w.sum() == pytest.approx(1)
    assert fitted(y1, y0, "sc") == pytest.approx(y0 @ w)


def test_the_test_is_exact_when_residuals_are_exchangeable():
    """Two-way fixed effects with i.i.d. errors and the DiD model: the moving-block
    test rejects with probability floor(alpha T) / T = 0.1 at alpha = 0.1."""
    rejections = [null_test(*_twfe(s), 0.0, "did", 1) <= 0.1 for s in range(400)]
    size = np.mean(rejections)
    assert abs(size - 0.1) < 3 * np.sqrt(0.1 * 0.9 / 400)


def test_confidence_sets_are_the_nulls_not_rejected():
    df, truth = mw.synthetic_control_world(mw.SyntheticControlWorldConfig(seed=5))
    y1, y0, t0, periods = panel_arrays(df, "unit", "period", "Y", "treated", 20)
    r = conformal(y1, y0, t0, periods, alpha=0.1)
    for row in r.constant.itertuples():
        assert null_test(y1, y0, t0, row.ci_low, row.method, 1) > 0.1
        assert null_test(y1, y0, t0, row.ci_high, row.method, 1) > 0.1
        assert null_test(y1, y0, t0, row.ci_low - 1e-3, row.method, 1) <= 0.1
        assert null_test(y1, y0, t0, row.ci_high + 1e-3, row.method, 1) <= 0.1
    k = 3
    row = r.per_period[(r.per_period["method"] == "sc")].iloc[k]
    keep = np.r_[np.arange(t0), t0 + k]
    assert null_test(y1[keep], y0[keep], t0, row.ci_low, "sc", 1) > 0.1
    assert null_test(y1[keep], y0[keep], t0, row.ci_high + 1e-3, "sc", 1) <= 0.1
    assert len(r.per_period) == 2 * (len(y1) - t0)
    assert set(r.p_zero["scheme"]) == {"moving_block", "iid"}


def test_per_period_intervals_are_unbounded_with_few_pre_periods():
    y1, y0, _ = _twfe(4, t=15, t0=10, effect=1.0)
    r = conformal(y1, y0, 10, alpha=0.05, methods=("did",))
    assert np.isinf(r.per_period["ci_low"]).all() and np.isinf(r.per_period["ci_high"]).all()
    with pytest.raises(LocalizedError):
        conformal(y1, y0, 1)


def test_conformal_section_on_the_synthetic_control_page():
    from test_methods_page_tools import _app_with_result
    at = _app_with_result("synthetic_control")
    assert any("onformal" in e.label for e in at.expander)
    assert any("Chernozhukov" in c.value for c in at.caption)
