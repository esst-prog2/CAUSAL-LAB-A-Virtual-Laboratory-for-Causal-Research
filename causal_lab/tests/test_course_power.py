"""Power and the minimum detectable effect (course lectures 18 and 19).

Expected values come from the lectures and an independent implementation:
the lecture's example (effect 0.2 SD, equal SDs, p = 0.5: N = 784 with the
rounded multiplier 2.8); statsmodels' NormalIndPower; the Neyman allocation
as the minimum of the variance; and, by simulation, a test at the MDE rejecting
about 80% of the time.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pytest
from statsmodels.stats.power import NormalIndPower

from causal_lab.estimators import power


def test_the_lecture_example():
    assert power.multiplier() == pytest.approx(2.8, abs=0.003)
    assert 2.8 ** 2 * (1 / 0.5 + 1 / 0.5) / 0.2 ** 2 == pytest.approx(784)
    assert power.sample_size(0.2, 1, 1) == 785                                   # exact z: 784.9 rounded up


def test_equal_to_statsmodels():
    per_arm = NormalIndPower().solve_power(effect_size=0.3, alpha=0.05, power=0.9, ratio=1.0)
    assert power.sample_size(0.3, 1, 1, power=0.9) == int(np.ceil(2 * per_arm))
    assert power.mde(1000, 1, 1) == pytest.approx(
        NormalIndPower().solve_power(nobs1=500, alpha=0.05, power=0.8, ratio=1.0), rel=1e-6)


def test_neyman_allocation_minimises_the_variance():
    grid = np.linspace(0.05, 0.95, 901)
    best = grid[np.argmin([2.0 ** 2 / p + 1.0 ** 2 / (1 - p) for p in grid])]
    assert power.neyman_allocation(2.0, 1.0) == pytest.approx(best, abs=1e-3) == pytest.approx(2 / 3, abs=1e-3)


def test_design_levers():
    base = power.mde(400, 1, 1)
    assert power.mde(400, 1, 1, r2=0.75) == pytest.approx(base * 0.5)                       # sqrt(1 - 0.75)
    assert power.mde(400, 1, 1, cluster_size=11, icc=0.1) == pytest.approx(base * np.sqrt(2.0))
    assert power.mde(400, 1, 1, compliance=0.5) == pytest.approx(base * 2)
    assert power.sample_size(0.2, 1, 1, compliance=0.5) == pytest.approx(4 * 784.9, rel=1e-3)


def test_power_at_the_mde_is_eighty_percent_by_simulation():
    rng = np.random.default_rng(0)
    n, effect = 400, power.mde(400, 1, 1)
    rejections = []
    for _ in range(4000):
        d = rng.permutation(np.repeat([0, 1], n // 2))
        y = rng.normal(size=n) + effect * d
        se = np.sqrt(y[d == 1].var(ddof=1) / 200 + y[d == 0].var(ddof=1) / 200)
        rejections.append(abs(y[d == 1].mean() - y[d == 0].mean()) / se > 1.959964)
    assert np.mean(rejections) == pytest.approx(0.80, abs=3 * np.sqrt(0.8 * 0.2 / 4000))


def test_the_rct_page_shows_the_calculator_and_all_new_sections():
    from tests.test_methods_page_tools import _app_with_result
    at = _app_with_result("rct", attrition=0.2, other_outcomes=3)
    texts = " ".join(m.value for m in at.markdown)
    for needle in ("All estimates", "Lee bounds", "multiple testing"):
        assert needle in texts, needle
    labels = [m.label for m in at.metric]
    assert any("MDE with these" in label for label in labels) and any("Neyman" in label for label in labels)


def test_the_calculator_survives_extreme_samples():
    """Regression (UI stress test, 2026-12-20): a control SD of 0 rounded the
    default target effect to 0, and a treated share under 0.5% rounded the
    default allocation to 0, both below the inputs' minimum: the page crashed."""
    from tests.test_methods_page_tools import _app_with_result
    at = _app_with_result("rct", n=2000, share_treated=0.002)
    assert any("MDE with these" in m.label for m in at.metric)
    at.number_input(key="pw_sd0").set_value(0.0).run()
    assert not at.exception, [e.value for e in at.exception]
