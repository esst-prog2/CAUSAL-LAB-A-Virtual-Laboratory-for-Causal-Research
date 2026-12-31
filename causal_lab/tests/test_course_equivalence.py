"""Equivalence test of pre-trends (course lecture 12, "Difference in
Differences for a Single Event", slide 27).

Expected values come from the definition of the test, not the program: the
bound c* = max_k (|b_k| + t_{0.95, G-1} se_k) by hand; at the edge of the
null (one coefficient exactly at c), declaring equivalence at c must happen
at most 5% of the time.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pytest
from scipy import stats

from causal_lab.estimators.event_study import equivalence_bound, estimate_event_study
from causal_lab.simulation_engine.dgp import VirtualWorldConfig, generate


def test_the_bound_by_hand():
    q = stats.t.ppf(0.95, 29)
    assert equivalence_bound(np.array([0.1, -0.3]), np.array([0.2, 0.1]), 30) == pytest.approx(
        max(0.1 + q * 0.2, 0.3 + q * 0.1))
    assert np.isnan(equivalence_bound(np.array([]), np.array([]), 30))


def test_size_at_the_edge_of_the_null():
    # True pre-trend coefficients (0.5, 0, 0) with SE 0.2: |b_1| = c = 0.5 lies on the null.
    rng = np.random.default_rng(0)
    se = np.full(3, 0.2)
    declared = [equivalence_bound(rng.normal([0.5, 0.0, 0.0], se), se, 50) < 0.5 for _ in range(20_000)]
    assert np.mean(declared) <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / 20_000)


def test_the_event_study_reports_the_bound_of_its_own_coefficients():
    df, _ = generate(VirtualWorldConfig(n_units=200, n_periods=10, treatment_period=5, seed=3))
    es = estimate_event_study(df, fixed_treatment_period=5)
    leads = es.coefficients[es.coefficients["rel_period"] < es.reference_period]
    assert es.equivalence_bound == pytest.approx(equivalence_bound(leads["estimate"].to_numpy(),
                                                                   leads["se"].to_numpy(), es.n_clusters))


def test_the_did_page_shows_it():
    from streamlit.testing.v1 import AppTest
    from causal_lab.utils.i18n import t
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=300).run()
    at.sidebar.radio(key="page").set_value("virtual_lab").run()
    next(b for b in at.button if b.label == t("virtual.generate", "en")).click().run()
    at.sidebar.radio(key="page").set_value("estimation").run()
    assert not at.exception, [e.message for e in at.exception]
    assert any("Equivalence test" in c.value for c in at.caption)
