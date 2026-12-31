"""The intermediate outcome test of a mechanism (course lectures 20 and 24).

Expected values come from the lecture's decomposition, computed by hand:
ACME = pi_up kappa_up - pi_down kappa_down, gamma = pi_up - pi_down, and the
product gamma * beta with beta = sum_s pi_s kappa_s:
- cancel (0.3, 0.3; kappa 1, -1): gamma 0, ACME 0.6;
- homogeneous (0.4, 0.1; kappa 1 everywhere): ACME = product = 0.3;
- compliers differ (0.4, 0; kappa_up 2, others 0.5): ACME 0.8, product 0.44;
- inactive mediator: ACME 0 although gamma = 0.3.
"""
import sys
from dataclasses import replace
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pytest

from causal_lab.estimators import intermediate_outcome as io
from causal_lab.utils.i18n import LocalizedError

BASE = io.MediatorWorldConfig()


@pytest.mark.parametrize("name, gamma, acme, product", [("cancel", 0.0, 0.6, 0.0), ("homogeneous", 0.3, 0.3, 0.3),
                                                         ("compliers_differ", 0.4, 0.8, 0.44),
                                                         ("inactive", 0.3, 0.0, 0.0)])
def test_the_lecture_decomposition(name, gamma, acme, product):
    tr = io.truth(replace(BASE, **io.SCENARIOS[name]))
    assert tr["gamma"] == pytest.approx(gamma, abs=1e-12)
    assert tr["acme"] == pytest.approx(acme, abs=1e-12)
    assert tr["product"] == pytest.approx(product, abs=1e-12)


def test_the_experiments_estimate_gamma_beta_and_the_total_effect():
    c = replace(BASE, **io.SCENARIOS["compliers_differ"])
    draws = [io.experiments(replace(c, seed=s)) for s in range(300)]
    tr = io.truth(c)
    for key, true in (("gamma", tr["gamma"]), ("beta", tr["beta"]), ("total", c.theta + tr["acme"])):
        values = np.array([d[key] for d in draws])
        assert values.mean() == pytest.approx(true, abs=4 * values.std() / np.sqrt(len(values)))
        ses = np.array([d[f"{key}_se"] for d in draws])
        assert ses.mean() == pytest.approx(values.std(), rel=0.15)


def test_gamma_zero_is_not_rejected_although_the_mediator_carries_the_effect():
    c = replace(BASE, **io.SCENARIOS["cancel"])
    p = np.array([io.experiments(replace(c, seed=s))["gamma_p"] for s in range(1000)])
    assert 0.03 <= (p < 0.05).mean() <= 0.075
    assert io.truth(c)["acme"] == pytest.approx(0.6)


def test_the_product_covers_the_acme_only_under_homogeneity():
    s = io.study(BASE, reps=200).set_index("scenario")
    assert s.loc["homogeneous", "coverage"] >= 0.90
    assert s.loc["inactive", "coverage"] >= 0.90
    assert s.loc["compliers_differ", "coverage"] <= 0.05
    assert s.loc["cancel", "coverage"] <= 0.05
    assert s.loc["inactive", "reject_gamma"] >= 0.95


def test_bad_inputs():
    with pytest.raises(LocalizedError):
        io.truth(replace(BASE, pi_up=0.7, pi_down=0.5))
    with pytest.raises(LocalizedError):
        io.experiments(replace(BASE, n=10))


def test_the_rct_page_shows_the_section():
    from test_methods_page_tools import _app_with_result
    from causal_lab.utils.i18n import t
    at = _app_with_result("rct")
    assert not at.exception, [e.message for e in at.exception]
    assert any(e.label == t("iot.title", "en") for e in at.expander)
