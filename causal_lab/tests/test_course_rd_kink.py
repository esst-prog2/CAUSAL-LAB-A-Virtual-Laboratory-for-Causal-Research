"""Regression kink design (course lecture 17).

Reference values from R 4.6.1 and rdrobust (rdrobust and rdbwselect,
vce = "hc1", triangular kernel), computed on tests/data/kink_reference.csv,
which R drew with set.seed(7): x ~ U(-1, 1), b = 0.5 + 0.8 min(x, 0) +
0.2 max(x, 0) + N(0, 0.05), y = 1 + 0.5 x + 0.4 x^2 + 1.5 b + N(0, 0.3),
n = 3000. The R script is in docs/reviews/course-coverage.md.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from causal_lab.estimators.rd_kink import estimate_kink, mserd_bandwidth
from causal_lab.estimators.rdd import rd_fit
from causal_lab.simulation_engine.method_worlds import KinkWorldConfig, kink_world

DATA = Path(__file__).resolve().parent / "data" / "kink_reference.csv"

# rdrobust(y, x, c = 0, deriv = 1, p, h = 0.5, vce = "hc1", fuzzy): conventional
# estimate and SE, robust bias-corrected estimate and SE.
R_FIXED_H = {
    ("sharp", 2): (-1.086582267984, 0.530332544668, -1.670059603735, 1.279812010138),
    ("sharp", 1): (-0.672849145459, 0.142347826780, -1.086582267984, 0.530332544668),
    ("fuzzy", 2): (1.473641882691, 0.703225780628, 2.218194375915, 1.692095330428),
}
# rdbwselect(..., bwselect = "mserd", vce = "hc1"): h and b, sharp then fuzzy.
R_MSERD = {
    (1, 0): (0.410425253979, 0.611390239633, 0.376312045602, 0.583267762522),
    (1, 1): (0.299818748496, 0.611390239633, 0.307177901225, 0.583267762522),
    (2, 0): (0.308027739268, 0.449585057362, 0.428326407076, 0.599870853703),
    (2, 1): (0.294758317530, 0.449585057362, 0.412043479420, 0.599870853703),
}
# rdrobust(y, x, c = 0, deriv = 1, p = 2, vce = "hc1", fuzzy = b), its own bandwidth.
R_DEFAULT_FUZZY = (0.412043479419, 1.405087141809, 0.938432386158, 1.477972723459, 1.341207412356)


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(DATA)


@pytest.mark.parametrize("key", list(R_FIXED_H))
def test_slope_change_equals_rdrobust_at_a_fixed_bandwidth(data, key):
    kind, p = key
    fit = rd_fit(data.x.to_numpy(), data.y.to_numpy(), 0.0, 0.5,
                 treatment=data.b.to_numpy() if kind == "fuzzy" else None, p=p, deriv=1)
    got = (fit["estimate"], fit["se"], fit["estimate_bc"], fit["se_robust"])
    assert got == pytest.approx(R_FIXED_H[key], abs=1e-9)


@pytest.mark.parametrize("key", list(R_MSERD))
def test_mserd_bandwidth_equals_rdbwselect(data, key):
    p, deriv = key
    x, y, b = data.x.to_numpy(), data.y.to_numpy(), data.b.to_numpy()
    got = mserd_bandwidth(x, y, 0.0, p, deriv) + mserd_bandwidth(x, y, 0.0, p, deriv, treatment=b)
    assert got == pytest.approx(R_MSERD[key], rel=1e-8)


def test_default_fuzzy_kink_equals_rdrobust(data):
    result = estimate_kink(data, "y", "x", 0.0, treatment_col="b", orders=(2,))
    fit = result.fits[("fuzzy", 2)]
    got = (fit["h"], fit["estimate"], fit["se"], fit["estimate_bc"], fit["se_robust"])
    assert got == pytest.approx(R_DEFAULT_FUZZY, rel=1e-8)


def test_known_rule_and_noiseless_kink():
    df, truth = kink_world(KinkWorldConfig(noise_sd=0.0, curvature=0.0))
    result = estimate_kink(df, "Y", "X", 0.0, rule_kink=truth["rule_kink"])
    for row in result.rows:          # a linear outcome on each side: exact at any order
        target = truth["outcome_kink"] if row["estimator"].key == "est.kink_outcome" else truth["true_effect"]
        assert row["estimate"] == pytest.approx(target, abs=1e-8)
    assert {(r["estimator"].key, r["estimator"].params["p"]) for r in result.rows} == \
        {(k, p) for k in ("est.kink_rule", "est.kink_outcome") for p in (1, 2)}


def test_fuzzy_world_reports_the_ratio_and_its_first_stage():
    df, truth = kink_world(KinkWorldConfig(benefit_noise=0.05, n=20000, seed=3))
    result = estimate_kink(df, "Y", "X", 0.0, treatment_col="B", rule_kink=truth["rule_kink"])
    assert result.first_stage[2]["jump"] == pytest.approx(truth["rule_kink"], abs=0.1)
    fuzzy = next(r for r in result.rows if r["estimator"].key == "est.kink_fuzzy" and r["estimator"].params["p"] == 2)
    assert fuzzy["ci_low"] < truth["true_effect"] < fuzzy["ci_high"]


def test_kink_section_on_the_rd_page():
    from test_methods_page_tools import _app_with_result
    at = _app_with_result("rdd")
    assert any("Regression kink design" in e.label for e in at.expander)
    captions = " ".join(c.value for c in at.caption)
    assert "True values in this world" in captions and "Card" in captions
