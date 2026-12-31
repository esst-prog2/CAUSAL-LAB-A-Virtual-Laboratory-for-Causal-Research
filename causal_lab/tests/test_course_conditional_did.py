"""Difference-in-differences under conditional parallel trends (course
lecture 12, slides 16-17 and 31-32).

Expected values: R DRDID 1.3.0 (reg_did_panel, std_ipw_did_panel,
drdid_panel) on the collapsed panels of three simulated worlds, estimates and
standard errors to 1e-9; exact identities with two-way fixed effects (without
covariates, and with X x Post); and the double robustness property on data
built so that one of the two models is wrong.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

from causal_lab.estimators.conditional_did import (conditional_did, doubly_robust, ipw, outcome_regression,
                                        time_invariant_covariates)
from causal_lab.estimators.did import estimate_did
from causal_lab.simulation_engine.dgp import VirtualWorldConfig, generate

# seed, confounding: (reg ATT, se), (ipw ATT, se), (dr ATT, se) from R DRDID 1.3.0
R_DRDID = {
    (1, "high"): ((-0.4775880024, 0.1025972116), (-0.4792887396, 0.1017085630), (-0.4897620563, 0.1039154900)),
    (2, "medium"): ((-0.4721873273, 0.0986297393), (-0.4715896066, 0.0987836783), (-0.4711675255, 0.0988110886)),
    (3, "severe"): ((-0.4696076968, 0.0948896521), (-0.4755439776, 0.0958659915), (-0.4792766386, 0.0943241959)),
}


@pytest.mark.parametrize("key", list(R_DRDID))
def test_equal_to_r_drdid(key):
    seed, confounding = key
    df, _ = generate(VirtualWorldConfig(seed=seed, confounding=confounding))
    rows = {r["estimator"].key: r for r in conditional_did(df, 10, ["X1"])["rows"]}
    for name, (est, se) in zip(("est.did_outcome_regression", "est.did_ipw", "est.did_dr"), R_DRDID[key]):
        assert rows[name]["estimate"] == pytest.approx(est, abs=1e-9)
        assert rows[name]["se"] == pytest.approx(se, abs=1e-9)


def test_identities_with_two_way_fixed_effects():
    df, _ = generate(VirtualWorldConfig(seed=3, confounding="severe"))
    rows = {r["estimator"].key: r for r in conditional_did(df, 10, ["X1"])["rows"]}
    assert rows["est.did_unconditional"]["estimate"] == pytest.approx(estimate_did(df).att, abs=1e-12)
    panel = df.assign(post=(df["period"] >= 10).astype(int))
    twfe_x = smf.ols("Y ~ C(unit) + C(period) + D + X1:post", panel).fit().params["D"]
    assert rows["est.did_common_slope"]["estimate"] == pytest.approx(twfe_x, abs=1e-10)


def test_covariates_found_in_the_virtual_world():
    df, _ = generate(VirtualWorldConfig(seed=1))
    assert time_invariant_covariates(df) == ["X1"]


def _two_period(n, seed, trend):
    """Logit selection on x; the untreated trend is trend(x); effect 1."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    t = (rng.random(n) < 1 / (1 + np.exp(-(0.8 * x - 0.3)))).astype(int)
    dy = trend(x) + t * 1.0 + rng.normal(0, 0.5, n)
    return dy, t, np.column_stack([np.ones(n), x])


def test_double_robustness():
    # Trend nonlinear in x: the linear outcome regression is wrong, the logit
    # propensity right. IPW and DR stay near 1, outcome regression does not.
    dy, t, x = _two_period(20000, 0, lambda v: v ** 2)
    assert abs(outcome_regression(dy, t, x)[0] - 1) > 0.15
    assert abs(ipw(dy, t, x)[0] - 1) < 0.06
    assert abs(doubly_robust(dy, t, x)[0] - 1) < 0.06


def test_dr_with_wrong_propensity():
    rng = np.random.default_rng(4)
    n = 20000
    x = rng.normal(size=n)
    # True selection depends on x^2 too, so the logit in x alone is wrong.
    t = (rng.random(n) < 1 / (1 + np.exp(-(0.8 * x + 0.6 * x ** 2 - 0.8)))).astype(int)
    dy = 2 * x + t + rng.normal(0, 0.5, n)            # linear trend: outcome regression right
    design = np.column_stack([np.ones(n), x])
    assert abs(ipw(dy, t, design)[0] - 1) > 0.2
    assert abs(outcome_regression(dy, t, design)[0] - 1) < 0.03
    assert abs(doubly_robust(dy, t, design)[0] - 1) < 0.03


def test_the_did_page_shows_it():
    from streamlit.testing.v1 import AppTest
    from causal_lab.utils.i18n import t
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=300).run()
    at.sidebar.radio(key="page").set_value("virtual_lab").run()
    next(b for b in at.button if b.label == t("virtual.generate", "en")).click().run()
    at.sidebar.radio(key="page").set_value("estimation").run()
    assert not at.exception, [e.message for e in at.exception]
    assert any(t("cdid.title", "en") in s.value for s in at.subheader)
