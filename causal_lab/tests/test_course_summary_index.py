"""Summary indices (course lecture 22).

R reference: lavaan 0.6 (`eta =~ Y1 + Y2 + Y3 + Y4; eta ~ b*D`, ML, expected
information) on tests/data/latent_reference.csv (a one-factor world, n =
400). It agrees to about 1e-7 on the effect, the tolerance of lavaan's own
optimizer (a tighter lavaan run moves it by 6e-8). The other indices are
checked against their formulas.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from causal_lab.estimators import summary_index as si
from causal_lab.simulation_engine.method_worlds import RCTWorldConfig, rct_world
from causal_lab.utils.i18n import LocalizedError

DATA = Path(__file__).resolve().parent / "data" / "latent_reference.csv"
R_LAVAAN = (0.5079077555, 0.1172396327)
R_LOADINGS = (1.0, 0.7836513, 0.5670725, 0.2430560)


def test_latent_model_equals_lavaan():
    d = pd.read_csv(DATA)
    fit = si.latent_effect(d[["Y1", "Y2", "Y3", "Y4"]].to_numpy(), d["D"].to_numpy(float))
    assert fit["beta"] == pytest.approx(R_LAVAAN[0], abs=2e-7)
    assert fit["se"] == pytest.approx(R_LAVAAN[1], abs=1e-8)
    assert fit["loadings"] == pytest.approx(R_LOADINGS, abs=1e-6)


def test_likelihood_gradient_is_exact():
    from scipy.optimize import check_grad
    d = pd.read_csv(DATA)
    y, t = d[["Y1", "Y2", "Y3", "Y4"]].to_numpy(), d["D"].to_numpy(float)
    theta = np.random.default_rng(0).normal(size=13) * 0.3
    error = check_grad(lambda q: si._negloglik(q, y, t)[0], lambda q: si._negloglik(q, y, t)[1], theta)
    assert error < 1e-3 * np.linalg.norm(si._negloglik(theta, y, t)[1])


def test_sum_score_and_icw_formulas():
    df, _ = rct_world(RCTWorldConfig(other_outcomes=3))
    names = ["Y", "Y2", "Y3", "Y4"]
    d = df["D"].to_numpy(float)
    z = si.standardize(df[names].to_numpy(float), d)
    assert np.allclose(z[d == 0].mean(axis=0), 0) and np.allclose(z[d == 0].std(axis=0, ddof=1), 1)
    table = si.summary_indices(df, names, "D", draws=50).table.set_index("method")
    mean = z.mean(axis=1)
    assert table.loc["sum_score", "estimate"] == pytest.approx(mean[d == 1].mean() - mean[d == 0].mean(), abs=1e-12)
    s = np.cov(z[d == 0], rowvar=False)
    w = np.linalg.solve(s, np.ones(4))
    icw = z @ w / w.sum()
    assert table.loc["icw", "estimate"] == pytest.approx(icw[d == 1].mean() - icw[d == 0].mean(), abs=1e-12)


def test_icw_up_weights_the_null_outcomes():
    # The lecture's warning: Y2 and Y4 have no effect, yet ICW gives them more
    # weight than the main outcome Y.
    df, _ = rct_world(RCTWorldConfig(other_outcomes=3))
    weights = si.summary_indices(df, ["Y", "Y2", "Y3", "Y4"], "D", draws=20).weights.set_index("outcome")
    assert weights.loc["Y2", "icw"] > weights.loc["Y", "icw"] and weights.loc["Y4", "icw"] > weights.loc["Y", "icw"]
    assert weights.loc["Y", "latent"] > 0.5


def test_inverse_regression_wald_and_randomization_p_value():
    df, _ = rct_world(RCTWorldConfig(other_outcomes=3, n=200))
    names = ["Y", "Y2", "Y3", "Y4"]
    d = df["D"].to_numpy(float)
    z = si.standardize(df[names].to_numpy(float), d)
    res = si.inverse_regression(z, d, draws=199)
    import statsmodels.api as sm
    ols = sm.OLS(d, sm.add_constant(z)).fit(cov_type="HC2")
    wald = float(ols.params[1:] @ np.linalg.solve(ols.cov_params()[1:, 1:], ols.params[1:]))
    assert res["wald"] == pytest.approx(wald, rel=1e-10)
    assert 1 / 200 <= res["p_value"] <= 1 and res["draws"] == 199
    # Under the null the randomization p-value is uniform: no more than 5% + noise below 0.05.
    rejections = 0
    for seed in range(200):
        df0, _ = rct_world(RCTWorldConfig(other_outcomes=3, n=50, ate=0.0, seed=seed))
        d0 = df0["D"].to_numpy(float)
        rejections += si.inverse_regression(si.standardize(df0[names].to_numpy(float), d0), d0,
                                            draws=199)["p_value"] <= 0.05
    assert rejections / 200 < 0.09


def test_rct_result_carries_the_indices():
    from causal_lab.estimators.rct import estimate_rct
    df, truth = rct_world(RCTWorldConfig(other_outcomes=3))
    result = estimate_rct(df, "Y", "D", other_outcome_cols=["Y2", "Y3", "Y4"])
    index = result.details["summary_indices"]
    assert list(index.table["method"]) == ["sum_score", "icw", "icw_bootstrap", "latent", "inverse_regression",
                                           "inverse_regression_chi2"]
    with pytest.raises(LocalizedError):
        si.summary_indices(df, ["Y"], "D")


def test_index_table_on_the_rct_page():
    from test_methods_page_tools import _app_with_result
    at = _app_with_result("rct", other_outcomes=3)
    assert any("Summary indices" in m.value for m in at.markdown)
    assert any("Anderson" in c.value for c in at.caption)
