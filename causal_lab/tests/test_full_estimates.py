"""The full estimation table of each Causal Method (details["estimates"]).

Every new row is checked against an independent implementation, run on the
same virtual-world data on 2026-12-14 (R 4.6.1):
- RCT: estimatr lm_robust / lm_lin (HC2); ATT and ATC by Lin's regression
  with the covariates centred at the treated or control means;
- Matching: Matching::Match(M = 1, Weight = 2, BiasAdjust = TRUE, ties = TRUE,
  Var.calc = 1) for the ATT, ATC and ATE; estimatr for regression adjustment;
  glm + weighted.mean for IPW; AIPW recomputed by hand in R.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import pytest

from causal_lab.estimators.registry import run_method, virtual_options
from causal_lab.estimators.matching import estimate_matching
from causal_lab.simulation_engine.method_worlds import MatchingWorldConfig, RCTWorldConfig, matching_world, rct_world


def _rows(result) -> dict:
    return {(r["estimand"], r["estimator"].key): r for r in result.details["estimates"]}


def test_every_row_is_complete_and_translatable():
    from causal_lab.ui.methods_page import estimates_frame
    from causal_lab.utils.i18n import t
    df, truth = rct_world(RCTWorldConfig(n=300, seed=1))
    result = run_method("rct", df, dict(truth["roles"]), virtual_options("rct", truth))
    frame = estimates_frame(result.details["estimates"], lambda key: t(key, "fr"))
    assert len(frame) == len(result.details["estimates"]) >= 5
    assert not frame.isna().any().any()


def test_rct_rows_equal_r_estimatr():
    df, truth = rct_world(RCTWorldConfig(n=400, effect_heterogeneity=1.0, seed=4))
    rows = _rows(run_method("rct", df, dict(truth["roles"]), virtual_options("rct", truth)))
    expected = {("ate", "est.diff_means_hc2"): (0.8625046347, 0.1898620557),
                ("ate", "est.ancova_hc2"): (0.9674386561, 0.1057582534),
                ("ate", "est.lin_hc2"): (0.9583641131, 0.0932796554),
                ("att", "est.lin_hc2"): (0.9262125618, 0.0935566668),
                ("atc", "est.lin_hc2"): (0.9946201177, 0.0937188742)}
    for key, (estimate, se) in expected.items():
        assert rows[key]["estimate"] == pytest.approx(estimate, abs=1e-9), key
        assert rows[key]["se"] == pytest.approx(se, abs=1e-9), key


def test_matching_rows_equal_r():
    df, truth = matching_world(MatchingWorldConfig(n=600, effect_heterogeneity=1.0, seed=2))
    rows = _rows(estimate_matching(df, "Y", "D", truth["roles"]["covariates"], n_bootstrap=0))
    exact = {("att", "est.nn_matching"): (0.8124878122, 0.1356086603),
             ("atc", "est.nn_matching"): (0.0657517353, 0.1436870567),     # one control has two tied matches
             ("ate", "est.nn_matching"): (0.3719135268, 0.1211169764),
             ("ate", "est.regression_adjustment"): (0.3845328052, 0.0949641997),
             ("att", "est.regression_adjustment"): (0.8851217738, 0.0981102537)}
    for key, (estimate, se) in exact.items():
        assert rows[key]["estimate"] == pytest.approx(estimate, abs=1e-9), key
        assert rows[key]["se"] == pytest.approx(se, abs=1e-9), key
    # The logit converges to a slightly different point in statsmodels and glm (about 1e-8).
    assert rows[("ate", "est.ipw_ate")]["estimate"] == pytest.approx(0.5093614720, abs=1e-6)
    assert rows[("att", "est.ipw_att")]["estimate"] == pytest.approx(0.8993390548, abs=1e-6)
    assert rows[("ate", "est.aipw_parametric")]["estimate"] == pytest.approx(0.4687176804, abs=1e-6)
    assert rows[("ate", "est.aipw_parametric")]["se"] == pytest.approx(0.1139014095, abs=1e-6)


def test_iv_rows_equal_r_aer_and_the_iv_identities():
    from causal_lab.estimators.iv import estimate_iv
    from causal_lab.simulation_engine.method_worlds import IVWorldConfig, iv_world
    df, truth = iv_world(IVWorldConfig(n=800, seed=3))
    rows = {r["estimator"].key: r for r in estimate_iv(df, "Y", "D", ["Z"], ["X"]).details["estimates"]}
    # AER::ivreg and lm with sandwich::vcovHC(type = "HC0")
    for key, (estimate, se) in {"est.iv_2sls": (1.3726537034, 0.4292646638),
                                "est.iv_first_stage": (0.2869030449, 0.0337175593),
                                "est.iv_reduced_form": (0.3938185271, 0.1464754866)}.items():
        assert rows[key]["estimate"] == pytest.approx(estimate, abs=1e-9), key
        assert rows[key]["se"] == pytest.approx(se, abs=1e-9), key
    # One instrument: LIML is 2SLS; 2SLS is reduced form over first stage; the
    # Anderson-Rubin test of zero is the reduced-form test.
    assert rows["est.iv_liml"]["estimate"] == pytest.approx(rows["est.iv_2sls"]["estimate"], abs=1e-10)
    assert rows["est.iv_2sls"]["estimate"] == pytest.approx(
        rows["est.iv_reduced_form"]["estimate"] / rows["est.iv_first_stage"]["estimate"], abs=1e-10)
    assert rows["est.iv_ar"]["p_value"] == pytest.approx(rows["est.iv_reduced_form"]["p_value"], rel=1e-6)


def test_overidentified_liml_equals_the_k_class_formula():
    import numpy as np
    from causal_lab.estimators.iv import estimate_iv
    from causal_lab.simulation_engine.method_worlds import IVWorldConfig, iv_world
    df, _ = iv_world(IVWorldConfig(n=800, seed=3))
    rng = np.random.default_rng(0)
    df["Z2"] = rng.normal(size=len(df))
    df["D"] = df["D"] + 0.4 * df["Z2"]
    rows = {r["estimator"].key: r for r in estimate_iv(df, "Y", "D", ["Z", "Z2"], ["X"]).details["estimates"]}
    y = df["Y"].to_numpy()
    x = np.column_stack([np.ones(len(df)), df["D"], df["X"]])
    w = np.column_stack([np.ones(len(df)), df["X"]])
    z = np.column_stack([w, df["Z"], df["Z2"]])
    annihilator = lambda a: np.eye(len(a)) - a @ np.linalg.pinv(a)
    yd = np.column_stack([y, df["D"]])
    kappa = min(np.linalg.eigvals(np.linalg.solve(yd.T @ annihilator(z) @ yd, yd.T @ annihilator(w) @ yd)).real)
    a = np.eye(len(y)) - kappa * annihilator(z)
    assert rows["est.iv_liml"]["estimate"] == pytest.approx(np.linalg.solve(x.T @ a @ x, x.T @ a @ y)[1], abs=1e-9)


def test_rdd_rows_include_both_inferences_and_the_fuzzy_ratio():
    from causal_lab.simulation_engine.method_worlds import RDDWorldConfig, rdd_world
    df, truth = rdd_world(RDDWorldConfig(compliance=0.6, seed=2))
    result = run_method("rdd", df, dict(truth["roles"]), virtual_options("rdd", truth))
    rows = {r["estimator"].key: r for r in result.details["estimates"]}
    assert rows["est.rd_conventional"]["estimate"] == pytest.approx(result.details["conventional"]["estimate"])
    assert rows["est.rd_robust"]["se"] == pytest.approx(result.details["robust"]["se"])
    # Fuzzy RD: the local Wald ratio of the outcome jump over the treatment jump.
    assert rows["est.rd_conventional"]["estimate"] == pytest.approx(
        rows["est.rd_reduced_form"]["estimate"] / rows["est.rd_first_stage"]["estimate"], rel=1e-10)
    assert sum(r["estimator"].key == "est.rd_bandwidth" for r in result.details["estimates"]) == 2


def test_synthetic_control_rows_and_the_equal_weight_did():
    import numpy as np
    from causal_lab.simulation_engine.method_worlds import SyntheticControlWorldConfig, synthetic_control_world
    df, truth = synthetic_control_world(SyntheticControlWorldConfig(seed=3))
    result = run_method("synthetic_control", df, dict(truth["roles"]), virtual_options("synthetic_control", truth))
    rows = {r["estimator"].key: r for r in result.details["estimates"]}
    assert rows["est.sc_main"]["estimate"] == result.estimate and rows["est.sc_main"]["p_value"] == result.p_value
    roles, tp = truth["roles"], virtual_options("synthetic_control", truth)["treatment_period"]
    wide = df.pivot(index=roles["period"], columns=roles["unit"], values=roles["outcome"])
    treated = virtual_options("synthetic_control", truth)["treated_unit"]
    gap = wide[treated] - wide.drop(columns=treated).mean(axis=1)
    assert rows["est.sc_did"]["estimate"] == pytest.approx(gap[gap.index >= tp].mean() - gap[gap.index < tp].mean())


def test_dml_rows():
    from causal_lab.simulation_engine.method_worlds import DMLWorldConfig, dml_world
    df, truth = dml_world(DMLWorldConfig(n=400, binary_treatment=1, seed=3))
    result = run_method("dml", df, dict(truth["roles"]), virtual_options("dml", truth))
    keys = [(r["estimand"], r["estimator"].key) for r in result.details["estimates"]]
    assert keys == [("theta_plr", "est.dml_plr"), ("ate", "est.dml_aipw"), ("none", "est.ols_linear_controls")]


def test_its_reml_row_equals_r_nlme():
    # nlme::gls(Y ~ k + post + I(k * post), correlation = corAR1(form = ~ period), method = "REML")
    from causal_lab.estimators.its import estimate_its
    from causal_lab.simulation_engine.method_worlds import ITSWorldConfig, its_world
    df, _ = its_world(ITSWorldConfig(seed=5))
    rows = {r["estimator"].key: r for r in estimate_its(df, "Y", "period", 24).details["estimates"]}
    assert rows["est.its_reml"]["estimate"] == pytest.approx(-1.99739193, abs=1e-7)
    assert rows["est.its_reml"]["se"] == pytest.approx(0.79932911, abs=1e-7)
    assert all(r["p_value"] is not None for r in rows.values())
