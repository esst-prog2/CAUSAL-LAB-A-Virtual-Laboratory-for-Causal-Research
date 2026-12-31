"""Complier characteristics and the control function (course lecture 9): estimators/iv_compliers.py."""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from causal_lab.estimators import iv_compliers as C
from causal_lab.estimators.iv import estimate_iv
from causal_lab.utils.i18n import LocalizedError

LOCALES = Path(__file__).resolve().parents[1] / "locales"
warnings.filterwarnings("ignore")


def _world(**kw):
    return C.complier_world(C.ComplierWorldConfig(**kw))


@pytest.mark.parametrize("seed", range(5))
def test_decomposition_equals_kappa_weights(seed):
    df, _ = _world(n=700, heterogeneity=0.5, seed=seed)
    x = df[["X", "W"]].to_numpy()
    point = C._profile_point(x, df["Y"].to_numpy(), df["D"].to_numpy(float), df["Z"].to_numpy(float))
    assert point["complier"] == pytest.approx(C.kappa_means(x, df["D"], df["Z"]), abs=1e-12)
    assert np.mean(C.kappa(df["D"], df["Z"])) == pytest.approx(point["pi_c"], abs=1e-12)


def test_type_means_add_up_to_the_sample_mean():
    df, _ = _world(n=1000, seed=3)
    p = C.complier_profile(df, None, "D", "Z", ["X", "W"], draws=20)
    s = p.shares.set_index("type")["share"]
    assert s.sum() == pytest.approx(1)
    for _, row in p.covariates.iterrows():
        total = row["complier"] * s["complier"] + row["always"] * s["always"] + row["never"] * s["never"]
        assert total == pytest.approx(row["sample"], abs=1e-12)
    assert p.outcomes.empty


def test_complier_outcomes_give_the_wald_estimate():
    df, _ = _world(n=1500, seed=4)
    p = C.complier_profile(df, "Y", "D", "Z", [], draws=20)
    late = p.outcomes.set_index("quantity")["estimate"]
    wald = (df.Y[df.Z == 1].mean() - df.Y[df.Z == 0].mean()) / (df.D[df.Z == 1].mean() - df.D[df.Z == 0].mean())
    assert late["late"] == pytest.approx(wald, abs=1e-12)
    assert late["y1"] - late["y0"] == pytest.approx(wald, abs=1e-12)


def test_large_sample_recovers_the_true_profile():
    df, truth = _world(n=200_000, heterogeneity=0.5, seed=1)
    p = C.complier_profile(df, "Y", "D", "Z", ["X", "W"], draws=2)
    cov = p.covariates.set_index("covariate")
    assert cov.loc["X", "complier"] == pytest.approx(truth["complier_x"], abs=0.02)
    assert cov.loc["W", "complier"] == pytest.approx(truth["complier_w"], abs=0.02)
    assert cov.loc["X", "always"] == pytest.approx(truth["always_x"], abs=0.01)
    assert cov.loc["X", "never"] == pytest.approx(truth["never_x"], abs=0.01)
    out = p.outcomes.set_index("quantity")["estimate"]
    assert out["y0"] == pytest.approx(truth["complier_y0"], abs=0.05)
    assert out["late"] == pytest.approx(truth["late"], abs=0.05)
    assert np.isnan(cov.loc["X", "ratio"]) and np.isfinite(cov.loc["W", "ratio"])


@pytest.mark.parametrize("controls", [[], ["X"], ["X", "W"]])
def test_linear_control_function_is_2sls(controls):
    df, _ = _world(n=800, seed=6)
    t = C.control_function(df, "Y", "D", ["Z"], controls, draws=5).table.set_index("estimator")
    iv = estimate_iv(df, "Y", "D", ["Z"], controls)
    assert t.loc["cf_linear", "estimate"] == pytest.approx(iv.estimate, abs=1e-10)
    assert t.loc["2sls", "estimate"] == pytest.approx(iv.estimate, abs=1e-10)


def test_exogeneity_test_is_the_regression_hausman_test():
    df, _ = _world(n=800, seed=7)
    t = C.control_function(df, "Y", "D", ["Z"], ["X"], draws=5).table.set_index("estimator")
    first = sm.OLS(df.D, sm.add_constant(df[["Z", "X"]])).fit()
    second = sm.OLS(df.Y, sm.add_constant(pd.DataFrame({"D": df.D, "X": df.X, "v": first.resid}))).fit(cov_type="HC1")
    assert t.loc["exogeneity", "estimate"] == pytest.approx(second.params["v"], rel=1e-10)
    assert t.loc["exogeneity", "p_value"] == pytest.approx(second.pvalues["v"], rel=1e-6)


def test_probit_row_only_for_a_binary_treatment():
    df, _ = _world(n=600, seed=2)
    assert "cf_probit" in set(C.control_function(df, "Y", "D", ["Z"], ["X"], draws=5).table["estimator"])
    df["D"] = df["D"] + 0.1 * df["X"]
    assert "cf_probit" not in set(C.control_function(df, "Y", "D", ["Z"], ["X"], draws=5).table["estimator"])


def test_errors():
    df, _ = _world(n=500, seed=1)
    bad = df.assign(Z=df["Z"] * 2.0)
    with pytest.raises(LocalizedError) as exc:
        C.complier_profile(bad, "Y", "D", "Z", ["X"])
    assert exc.value.msg.key == "err.compliers_binary"
    flipped = df.assign(Z=1 - df["Z"])
    with pytest.raises(LocalizedError) as exc:
        C.complier_profile(flipped, "Y", "D", "Z", ["X"])
    assert exc.value.msg.key == "err.compliers_share"


def test_world_is_monotone_and_shares_add_up():
    _, truth = _world(n=5000, seed=9)
    assert truth["complier_share"] + truth["always_share"] + truth["never_share"] == pytest.approx(1)
    assert truth["always_x"] > truth["complier_x"] > truth["never_x"]


def test_locale_keys_in_both_languages():
    en, fr = (json.loads((LOCALES / f"{lang}.json").read_text(encoding="utf-8")) for lang in ("en", "fr"))
    keys = [k for k in en if k.startswith(("cmp.", "err.compliers"))]
    assert len(keys) > 40 and all(k in fr for k in keys)
    assert en["cmp.validation"] != "TBD" and fr["cmp.validation"] != "TBD"


def test_section_on_the_iv_page():
    from test_methods_page_tools import _app_with_result
    at = _app_with_result("iv")
    assert any("compliers" in e.label for e in at.expander)
    assert any("Marbach" in c.value for c in at.caption)
