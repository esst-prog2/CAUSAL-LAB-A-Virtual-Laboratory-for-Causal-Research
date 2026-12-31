"""Placebo test of exclusion in a zero-first-stage group (course lecture 10): estimators/iv_exclusion.py."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from linearmodels.iv import IV2SLS

from causal_lab.estimators import iv_exclusion as X
from causal_lab.utils.i18n import LocalizedError
from causal_lab.utils.references import METHOD_REFERENCES, REFERENCES

LOCALES = Path(__file__).resolve().parents[1] / "locales"


def test_tsls_matches_linearmodels():
    y, d, z, g, _ = X.exclusion_world(X.ExclusionWorldConfig(seed=3))
    r = X.exclusion_test(y, d, z, g).table.set_index("estimator")
    m = g == 1
    df = pd.DataFrame({"y": y[m], "d": d[m], "z": z[m], "c": 1.0})
    fit = IV2SLS(df.y, df[["c"]], df.d, df.z).fit(cov_type="robust", debiased=True)   # HC1: n / (n - 2)
    assert r.loc["tsls", "estimate"] == pytest.approx(fit.params["d"], rel=1e-10)
    assert r.loc["tsls", "se"] == pytest.approx(fit.std_errors["d"], rel=1e-8)


def test_reduced_form_in_zero_group_estimates_the_direct_effect():
    y, d, z, g, beta = X.exclusion_world(X.ExclusionWorldConfig(n=400_000, direct=0.3, seed=1))
    r = X.exclusion_test(y, d, z, g)
    assert r.gamma == pytest.approx(0.3, abs=0.02)
    assert abs(r.fs_zero) < 0.02
    assert r.table.set_index("estimator").loc["tsls", "estimate"] == pytest.approx(beta + 0.3 / 0.5, abs=0.03)
    assert r.table.set_index("estimator").loc["corrected", "estimate"] == pytest.approx(beta, abs=0.05)


def test_corrected_se_adds_the_direct_effect_uncertainty():
    y, d, z, g, _ = X.exclusion_world(X.ExclusionWorldConfig(seed=5))
    r = X.exclusion_test(y, d, z, g)
    t = r.table.set_index("estimator")
    _, base_se, _, _ = X._iv_slope(y[g == 1] - r.gamma * z[g == 1], d[g == 1], z[g == 1])
    assert t.loc["corrected", "se"] ** 2 == pytest.approx(base_se ** 2 + r.gamma_se ** 2 / r.fs ** 2)


def test_conley_union_contains_the_tsls_interval_and_widens_with_delta():
    y, d, z, g, _ = X.exclusion_world(X.ExclusionWorldConfig(seed=7))
    t1 = X.exclusion_test(y, d, z, g, delta=0.1).table.set_index("estimator")
    t2 = X.exclusion_test(y, d, z, g, delta=0.4).table.set_index("estimator")
    assert t1.loc["conley_union", "ci_low"] <= t1.loc["tsls", "ci_low"]
    assert t1.loc["conley_union", "ci_high"] >= t1.loc["tsls", "ci_high"]
    assert t2.loc["conley_union", "ci_high"] - t2.loc["conley_union", "ci_low"] > \
        t1.loc["conley_union", "ci_high"] - t1.loc["conley_union", "ci_low"]
    assert "conley_union" not in X.exclusion_test(y, d, z, g).table["estimator"].values


def test_study_size_and_power():
    valid = X.exclusion_study(X.ExclusionWorldConfig(direct=0.0), reps=150)
    assert valid["placebo_rejects"] < 0.12 and valid["tsls_cover"] > 0.88
    bad = X.exclusion_study(X.ExclusionWorldConfig(direct=0.3), reps=150)
    assert bad["placebo_rejects"] > 0.6 and bad["tsls_cover"] < 0.2 and bad["corrected_cover"] > 0.88


def test_errors():
    with pytest.raises(LocalizedError):
        X.exclusion_test(np.zeros(50), np.zeros(50), np.zeros(50), np.ones(50))
    with pytest.raises(LocalizedError):
        X.exclusion_world(X.ExclusionWorldConfig(zero_share=0.0))


def test_locales_and_references():
    en, fr = (json.loads((LOCALES / f"{lang}.json").read_text(encoding="utf-8")) for lang in ("en", "fr"))
    keys = [k for k in en if k.startswith(("ivx.", "err.ivx"))]
    assert len(keys) > 20 and all(k in fr for k in keys)
    assert "PENDING" not in en["ivx.validation"] and "PENDING" not in fr["ivx.validation"]
    assert all(k in REFERENCES for k in METHOD_REFERENCES["iv_exclusion"])


def test_section_on_the_iv_page():
    from test_methods_page_tools import _app_with_result
    at = _app_with_result("iv")
    assert not at.exception, [e.message for e in at.exception]
    assert any("zero first stage" in e.label for e in at.expander)
