"""The classical omnibus test against directional summaries (course lecture 22): estimators/omnibus.py."""
import json
from pathlib import Path

import numpy as np
import pytest
import statsmodels.api as sm

from causal_lab.estimators import omnibus as O
from causal_lab.utils.i18n import LocalizedError
from causal_lab.utils.references import METHOD_REFERENCES, REFERENCES

LOCALES = Path(__file__).resolve().parents[1] / "locales"


def test_hotelling_equals_the_f_test_of_d_on_the_outcomes():
    y, d, _ = O.omnibus_world(O.OmnibusWorldConfig(seed=2))
    r = O.omnibus(y, d).tests.set_index("test")
    fit = sm.OLS(d, sm.add_constant(y)).fit()
    f = fit.f_test(np.eye(y.shape[1] + 1)[1:])
    assert r.loc["hotelling", "statistic"] == pytest.approx(float(f.fvalue), rel=1e-10)
    assert r.loc["hotelling", "p_value"] == pytest.approx(float(f.pvalue), rel=1e-8)


def test_effects_and_wald_by_hand():
    y, d, _ = O.omnibus_world(O.OmnibusWorldConfig(seed=3, outcomes=3))
    r = O.omnibus(y, d)
    t, c = d == 1, d == 0
    assert np.allclose(r.effects["effect"], y[t].mean(0) - y[c].mean(0))
    se = np.sqrt(y[t].var(0) / t.sum() + y[c].var(0) / c.sum())         # ddof 0: influence-function variance
    assert np.allclose(r.effects["se"], se)
    k = 1  # one outcome: the Wald statistic is the squared t
    r1 = O.omnibus(y[:, :k], d)
    assert r1.tests.set_index("test").loc["sur_wald", "statistic"] == pytest.approx(r1.effects["t"].iloc[0] ** 2)


def test_non_directional_test_rejects_when_effects_cancel():
    s = O.omnibus_study(O.OmnibusWorldConfig(pattern="mixed"), reps=200).set_index("test")
    assert s.loc["hotelling", "rejection"] > 0.85 and s.loc["index", "rejection"] < 0.12
    same = O.omnibus_study(O.OmnibusWorldConfig(pattern="same"), reps=200).set_index("test")
    assert same.loc["index", "rejection"] > same.loc["hotelling", "rejection"]


def test_size_under_the_null():
    s = O.omnibus_study(O.OmnibusWorldConfig(pattern="null"), reps=300)
    assert (s["rejection"] < 0.1).all()


def test_errors():
    with pytest.raises(LocalizedError):
        O.omnibus(np.zeros((6, 4)), np.array([0, 1, 0, 1, 0, 1]))
    with pytest.raises(LocalizedError):
        O.effects_of(O.OmnibusWorldConfig(pattern="spiral"))


def test_locales_and_references():
    en, fr = (json.loads((LOCALES / f"{lang}.json").read_text(encoding="utf-8")) for lang in ("en", "fr"))
    keys = [k for k in en if k.startswith(("omni.", "err.omni"))]
    assert len(keys) > 20 and all(k in fr for k in keys)
    assert "PENDING" not in en["omni.validation"] and "PENDING" not in fr["omni.validation"]
    assert all(k in REFERENCES for k in METHOD_REFERENCES["omnibus"])


def test_section_on_the_rct_page():
    from test_methods_page_tools import _app_with_result
    at = _app_with_result("rct")
    assert not at.exception, [e.message for e in at.exception]
    assert any("omnibus" in e.label for e in at.expander)
