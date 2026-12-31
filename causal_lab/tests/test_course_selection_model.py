"""Selection models for missing outcomes (course lecture 23): estimators/selection_model.py."""
import json
from pathlib import Path

import numpy as np
import pytest
import statsmodels.api as sm
from scipy import stats

from causal_lab.estimators import selection_model as H
from causal_lab.utils.i18n import LocalizedError
from causal_lab.utils.references import METHOD_REFERENCES, REFERENCES

LOCALES = Path(__file__).resolve().parents[1] / "locales"


def test_probit_matches_statsmodels():
    y, d, x, w, r, _ = H.selection_world(H.SelectionWorldConfig(seed=1))
    z = np.column_stack([np.ones_like(d), d, x, w])
    assert np.allclose(H._probit_index(r, z), z @ sm.Probit(r, z).fit(disp=0).params, atol=1e-8)


def test_heckman_two_step_by_hand():
    y, d, x, w, r, _ = H.selection_world(H.SelectionWorldConfig(seed=3))
    z = np.column_stack([np.ones_like(d), d, x, w])
    idx = z @ sm.Probit(r, z).fit(disp=0).params
    mills = stats.norm.pdf(idx) / stats.norm.cdf(idx)
    obs = r == 1
    ols = sm.OLS(y[obs], np.column_stack([np.ones(obs.sum()), d[obs], x[obs], mills[obs]])).fit()
    assert H._point(y, d, x, w, r)["heckman"] == pytest.approx(ols.params[1], abs=1e-8)


def test_unseen_outcomes_are_never_used():
    y, d, x, w, r, _ = H.selection_world(H.SelectionWorldConfig(seed=2))
    a = H.selection_estimates(y, d, x, w, r, draws=25).table
    b = H.selection_estimates(np.where(r == 1, y, 99.0), d, x, w, r, draws=25).table
    assert np.allclose(a[["estimate", "se"]], b[["estimate", "se"]])


def test_large_sample_normal_errors():
    y, d, x, w, r, b = H.selection_world(H.SelectionWorldConfig(n=200_000, response_shift=1.0, seed=4))
    p = H._point(y, d, x, w, r)
    assert p["heckman"] == pytest.approx(b, abs=0.02)
    assert p["series"] == pytest.approx(b, abs=0.02)
    assert abs(p["complete_case"] - b) > 0.05


def test_large_sample_skewed_errors():
    y, d, x, w, r, b = H.selection_world(H.SelectionWorldConfig(n=200_000, response_shift=1.0, errors="skewed",
                                                                seed=5))
    p = H._point(y, d, x, w, r)
    assert abs(p["series"] - b) < abs(p["heckman"] - b)
    assert abs(p["series"] - b) < abs(p["complete_case"] - b)


def test_skewed_errors_have_unit_variance():
    y, d, x, w, r, b = H.selection_world(H.SelectionWorldConfig(n=200_000, errors="skewed", seed=6))
    u = y - 0.5 - b * d - 0.5 * x
    assert u.mean() == pytest.approx(0, abs=0.01) and u.var() == pytest.approx(1, abs=0.02)


def test_errors():
    with pytest.raises(LocalizedError):
        H.selection_estimates(np.zeros(50), np.zeros(50), np.zeros(50), np.zeros(50), np.ones(50))
    with pytest.raises(LocalizedError):
        H.selection_world(H.SelectionWorldConfig(errors="cauchy"))


def test_locales_and_references():
    en, fr = (json.loads((LOCALES / f"{lang}.json").read_text(encoding="utf-8")) for lang in ("en", "fr"))
    keys = [k for k in en if k.startswith(("heck.", "err.heck"))]
    assert len(keys) > 20 and all(k in fr for k in keys)
    assert "PENDING" not in en["heck.validation"] and "PENDING" not in fr["heck.validation"]
    assert all(k in REFERENCES for k in METHOD_REFERENCES["selection_model"])


def test_section_on_the_rct_page():
    from test_methods_page_tools import _app_with_result
    at = _app_with_result("rct")
    assert not at.exception, [e.message for e in at.exception]
    assert any("Selection models" in e.label for e in at.expander)
