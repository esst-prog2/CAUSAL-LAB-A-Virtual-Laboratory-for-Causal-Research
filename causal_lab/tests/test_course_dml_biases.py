"""Regularization and overfitting biases of ML plug-ins (course lecture 8): estimators/dml_biases.py."""
import json
from pathlib import Path

import numpy as np
import pytest

from causal_lab.estimators import dml_biases as B
from causal_lab.estimators.dml import cross_fitted_aipw
from causal_lab.utils.i18n import LocalizedError
from causal_lab.utils.references import METHOD_REFERENCES, REFERENCES

LOCALES = Path(__file__).resolve().parents[1] / "locales"


@pytest.fixture(scope="module")
def draw():
    y, d, x, tau = B.dml_world(B.DmlWorldConfig(n=800, seed=11))
    return y, d, x, tau, B.estimates(y, d, x, seed=0)


def test_cross_fit_is_the_dml_module(draw):
    y, d, x, _, est = draw
    cf = cross_fitted_aipw(y, d, x, n_folds=5, seed=0)
    assert est["aipw_cross_fit"] == pytest.approx((cf["estimate"], cf["se"]))


def test_in_sample_residuals_shrink_the_standard_error(draw):
    _, _, _, _, est = draw
    assert est["aipw_in_sample"][1] < 0.7 * est["aipw_cross_fit"][1]
    assert np.isnan(est["or_plugin"][1]) and np.isnan(est["ipw_plugin"][1])


def test_world_is_confounded():
    y, d, x, tau = B.dml_world(B.DmlWorldConfig(n=20_000, seed=1))
    naive = y[d == 1].mean() - y[d == 0].mean()
    assert abs(naive - tau) > 0.5


def test_errors():
    with pytest.raises(LocalizedError):
        B.dml_world(B.DmlWorldConfig(n=50))
    with pytest.raises(LocalizedError):
        B.estimates(np.ones(30), np.r_[np.ones(29), 0], np.ones((30, 2)))


def test_locales_and_references():
    en, fr = (json.loads((LOCALES / f"{lang}.json").read_text(encoding="utf-8")) for lang in ("en", "fr"))
    keys = [k for k in en if k.startswith(("dmlb.", "err.dmlb"))]
    assert len(keys) > 15 and all(k in fr for k in keys)
    assert "PENDING" not in en["dmlb.validation"] and "PENDING" not in fr["dmlb.validation"]
    assert all(k in REFERENCES for k in METHOD_REFERENCES["dml_biases"])


def test_section_on_the_dml_page():
    from test_methods_page_tools import _app_with_result
    at = _app_with_result("dml")
    assert not at.exception, [e.message for e in at.exception]
    assert any("orthogonal score and cross-fitting" in e.label for e in at.expander)
