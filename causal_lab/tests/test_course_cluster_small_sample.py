"""Few clusters: Moulton factor, CR2 with Bell-McCaffrey df, wild cluster bootstrap (course lecture 4): estimators/cluster_small_sample.py."""
import json
from pathlib import Path

import numpy as np
import pytest
import statsmodels.api as sm

from causal_lab.estimators import cluster_small_sample as C
from causal_lab.utils.i18n import LocalizedError
from causal_lab.utils.references import METHOD_REFERENCES, REFERENCES

LOCALES = Path(__file__).resolve().parents[1] / "locales"


def _data(**kw):
    return C.cluster_world(C.ClusterWorldConfig(**kw))


def test_cr1_and_iid_match_statsmodels():
    y, x, g, _ = _data(unequal=True, seed=3)
    f = C.cluster_fit(y, x, g)
    ols = sm.OLS(y, x).fit()
    cl = sm.OLS(y, x).fit(cov_type="cluster", cov_kwds={"groups": g})
    assert f.estimate == pytest.approx(ols.params[1])
    assert f.se["iid"] == pytest.approx(ols.bse[1])
    assert f.se["cr1"] == pytest.approx(cl.bse[1], rel=1e-8)


def test_cr2_is_unbiased_under_iid_errors():
    """E[V_CR2] = trace(M) exactly equals the true variance when errors are i.i.d."""
    y, x, g, _ = _data(clusters=8, unequal=True, treated_share=0.25, icc=0.0, seed=1)
    xtxi = np.linalg.inv(x.T @ x)
    ell = xtxi[:, 1]
    tr = 0.0
    for k in np.unique(g):
        i = np.flatnonzero(g == k)
        xg = x[i]
        w = C._inv_sqrt_psd(np.eye(len(i)) - xg @ xtxi @ xg.T) @ (xg @ ell)
        col = -x @ (xtxi @ (xg.T @ w))
        col[i] += w
        tr += col @ col
    assert tr == pytest.approx(xtxi[1, 1], rel=1e-10)


def test_bell_mccaffrey_df():
    y, x, g, _ = _data(clusters=10, treated_share=0.5)
    assert C.cluster_fit(y, x, g).df["cr2_bm"] == pytest.approx(8.0, abs=1e-6)   # G - 2, balanced design
    y, x, g, _ = _data(clusters=20, treated_share=0.1, unequal=True, seed=4)
    assert C.cluster_fit(y, x, g).df["cr2_bm"] < 5                                 # two treated clusters


def test_moulton_factor():
    assert C.moulton_factor(np.full(10, 30), 1.0, 0.2) == pytest.approx(1 + 29 * 0.2)
    sizes = np.array([10, 20, 30, 40])
    assert C.moulton_factor(sizes, 0.5, 0.1) == pytest.approx(1 + (sizes.var() / 25 + 24) * 0.05)


def test_bootstrap_p_values_in_range_and_reject_big_effects():
    y, x, g, _ = _data(clusters=12, effect=3.0, icc=0.1, seed=2)
    f = C.cluster_fit(y, x, g, bootstrap=199, seed=0)
    assert all(0 <= f.p[m] <= 1 for m in C.METHODS)
    assert f.p["wcr_rademacher"] < 0.05 and f.p["wcr_webb"] < 0.05


def test_errors():
    with pytest.raises(LocalizedError):
        C.cluster_world(C.ClusterWorldConfig(clusters=3))
    with pytest.raises(LocalizedError):
        C.cluster_fit(np.ones(4), np.ones((4, 2)), [0, 0, 1, 1])


def test_locales_and_references():
    en, fr = (json.loads((LOCALES / f"{lang}.json").read_text(encoding="utf-8")) for lang in ("en", "fr"))
    keys = [k for k in en if k.startswith(("css.", "err.css"))]
    assert len(keys) > 25 and all(k in fr for k in keys)
    assert "PENDING" not in en["css.validation"] and "PENDING" not in fr["css.validation"]
    assert all(k in REFERENCES for k in METHOD_REFERENCES["cluster_small_sample"])


def test_section_on_the_rct_page():
    from test_methods_page_tools import _app_with_result
    at = _app_with_result("rct")
    assert not at.exception, [e.message for e in at.exception]
    assert any("Few clusters" in e.label for e in at.expander)
    assert any("Bell-McCaffrey df" in c.value for c in at.caption)
