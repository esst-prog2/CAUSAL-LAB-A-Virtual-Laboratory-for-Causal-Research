"""Prediction intervals and subsampling for the synthetic control (course lecture 14): estimators/sc_inference.py."""
import json
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from causal_lab.estimators import sc_inference as S
from causal_lab.estimators.synthetic_control import _simplex_weights
from causal_lab.utils.i18n import LocalizedError
from causal_lab.utils.references import METHOD_REFERENCES, REFERENCES

LOCALES = Path(__file__).resolve().parents[1] / "locales"


def _run(alpha=0.10, draws=200, **kw):
    y1, y0, n_pre, eff = S.sc_world(S.ScWorldConfig(**kw))
    return S.sc_inference(y1, y0, n_pre, alpha=alpha, draws=draws), y1, y0, n_pre, eff


def test_weights_gap_and_interval_arithmetic():
    r, y1, y0, n, _ = _run()
    w = _simplex_weights(y1[:n], y0[:n], np.ones(n))
    assert np.allclose(r.weights, w)
    p = r.per_period
    assert np.allclose(p["gap"], y1[n:] - y0[n:] @ w)
    e = stats.norm.ppf(1 - 0.10 / 4) * r.sigma
    assert np.allclose(p["gaussian_low"], p["gap"] - p["in_high"] - e)
    assert np.allclose(p["gaussian_high"], p["gap"] - p["in_low"] + e)
    assert (p["gaussian_low"] < p["gap"]).all() and (p["gap"] < p["gaussian_high"]).all()
    free = (w > 1e-6).sum() - 1
    u = y1[:n] - y0[:n] @ w
    assert r.sigma == pytest.approx(np.sqrt(u @ u / (n - free)))


def test_average_post_only_and_ordering():
    r, *_ = _run()
    a = r.average.set_index("method")
    half = stats.norm.ppf(0.95) * r.sigma / np.sqrt(r.n_post)
    assert a.loc["post_only", "ci_high"] - a.loc["post_only", "ci_low"] == pytest.approx(2 * half)
    assert (a["estimate"] == r.per_period["gap"].mean()).all()
    assert r.m == S.subsample_size(r.n_pre) == 10


def test_exact_fit_has_no_in_sample_error():
    rng = np.random.default_rng(0)
    y0 = rng.normal(size=(30, 4)) + np.arange(4)
    y1 = y0 @ np.array([0.6, 0.4, 0, 0])
    r = S.sc_inference(y1, y0, 24, draws=50)
    assert np.abs(r.per_period[["in_low", "in_high"]].to_numpy()).max() < 1e-3


def test_reproducible():
    a, *_ = _run(seed=3)
    b, *_ = _run(seed=3)
    assert a.per_period.equals(b.per_period) and a.average.equals(b.average)


def test_coverage_small_monte_carlo():
    cov, sub, post = [], 0, 0
    for s in range(60):
        r, *_, eff = _run(seed=100 + s, draws=100, post_periods=30)
        p = r.per_period
        cov.append(np.mean((p["gaussian_low"] <= eff) & (eff <= p["gaussian_high"])))
        a = r.average.set_index("method")
        sub += a.loc["subsampling", "ci_low"] <= eff <= a.loc["subsampling", "ci_high"]
        post += a.loc["post_only", "ci_low"] <= eff <= a.loc["post_only", "ci_high"]
    assert np.mean(cov) > 0.9
    assert sub >= post


def test_errors():
    y1, y0, n, _ = S.sc_world(S.ScWorldConfig())
    for kw, key in ((dict(n_pre=4), "err.scpi_shapes"), (dict(n_pre=n, alpha=1.5), "err.scpi_alpha"),
                    (dict(n_pre=n, m=n), "err.scpi_m")):
        with pytest.raises(LocalizedError) as exc:
            S.sc_inference(y1, y0, draws=20, **kw)
        assert exc.value.msg.key == key
    with pytest.raises(LocalizedError):
        S.sc_world(S.ScWorldConfig(donors=2))


def test_locale_keys_and_references():
    en, fr = (json.loads((LOCALES / f"{lang}.json").read_text(encoding="utf-8")) for lang in ("en", "fr"))
    keys = [k for k in en if k.startswith(("scpi.", "err.scpi"))]
    assert len(keys) > 25 and all(k in fr for k in keys)
    assert all(item.split(":")[0] in REFERENCES for item in METHOD_REFERENCES["sc_inference"])


def test_section_on_the_sc_page():
    from test_methods_page_tools import _app_with_result
    at = _app_with_result("synthetic_control")
    assert not at.exception, [e.message for e in at.exception]
    assert any("prediction intervals" in e.label for e in at.expander)
    assert any("Cattaneo" in c.value for c in at.caption)
