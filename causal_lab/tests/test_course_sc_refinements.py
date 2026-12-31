"""Demeaned SC, penalized SC and the sensitivity of the placebo test (course lecture 14): estimators/sc_refinements.py."""
import json
from pathlib import Path

import numpy as np
import pytest

from causal_lab.estimators import sc_refinements as S
from causal_lab.utils.i18n import LocalizedError
from causal_lab.utils.references import METHOD_REFERENCES, REFERENCES

LOCALES = Path(__file__).resolve().parents[1] / "locales"


def test_demeaned_sc_removes_the_level_bias():
    r = S.refine_study(S.RefineWorldConfig(scenario="level_outside"), reps=60).set_index("estimator")
    assert abs(r.loc["demeaned", "bias"]) < 0.1
    assert r.loc["demeaned", "rmse"] < 0.6 * r.loc["standard", "rmse"]


def test_demeaned_sc_ignores_a_constant_shift_of_the_treated_unit():
    y1, y0, n, _ = S.refine_world(S.RefineWorldConfig())
    _, g1 = S.sc_fit(y1, y0, n, demean=True)
    _, g2 = S.sc_fit(y1 + 10.0, y0, n, demean=True)
    assert np.allclose(g1, g2, atol=1e-5)


def test_penalty_limits_and_uniqueness():
    y1, y0, n, _ = S.refine_world(S.RefineWorldConfig(scenario="inside_hull", pre_periods=5))
    w_inf, _ = S.sc_fit(y1, y0, n, lam=np.inf)
    dist = ((y1[:n, None] - y0[:n]) ** 2).sum(axis=0)
    assert w_inf[np.argmin(dist)] == 1.0
    rng = np.random.default_rng(3)
    ws = [S.sc_fit(y1, y0, n, lam=0.1, start=rng.dirichlet(np.ones(y0.shape[1])))[0] for _ in range(4)]
    assert all(np.allclose(ws[0], w, atol=1e-3) for w in ws)
    path = S.lambda_path(y1, y0, n)
    assert path["donors_used"].iloc[-1] == 1 and path["pre_rmspe"].is_monotonic_increasing


def test_non_unique_weights_inside_the_hull_only():
    y1, y0, n, _ = S.refine_world(S.RefineWorldConfig(scenario="inside_hull", pre_periods=5))
    m = S.multiple_solutions(y1, y0, n, tol=1e-3)
    assert len(m) > 1 and m["estimate"].max() - m["estimate"].min() > 0.1
    y1, y0, n, _ = S.refine_world(S.RefineWorldConfig(scenario="level_outside"))
    m = S.multiple_solutions(y1, y0, n, starts=8, tol=1e-3)
    assert m["estimate"].max() - m["estimate"].min() < 0.01


def test_placebo_sensitivity_closed_form():
    y1, y0, n, _ = S.refine_world(S.RefineWorldConfig(effect=3.0))
    r = S.placebo_sensitivity(y1, y0, n, alpha=0.10)
    assert r.p_uniform == pytest.approx(1 / len(r.ratios))
    above = int((r.ratios["ratio"] >= r.ratios["ratio"].iloc[0]).sum())
    below = len(r.ratios) - above
    p = above * np.exp(r.phi_star) / (above * np.exp(r.phi_star) + below)
    assert p == pytest.approx(0.10)
    assert r.curve["p_worst"].iloc[0] == pytest.approx(r.p_uniform)
    assert r.curve["p_worst"].is_monotonic_increasing


def test_errors():
    with pytest.raises(LocalizedError):
        S.sc_fit(np.ones(5), np.ones((5, 1)), 3)
    with pytest.raises(LocalizedError):
        S.refine_world(S.RefineWorldConfig(scenario="other"))


def test_locales_and_references():
    en, fr = (json.loads((LOCALES / f"{lang}.json").read_text(encoding="utf-8")) for lang in ("en", "fr"))
    keys = [k for k in en if k.startswith(("scr.", "err.scr"))]
    assert len(keys) > 30 and all(k in fr for k in keys)
    assert "PENDING" not in en["scr.validation"] and "PENDING" not in fr["scr.validation"]
    assert all(k in REFERENCES for k in METHOD_REFERENCES["sc_refinements"])


def test_section_on_the_sc_page():
    from test_methods_page_tools import _app_with_result
    at = _app_with_result("synthetic_control")
    assert not at.exception, [e.message for e in at.exception]
    assert any("demeaned and penalized" in e.label for e in at.expander)
    assert any("Abadie & L'Hour" in c.value or "Abadie, A., & L'Hour" in c.value for c in at.caption)
