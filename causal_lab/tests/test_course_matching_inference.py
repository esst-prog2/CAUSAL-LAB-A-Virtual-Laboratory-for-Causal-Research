"""Inference for matching with replacement (course lecture 7): estimators/matching_inference.py."""
import json
from pathlib import Path

import numpy as np
import pytest

from causal_lab.estimators import match_options as MO
from causal_lab.estimators import matching_inference as M
from causal_lab.utils.i18n import LocalizedError
from causal_lab.utils.references import METHOD_REFERENCES, REFERENCES

LOCALES = Path(__file__).resolve().parents[1] / "locales"


def test_nearest_neighbour_and_counts():
    y_t, x_t, y_c, x_c, _ = M.match_world(M.MatchWorldConfig(n_treated=150, controls_per_treated=2))
    brute = np.argmin(np.abs(x_t[:, None] - x_c[None, :]), axis=1)
    assert np.array_equal(M._match_1d(x_t, x_c), brute)
    tau, k = M.att(y_t, x_t, y_c, x_c)
    assert k.sum() == len(y_t) and tau == pytest.approx(np.mean(y_t - y_c[brute]))


def test_abadie_imbens_variance_matches_match_options_without_ties():
    """Same formula as the matching page; with well-spaced X no tie tolerance applies."""
    rng = np.random.default_rng(0)
    x_t, x_c = np.sort(rng.uniform(0, 1, 30)), np.linspace(0, 1, 40)
    x_t = x_t + 0.25 / 39                         # never halfway between two controls
    y_t, y_c = 1 + rng.normal(0, 1, 30), rng.normal(0, 1, 40)
    tau, k = M.att(y_t, x_t, y_c, x_c)
    f = MO.nn_att(np.r_[y_t, y_c], np.r_[np.ones(30), np.zeros(40)], np.r_[x_t, x_c], bias_adjust=False)
    assert tau == pytest.approx(f.att)
    assert M.ai_se(y_t, x_t, y_c, x_c, k) == pytest.approx(f.se, rel=0.05)


def test_weighted_bootstrap_tracks_the_analytical_se():
    y_t, x_t, y_c, x_c, _ = M.match_world(M.MatchWorldConfig(n_treated=300, controls_per_treated=2, seed=5))
    r = M.matching_inference(y_t, x_t, y_c, x_c, boot=400, sub=50)
    assert r.se["weighted_bootstrap"] == pytest.approx(r.se["abadie_imbens"], rel=0.15)
    assert all(r.ci[m][0] < r.estimate < r.ci[m][1] for m in M.METHODS)


def test_naive_bootstrap_overstates_with_many_controls():
    s = M.inference_study(M.MatchWorldConfig(n_treated=100, controls_per_treated=4.0), reps=80, boot=60, sub=30)
    s = s.set_index("method")
    assert s.loc["naive_bootstrap", "se_over_sd"] > s.loc["abadie_imbens", "se_over_sd"]


def test_errors():
    with pytest.raises(LocalizedError):
        M.match_world(M.MatchWorldConfig(n_treated=5))
    with pytest.raises(LocalizedError):
        M.matching_inference(np.ones(5), np.ones(5), np.ones(20), np.ones(20))


def test_locales_and_references():
    en, fr = (json.loads((LOCALES / f"{lang}.json").read_text(encoding="utf-8")) for lang in ("en", "fr"))
    keys = [k for k in en if k.startswith(("minf.", "err.minf"))]
    assert len(keys) > 18 and all(k in fr for k in keys)
    assert "PENDING" not in en["minf.validation"] and "PENDING" not in fr["minf.validation"]
    assert all(k in REFERENCES for k in METHOD_REFERENCES["matching_inference"])


def test_section_on_the_matching_page():
    from test_methods_page_tools import _app_with_result
    at = _app_with_result("matching")
    assert not at.exception, [e.message for e in at.exception]
    assert any("naive bootstrap fails" in e.label for e in at.expander)
