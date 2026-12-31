"""Double sampling of attriters with worst-case bounds (course lecture 23): estimators/double_sampling.py."""
import json
from pathlib import Path

import numpy as np
import pytest

from causal_lab.estimators import double_sampling as S
from causal_lab.utils.i18n import LocalizedError
from causal_lab.utils.references import METHOD_REFERENCES, REFERENCES

LOCALES = Path(__file__).resolve().parents[1] / "locales"


def test_bounds_by_hand():
    # treated: 4 units, one attriter followed up and seen (Y = 1); control: 4 units, one attriter not followed
    y = np.array([1, 0, 1, 1, 0, 1, 0, 0], float)
    d = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    r = np.array([1, 1, 1, 0, 1, 1, 1, 0])
    fol = np.array([0, 0, 0, 1, 0, 0, 0, 0])
    s = np.array([0, 0, 0, 1, 0, 0, 0, 0])
    res = S.double_sampling_bounds(y, d, r, fol, s, f=1.0, y_min=0, y_max=1, draws=20).table.set_index("design")
    # treated mean known exactly 3/4; control in [1/4, 2/4]
    assert res.loc["double_sampling", "low"] == pytest.approx(0.75 - 0.5)
    assert res.loc["double_sampling", "high"] == pytest.approx(0.75 - 0.25)
    # without follow-up the treated attriter is unknown too: treated in [2/4, 3/4]
    assert res.loc["no_followup", "low"] == pytest.approx(0.5 - 0.5)
    assert res.loc["no_followup", "high"] == pytest.approx(0.75 - 0.25)


def test_unseen_outcomes_are_never_used():
    y, d, r, fol, s, _ = S.double_sampling_world(S.DoubleSamplingConfig(seed=2))
    a = S.double_sampling_bounds(y, d, r, fol, s, 0.3, 0, 1, draws=10).table
    seen = (r == 1) | ((fol == 1) & (s == 1))
    b = S.double_sampling_bounds(np.where(seen, y, 0.5), d, r, fol, s, 0.3, 0, 1, draws=10).table
    assert np.allclose(a[["low", "high"]], b[["low", "high"]])


def test_complete_followup_identifies_the_effect():
    y, d, r, fol, s, tau = S.double_sampling_world(
        S.DoubleSamplingConfig(n=200_000, followup_share=1.0, followup_response=1.0, seed=1))
    t = S.double_sampling_bounds(y, d, r, fol, s, 1.0, 0, 1, draws=5).table.set_index("design")
    assert t.loc["double_sampling", "width"] == pytest.approx(0.0, abs=1e-12)
    assert t.loc["double_sampling", "low"] == pytest.approx(tau, abs=0.01)


def test_double_sampling_narrows_the_bounds_and_keeps_the_truth():
    y, d, r, fol, s, tau = S.double_sampling_world(S.DoubleSamplingConfig(n=200_000, seed=4))
    res = S.double_sampling_bounds(y, d, r, fol, s, 0.3, 0, 1, draws=5)
    t = res.table.set_index("design")
    assert t.loc["double_sampling", "width"] < 0.3 * t.loc["no_followup", "width"]
    for k in t.index:
        assert t.loc[k, "low"] - 0.01 <= tau <= t.loc[k, "high"] + 0.01
    assert res.complete_case - tau > 0.03                    # complete cases are biased in this world


def test_errors():
    with pytest.raises(LocalizedError):
        S.double_sampling_bounds([0.5, 2.0], [0, 1], [1, 1], [0, 0], [0, 0], 0.3, 0, 1)
    with pytest.raises(LocalizedError):
        S.double_sampling_world(S.DoubleSamplingConfig(followup_share=1.5))


def test_locales_and_references():
    en, fr = (json.loads((LOCALES / f"{lang}.json").read_text(encoding="utf-8")) for lang in ("en", "fr"))
    keys = [k for k in en if k.startswith(("dsamp.", "err.dsamp"))]
    assert len(keys) > 25 and all(k in fr for k in keys)
    assert "PENDING" not in en["dsamp.validation"] and "PENDING" not in fr["dsamp.validation"]
    assert all(k in REFERENCES for k in METHOD_REFERENCES["double_sampling"])


def test_section_on_the_rct_page():
    from test_methods_page_tools import _app_with_result
    at = _app_with_result("rct")
    assert not at.exception, [e.message for e in at.exception]
    assert any("Double sampling" in e.label for e in at.expander)
