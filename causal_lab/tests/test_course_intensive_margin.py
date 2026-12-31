"""Extensive and intensive margins, Lee bounds with covariates (course lecture 11): estimators/intensive_margin.py."""
import json
from pathlib import Path

import numpy as np
import pytest

from causal_lab.estimators import intensive_margin as I
from causal_lab.estimators.bounds import lee_bounds
from causal_lab.utils.i18n import LocalizedError
from causal_lab.utils.references import METHOD_REFERENCES, REFERENCES

LOCALES = Path(__file__).resolve().parents[1] / "locales"


def test_unconditional_bounds_are_lee_bounds_with_zeros_as_missing():
    y, d, x, _ = I.margin_world(I.MarginWorldConfig(seed=3))
    r = I.margin_bounds(y, d, draws=20)
    lee = lee_bounds(np.where(y > 0, y, np.nan), d, draws=5)
    row = r.table.iloc[0]
    assert row["low"] == pytest.approx(lee["low"]) and row["high"] == pytest.approx(lee["high"])
    assert r.p1 == pytest.approx(lee["p1"]) and r.p0 == pytest.approx(lee["p0"])


def test_bounds_contain_the_truth_in_a_large_sample():
    y, d, x, tau = I.margin_world(I.MarginWorldConfig(n=40000, seed=1))
    r = I.margin_bounds(y, d, x, draws=10).table.set_index("estimand")
    for k in ("unconditional", "conditional"):
        assert r.loc[k, "low"] - 0.02 <= tau <= r.loc[k, "high"] + 0.02
    assert r.loc["conditional", "high"] - r.loc["conditional", "low"] < r.loc["unconditional", "high"] - r.loc["unconditional", "low"]


def test_mixed_monotonicity_needs_the_cells():
    y, d, x, tau = I.margin_world(I.MarginWorldConfig(n=40000, scenario="mixed", seed=2))
    r = I.margin_bounds(y, d, x, draws=10).table.set_index("estimand")
    assert r.loc["conditional", "low"] - 0.02 <= tau <= r.loc["conditional", "high"] + 0.02
    # pooled, the switchers in and out offset, so the pooled trimming share is too small and the
    # bounds too narrow to be guaranteed (they hold the truth by luck, if at all)
    width = r["high"] - r["low"]
    assert width["unconditional"] < 0.7 * width["conditional"]


def test_naive_is_unbiased_without_selection_of_switchers():
    y, d, x, tau = I.margin_world(I.MarginWorldConfig(n=40000, switcher_shift=0.0, extensive_effect=0.0, seed=4))
    assert I.margin_bounds(y, d, draws=5).naive == pytest.approx(tau, abs=0.05)


def test_errors():
    with pytest.raises(LocalizedError):
        I.margin_bounds(np.array([-1.0, 1, 2, 3]), np.array([0, 1, 0, 1]))
    with pytest.raises(LocalizedError):
        I.margin_world(I.MarginWorldConfig(scenario="other"))
    with pytest.raises(LocalizedError):
        I.margin_bounds(np.array([0.0, 1, 0, 1, 2, 3]), np.array([0, 1, 0, 1, 1, 0]), x=np.array([0, 0, 1, 1, 1, 1]))


def test_locales_and_references():
    en, fr = (json.loads((LOCALES / f"{lang}.json").read_text(encoding="utf-8")) for lang in ("en", "fr"))
    keys = [k for k in en if k.startswith(("imarg.", "err.imarg"))]
    assert len(keys) > 30 and all(k in fr for k in keys)
    assert "PENDING" not in en["imarg.validation"] and "PENDING" not in fr["imarg.validation"]
    assert all(k in REFERENCES for k in METHOD_REFERENCES["intensive_margin"])


def test_section_on_the_rct_page():
    from test_methods_page_tools import _app_with_result
    at = _app_with_result("rct")
    assert not at.exception, [e.message for e in at.exception]
    assert any("intensive margins" in e.label for e in at.expander)
