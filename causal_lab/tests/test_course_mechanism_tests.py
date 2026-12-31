"""Testing full mediation (Kwon & Roth 2026; course lecture 20): estimators/mechanism_tests.py."""
import json
from pathlib import Path

import numpy as np
import pytest

from causal_lab.estimators import mechanism_tests as T
from causal_lab.utils.i18n import LocalizedError
from causal_lab.utils.references import METHOD_REFERENCES, REFERENCES

LOCALES = Path(__file__).resolve().parents[1] / "locales"


def test_bounds_by_hand():
    """Two treated never-takers with Y = 1 against none in control: Delta_0({1}) = 0.5 - 0."""
    d = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    m = np.array([0, 0, 1, 1, 0, 0, 1, 1])
    y = np.array([1, 1, 0, 1, 0, 0, 0, 1], float)
    r = T.mechanism_test(y, d, m, draws=19)
    assert r.shares == pytest.approx({"never_takers": 0.5, "compliers": 0.0, "always_takers": 0.5})
    assert r.sup_delta[0] == pytest.approx(0.5) and r.nu_never == pytest.approx(1.0)
    assert r.sup_delta[1] == pytest.approx(0.0) and r.nu_always == pytest.approx(0.0)   # same Y among M = 1
    y2 = np.array([1, 1, 1, 1, 0, 0, 0, 0], float)        # treated always-takers now all have Y = 1
    r2 = T.mechanism_test(y2, d, m, draws=19)
    assert r2.sup_delta[1] == pytest.approx(0.5) and r2.nu_always == pytest.approx(1.0)


def test_lower_bounds_hold_in_a_large_sample():
    y, d, m, truth = T.mechanism_world(T.MechanismWorldConfig(n=200_000, direct_never=0.5, direct_always=0.5))
    r = T.mechanism_test(y, d, m, draws=19)
    assert 0.1 < r.nu_never <= truth["nu_never"] + 0.01
    assert r.nu_always <= truth["nu_always"] + 0.01


def test_null_not_rejected_but_regression_direct_effect_is_biased():
    y, d, m, truth = T.mechanism_world(T.MechanismWorldConfig(n=50_000))
    assert truth == {"nu_never": 0.0, "nu_always": 0.0}
    r = T.mechanism_test(y, d, m, draws=99)
    assert r.kitagawa["p_value"] > 0.05 and r.nu_never < 0.01
    b, se = T.baron_kenny_direct(y, d, m)
    assert abs(b / se) > 3


def test_power_with_a_large_direct_effect():
    y, d, m, _ = T.mechanism_world(T.MechanismWorldConfig(n=4000, direct_never=0.6, seed=3))
    assert T.mechanism_test(y, d, m, draws=99).kitagawa["p_value"] < 0.05


def test_continuous_outcome_is_binned():
    rng = np.random.default_rng(0)
    d = rng.integers(0, 2, 3000)
    m = (rng.uniform(size=3000) < 0.3 + 0.3 * d).astype(int)
    y = rng.normal(size=3000) + m
    r = T.mechanism_test(y, d, m, draws=19)
    assert r.discretized and len(r.cells) == 2 * T.BINS


def test_errors():
    with pytest.raises(LocalizedError):
        T.mechanism_test(np.ones(4), np.array([0, 1, 0, 1]), np.array([0, 2, 0, 1]))
    with pytest.raises(LocalizedError):
        T.mechanism_test(np.ones(4), np.array([0, 1, 0, 1]), np.array([1, 0, 1, 0]))
    with pytest.raises(LocalizedError):
        T.mechanism_world(T.MechanismWorldConfig(always_share=0.6, never_share=0.5))


def test_locales_and_references():
    en, fr = (json.loads((LOCALES / f"{lang}.json").read_text(encoding="utf-8")) for lang in ("en", "fr"))
    keys = [k for k in en if k.startswith(("mech.", "err.mech"))]
    assert len(keys) > 25 and all(k in fr for k in keys)
    assert "PENDING" not in en["mech.validation"] and "PENDING" not in fr["mech.validation"]
    assert all(k in REFERENCES for k in METHOD_REFERENCES["mechanism_tests"])
    assert "Advance online publication" in REFERENCES["kwon_roth_2026"].full()


def test_section_on_the_rct_page():
    from test_methods_page_tools import _app_with_result
    at = _app_with_result("rct")
    assert not at.exception, [e.message for e in at.exception]
    assert any("Kwon & Roth" in e.label for e in at.expander)
