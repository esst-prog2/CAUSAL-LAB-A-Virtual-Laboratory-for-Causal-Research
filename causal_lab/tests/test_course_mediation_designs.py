"""Experimental designs for causal mechanisms (course lecture 20): estimators/mediation_designs.py."""
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from causal_lab.estimators import mediation_designs as M
from causal_lab.utils.i18n import LocalizedError
from causal_lab.utils.references import METHOD_REFERENCES, REFERENCES

LOCALES = Path(__file__).resolve().parents[1] / "locales"
BIG = M.MediationDesignConfig(n=400_000, seed=1)


def test_true_acme_by_hand():
    cfg = M.MediationDesignConfig(complier_share=0.4, defier_share=0.1, effect_m=1.0, complier_extra=0.5,
                                  interaction=0.2)
    a1, a0 = M.true_acme(cfg)
    assert a1 == pytest.approx(0.4 * (1.2 + 0.5) - 0.1 * 1.2)
    assert a0 == pytest.approx(0.4 * 1.5 - 0.1 * 1.0)


def test_total_effect_is_acme1_plus_direct_effect_at_m0():
    cfg = replace(BIG, defier_share=0.1, interaction=0.7, complier_extra=0.4)
    m0, m1, comp, a = M._units(cfg, cfg.n, np.random.default_rng(0))
    rng = np.random.default_rng(1)
    noise_free = replace(cfg, noise=0.0)
    y11 = M._y(noise_free, a, comp, np.ones(cfg.n, int), m1, rng)
    y00 = M._y(noise_free, a, comp, np.zeros(cfg.n, int), m0, rng)
    assert np.mean(y11 - y00) == pytest.approx(M.run_designs(cfg).total_effect, abs=0.01)


def test_all_designs_recover_the_acme_in_the_simple_world():
    t = M.run_designs(BIG).table
    assert np.allclose(t["estimate"], t["truth"], atol=0.02)


def test_two_experiments_fail_with_heterogeneous_mediator_effects():
    t = M.run_designs(replace(BIG, complier_extra=1.0, defier_share=0.15)).table.set_index(["design", "target"])
    assert t.loc[("two_experiments", "acme0"), "estimate"] == pytest.approx(0.25 * 1.4, abs=0.02)
    assert t.loc[("two_experiments", "acme0"), "truth"] == pytest.approx(0.65)
    for target in ("acme1", "acme0"):
        assert t.loc[("crossover", target), "estimate"] == pytest.approx(0.65, abs=0.02)
        assert t.loc[("parallel", target), "estimate"] == pytest.approx(0.65, abs=0.03)


def test_parallel_needs_no_interaction_and_crossover_no_carryover():
    t = M.run_designs(replace(BIG, interaction=1.0)).table.set_index(["design", "target"])
    # ATE - ACDE = ACME(1) + b_tm (Pr(always) + Pr(defier) - 1/2) = 0.8 - 0.3
    assert t.loc[("parallel", "acme1"), "estimate"] == pytest.approx(0.5, abs=0.03)
    assert t.loc[("crossover", "acme1"), "estimate"] == pytest.approx(0.8, abs=0.02)
    c = M.run_designs(replace(BIG, carryover=0.5)).table.set_index(["design", "target"])
    assert c.loc[("crossover", "acme0"), "estimate"] == pytest.approx(0.4 + 0.5, abs=0.02)
    assert c.loc[("crossover", "acme1"), "estimate"] == pytest.approx(0.4, abs=0.02)


def test_study_coverage():
    s = M.design_study(M.MediationDesignConfig(), reps=150).set_index(["design", "target"])
    assert (s["coverage"] > 0.88).all()


def test_errors():
    with pytest.raises(LocalizedError):
        M.run_designs(M.MediationDesignConfig(complier_share=0.7, always_share=0.5))


def test_locales_and_references():
    en, fr = (json.loads((LOCALES / f"{lang}.json").read_text(encoding="utf-8")) for lang in ("en", "fr"))
    keys = [k for k in en if k.startswith(("mdes.", "err.mdes"))]
    assert len(keys) > 20 and all(k in fr for k in keys)
    assert "PENDING" not in en["mdes.validation"] and "PENDING" not in fr["mdes.validation"]
    assert all(k in REFERENCES for k in METHOD_REFERENCES["mediation_designs"])


def test_section_on_the_rct_page():
    from test_methods_page_tools import _app_with_result
    at = _app_with_result("rct")
    assert not at.exception, [e.message for e in at.exception]
    assert any("Parallel and crossover" in e.label for e in at.expander)
