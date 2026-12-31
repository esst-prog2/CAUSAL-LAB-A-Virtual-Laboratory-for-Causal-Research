"""Design-based inference under simple random and cluster sampling (course lectures 3-4): estimators/sampling_design.py."""
import json
from pathlib import Path

import numpy as np
import pytest

from causal_lab.estimators import sampling_design as S
from causal_lab.utils.i18n import LocalizedError
from causal_lab.utils.references import METHOD_REFERENCES, REFERENCES

LOCALES = Path(__file__).resolve().parents[1] / "locales"


def test_lecture_toy_example():
    e = S.enumerate_cluster_samples(S.TOY, 2)
    assert e["mu"] == pytest.approx(69 / 7)
    assert sorted(e["ratio_values"]) == pytest.approx([2.25, 12.4, 13.4])
    assert e["ratio_mean"] == pytest.approx(9.35)
    assert e["ht_mean"] == pytest.approx(e["mu"])                  # Horvitz-Thompson is unbiased
    assert e["ht_var"] > e["ratio_var"]


def test_design_effect_is_exact():
    y, _ = S.population(S.PopulationConfig(clusters=30, mean_size=5, rho=0.3, seed=1))
    ev = S.exact_variances(y.reshape(30, 5), 6)
    assert ev["ratio"] == pytest.approx(ev["deff"], rel=1e-12)


def test_cluster_variance_by_full_enumeration():
    rng = np.random.default_rng(3)
    y = rng.standard_normal((7, 3)) + rng.standard_normal((7, 1))
    e = S.enumerate_cluster_samples(list(y), 3)
    assert e["ratio_var"] == pytest.approx(S.exact_variances(y, 3)["v_cluster"], rel=1e-12)
    assert e["ratio_bias"] == pytest.approx(0, abs=1e-12)            # equal sizes: no ratio bias


def test_srswor_and_srswr_formulas():
    rng = np.random.default_rng(4)
    pop = rng.standard_normal(40)
    big_n = 8
    wor = [pop[rng.choice(40, big_n, replace=False)].mean() for _ in range(100_000)]
    wr = [pop[rng.integers(0, 40, big_n)].mean() for _ in range(100_000)]
    assert np.var(wor) == pytest.approx((1 - big_n / 40) * pop.var(ddof=1) / big_n, rel=0.03)
    assert np.var(wr) == pytest.approx(pop.var() / big_n, rel=0.03)


def test_allocation_and_kish():
    t = S.allocation_table(0.1, cost_cluster=10)
    best = t.loc[t["variance"].idxmin(), "cluster_size"]
    assert best == 10 and S.kish_optimal_size(0.1, 10, 1) == pytest.approx(np.sqrt(90))
    assert (S.allocation_table(0.0)["variance"].diff().dropna() < 0).all()   # rho = 0: bigger clusters always help


def test_analyse_sample_intervals():
    y, codes = S.population(S.PopulationConfig(seed=2))
    keep = np.isin(codes, np.arange(15))
    r = S.analyse_sample(y[keep], codes[keep], 200, len(y), draws=199).table.set_index("method")
    assert set(r.index) == set(S.METHODS)
    assert r.loc["cluster_t", "ci_high"] - r.loc["cluster_t", "ci_low"] > r.loc["cluster_normal", "ci_high"] - \
        r.loc["cluster_normal", "ci_low"]
    assert r.loc["naive", "se"] < r.loc["cluster_normal", "se"]           # positive ICC
    assert (r["ci_low"] < r["estimate"]).all() and (r["estimate"] < r["ci_high"]).all()


def test_study_cluster_inference_beats_naive():
    s = S.sampling_study(S.PopulationConfig(), 30, reps=150, draws=99).set_index("method")
    assert s.loc["naive", "coverage"] < 0.85
    assert s.loc["cluster_t", "coverage"] > 0.9


def test_ratio_bias_with_size_linked_means():
    s = S.sampling_study(S.PopulationConfig(unequal=True, size_mean_link=0.8), 10, reps=150, draws=49)
    assert abs(s.attrs["ht_bias"]) < abs(s.attrs["ratio_bias"])


def test_errors():
    with pytest.raises(LocalizedError):
        S.enumerate_cluster_samples(S.TOY, 4)
    with pytest.raises(LocalizedError):
        S.population(S.PopulationConfig(rho=1.0))


def test_locales_and_references():
    en, fr = (json.loads((LOCALES / f"{lang}.json").read_text(encoding="utf-8")) for lang in ("en", "fr"))
    keys = [k for k in en if k.startswith(("samp.", "err.samp"))]
    assert len(keys) > 30 and all(k in fr for k in keys)
    assert "PENDING" not in en["samp.validation"] and "PENDING" not in fr["samp.validation"]
    assert all(k in REFERENCES for k in METHOD_REFERENCES["sampling_design"])


def test_section_on_the_rct_page():
    from test_methods_page_tools import _app_with_result
    at = _app_with_result("rct")
    assert not at.exception, [e.message for e in at.exception]
    assert any("cluster sampling" in e.label for e in at.expander)
