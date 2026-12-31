"""Factorial designs and cluster-randomized matched pairs (course lectures 18-19): estimators/factorial.py."""
import json
from pathlib import Path

import numpy as np
import pytest
import statsmodels.api as sm

from causal_lab.estimators import factorial as F
from causal_lab.estimators.blocked import brs_se
from causal_lab.utils.i18n import LocalizedError
from causal_lab.utils.references import METHOD_REFERENCES, REFERENCES

LOCALES = Path(__file__).resolve().parents[1] / "locales"


def test_long_and_short_models():
    df = F.factorial_data(F.FactorialConfig(n=480, seed=3))
    est = F.factorial_estimates(df, 0.3).set_index("estimand")["estimate"]
    m = {c: df.query(f"a == {c[0]} and b == {c[1]}")["y"].mean() for c in F.CELLS}
    assert est["long_a"] == pytest.approx(m[1, 0] - m[0, 0], abs=1e-12)
    assert est["interaction"] == pytest.approx(m[1, 1] - m[0, 1] - m[1, 0] + m[0, 0], abs=1e-12)
    assert est["short_a"] == pytest.approx(((m[1, 0] - m[0, 0]) + (m[1, 1] - m[0, 1])) / 2, abs=1e-12)
    assert est["both"] == pytest.approx(m[1, 1] - m[0, 0], abs=1e-12)
    assert est["policy_a"] == pytest.approx(est["long_a"] + 0.3 * est["interaction"], abs=1e-12)
    fit = sm.OLS(df["y"], sm.add_constant(np.c_[df["a"], df["b"], df["a"] * df["b"]])).fit(cov_type="HC2")
    se = F.factorial_estimates(df).set_index("estimand")["se"]
    assert se["long_a"] == pytest.approx(fit.bse.iloc[1], rel=1e-10)
    assert se["interaction"] == pytest.approx(fit.bse.iloc[3], rel=1e-10)


def test_mde_ratios():
    m = F.design_mdes(F.FactorialConfig()).set_index("contrast")["mde"]
    assert m["interaction"] / m["main_effect"] == pytest.approx(2)
    assert m["simple_effect"] / m["main_effect"] == pytest.approx(np.sqrt(2))
    assert m["three_arm"] / m["main_effect"] == pytest.approx(np.sqrt(1.5))


def test_simulation_short_model_bias():
    sim = F.factorial_simulation(F.FactorialConfig(interaction=-0.4), reps=300).set_index("estimator")
    assert sim.loc["short_a", "bias"] == pytest.approx(-0.2, abs=0.02)
    assert sim.loc["short_a", "coverage"] < 0.4
    assert sim.loc["long_policy", "coverage"] > 0.9 and sim.loc["three_arm", "coverage"] > 0.9
    assert abs(sim.loc["long_policy", "bias"]) < 0.02


def test_cluster_estimate_and_variances():
    rng = np.random.default_rng(0)
    cfg = F.ClusterPairsConfig(clusters=20)
    size, y0, y1 = F.cluster_world(cfg, rng)
    order = np.argsort(size, kind="stable")
    pair = np.empty(20, int)
    pair[order] = np.arange(20) // 2
    d = np.zeros(20)
    d[order[::2]] = 1
    ybar = np.where(d == 1, y1, y0)
    est = F.cluster_pairs_estimates(size, ybar, d, pair).set_index("variance")
    units_y, units_d = np.repeat(ybar, size), np.repeat(d, size)
    assert est["estimate"].iloc[0] == pytest.approx(units_y[units_d == 1].mean() - units_y[units_d == 0].mean())
    theta = est["estimate"].iloc[0]
    mu1 = size[d == 1] @ ybar[d == 1] / size[d == 1].sum()
    mu0 = size[d == 0] @ ybar[d == 0] / size[d == 0].sum()
    delta = np.array([size[(pair == p) & (d == 1)][0] * (ybar[(pair == p) & (d == 1)][0] - mu1) / size[d == 1].mean()
                      - size[(pair == p) & (d == 0)][0] * (ybar[(pair == p) & (d == 0)][0] - mu0) / size[d == 0].mean()
                      for p in range(10)])
    assert delta.sum() == pytest.approx(0, abs=1e-10)
    assert est.loc["paired", "se"] == pytest.approx(np.sqrt((delta ** 2).sum() / 90))
    assert est.loc["pairs_of_pairs", "se"] == pytest.approx(brs_se(theta + delta))


def test_cluster_truth_and_simulation():
    cfg = F.ClusterPairsConfig()
    assert F.cluster_truth(cfg) == pytest.approx(0.3 + 0.2 * 0.8 ** 2, abs=0.005)
    sim = F.cluster_pairs_simulation(cfg, reps=200).set_index("design")
    assert sim.loc["matched_paired", "sd"] < sim.loc["unmatched_cluster_robust", "sd"]
    assert sim.loc["matched_cluster_robust", "coverage"] > 0.95


def test_errors():
    for kw in (dict(n=100), dict(sd=0), dict(status_quo_b=2)):
        with pytest.raises(LocalizedError) as exc:
            F.factorial_data(F.FactorialConfig(**kw))
        assert exc.value.msg.key == "err.fact_design"
    with pytest.raises(LocalizedError) as exc:
        F.design_mdes(F.FactorialConfig(power=1.0))
    assert exc.value.msg.key == "err.fact_levels"
    df = F.factorial_data(F.FactorialConfig())
    with pytest.raises(LocalizedError) as exc:
        F.factorial_estimates(df.assign(b=0))
    assert exc.value.msg.key == "err.fact_cells"
    with pytest.raises(LocalizedError) as exc:
        F.factorial_simulation(F.FactorialConfig(), reps=10)
    assert exc.value.msg.key == "err.fact_reps"
    with pytest.raises(LocalizedError) as exc:
        F.cluster_pairs_simulation(F.ClusterPairsConfig(clusters=10))
    assert exc.value.msg.key == "err.cpair_design"
    with pytest.raises(LocalizedError) as exc:
        F.cluster_pairs_estimates(np.full(4, 10), np.zeros(4), np.array([1, 1, 0, 0]), np.array([0, 0, 1, 1]))
    assert exc.value.msg.key == "err.cpair_pairs"


def test_locale_keys_and_references():
    en, fr = (json.loads((LOCALES / f"{lang}.json").read_text(encoding="utf-8")) for lang in ("en", "fr"))
    keys = [k for k in en if k.startswith(("fact.", "cpair.", "err.fact", "err.cpair"))]
    assert len(keys) > 70 and all(k in fr for k in keys)
    for m in ("factorial", "cluster_pairs"):
        assert all(item.split(":")[0] in REFERENCES for item in METHOD_REFERENCES[m])


def test_sections_on_the_rct_page():
    from test_methods_page_tools import _app_with_result
    at = _app_with_result("rct")
    assert not at.exception, [e.message for e in at.exception]
    labels = [e.label for e in at.expander]
    assert any("Factorial designs" in v for v in labels) and any("matched pairs" in v for v in labels)
    assert any("Muralidharan" in c.value for c in at.caption)
