"""RD with a discrete running variable (course lecture 17): estimators/rd_discrete.py."""
import json
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from causal_lab.estimators import rd_discrete as R
from causal_lab.estimators.rdd import rd_fit
from causal_lab.utils.i18n import LocalizedError

LOCALES = Path(__file__).resolve().parents[1] / "locales"


def _world(**kw):
    df, truth = R.discrete_rd_world(R.DiscreteRDWorldConfig(**kw))
    return df["X"].to_numpy(), df["Y"].to_numpy(), truth


@pytest.mark.parametrize("h", [0.3, 0.6, 0.95])
def test_estimate_and_ehw_se_equal_the_rd_page(h):
    x, y, _ = _world(n=1500, points=20, seed=3)
    fit = rd_fit(x, y, 0.0, h)
    w, _ = R.weights(x, 0.0, h)
    assert float(w @ y) == pytest.approx(fit["estimate"], abs=1e-10)
    assert R.ehw_se(x, y, 0.0, h) == pytest.approx(fit["se"], rel=1e-10)


def test_weights_reproduce_lines_on_each_side():
    x, _, _ = _world(n=800, points=8, seed=1)
    w, above = R.weights(x, 0.0, 0.7)
    assert w[above].sum() == pytest.approx(1) and w[~above].sum() == pytest.approx(-1)
    assert (w[above] * x[above]).sum() == pytest.approx(0, abs=1e-12)
    assert (w[~above] * x[~above]).sum() == pytest.approx(0, abs=1e-12)


def _least_favourable_bias(s, w):
    """sum_i w_i r(s_i) with r'' = sign(g), computed on a fine grid (one side, s >= 0)."""
    t = np.linspace(0, s.max(), 40001)
    dt = t[1] - t[0]
    g = np.array([np.sum(w * np.clip(s - u, 0, None)) for u in t])
    sign = np.sign(g)
    return sum(wi * np.sum((si - t[t < si]) * sign[t < si]) * dt for si, wi in zip(s, w))


def test_worst_bias_is_attained_and_below_the_simple_bound():
    x, _, _ = _world(n=1000, points=6, seed=5)
    h = 0.9
    w, above = R.weights(x, 0.0, h)
    exact = R.worst_bias(x, 0.0, h, 1.0)
    attained = 0.0
    for side, sign in ((above, 1), (~above, -1)):
        pts, inv = np.unique(sign * x[side], return_inverse=True)
        attained += _least_favourable_bias(pts, np.bincount(inv, w[side]))
    assert exact == pytest.approx(attained, rel=1e-4)
    assert exact <= 0.5 * np.sum(np.abs(w) * x ** 2) + 1e-12
    assert R.worst_bias(x, 0.0, h, 3.0) == pytest.approx(3 * exact)
    assert R.worst_bias(x, 0.0, h, 0.0) == 0.0


def test_true_quadratic_bias_lies_within_the_bound():
    x, _, _ = _world(n=1000, points=10, seed=2)
    h, c = 0.8, 4.0
    w, _ = R.weights(x, 0.0, h)
    actual = float(w @ (c * x ** 2 / 2))                  # bias of the estimate when f'' = c on both sides
    assert abs(actual) <= R.worst_bias(x, 0.0, h, c) + 1e-12


@pytest.mark.parametrize("b", [0.0, 0.5, 1.0, 3.0])
def test_critical_value_covers_with_the_bias(b):
    cv = R.critical_value(b)
    assert stats.norm.cdf(cv - b) - stats.norm.cdf(-cv - b) == pytest.approx(0.95, abs=1e-8)
    if b == 0:
        assert cv == pytest.approx(1.959964, abs=1e-5)


def test_rule_of_thumb_recovers_a_noiseless_curvature():
    x = np.repeat(np.linspace(-1, 0.95, 40), 5)
    y = 0.3 * x + 2.5 * x ** 2 / 2 + 1.0 * (x >= 0)
    assert R.rule_of_thumb_m(x, y, 0.0) == pytest.approx(2.5, rel=1e-6)


def test_clustered_variance_vanishes_on_a_side_with_two_values():
    """With two values the line runs through both cell means: the clustered SE ignores that side's noise."""
    x, y, _ = _world(n=2000, points=5, seed=7)
    h = 0.5                                              # -0.4, -0.2 below; 0, 0.2, 0.4 above
    w, above = R.weights(x, 0.0, h)
    e = R._residuals(x, y, h, above)
    left = (~above) & (w != 0)
    sums = [np.sum((w * e)[left & (x == v)]) for v in np.unique(x[left])]
    assert len(sums) == 2 and np.allclose(sums, 0, atol=1e-10)
    se_cl, clusters = R.cluster_se(x, y, 0.0, h)
    assert clusters == 5 and se_cl < R.ehw_se(x, y, 0.0, h)


def test_local_randomization_window_and_inference():
    x, y, truth = _world(n=3000, points=10, effect=2.0, slope=0.0, curvature=0.0, noise=1.0, seed=11)
    lr = R.local_randomization(x, y, 0.0, k=1, permutations=999)
    assert lr["window"] == pytest.approx((-0.1, 0.0))
    assert lr["ci"][0] < lr["estimate"] < lr["ci"][1]
    assert lr["ci"][0] < 2.0 < lr["ci"][1]
    assert lr["p_value"] == pytest.approx(1 / 1000)
    assert lr["ci"][1] - lr["ci"][0] == pytest.approx(2 * 1.96 * lr["se"], rel=0.2)


def test_local_randomization_bias_is_the_slope_inside_the_window():
    biases = []
    for seed in range(40):
        x, y, truth = _world(n=2000, points=10, effect=0.5, slope=1.0, curvature=0.0, seed=seed)
        biases.append(R.local_randomization(x, y, 0.0, permutations=99)["estimate"] - 0.5)
    assert truth["window_bias"] == pytest.approx(0.1)
    assert np.mean(biases) == pytest.approx(0.1, abs=0.04)


def test_full_table():
    x, y, truth = _world(n=2000, points=10, seed=4)
    r = R.discrete_rd(x, y, 0.0, 0.6, permutations=199)
    t = r.table
    assert list(t["inference"]) == ["ehw", "cluster", "honest", "honest", "honest", "local_randomization"]
    honest = t[t["inference"] == "honest"]
    assert list(honest["m"]) == pytest.approx([0.5 * r.m, r.m, 2 * r.m])
    assert (np.diff(honest["ci_high"] - honest["ci_low"]) > 0).all()
    assert (honest["ci_high"] - honest["ci_low"] >= t.loc[0, "ci_high"] - t.loc[0, "ci_low"] - 1e-12).all()
    assert (r.points_left, r.points_right) == (5, 6)
    assert r.m_rule == "rule_of_thumb"
    assert R.discrete_rd(x, y, 0.0, 0.6, m=2.0, permutations=99).m_rule == "user"


def test_errors():
    x, y, _ = _world(n=500, points=10, seed=1)
    with pytest.raises(LocalizedError) as exc:
        R.discrete_rd(x, y, 0.0, 0.15)                   # one value on each side
    assert exc.value.msg.key == "err.rdd_discrete_points"
    with pytest.raises(LocalizedError):
        R.discrete_rd(x, y, 0.0, -1.0)
    with pytest.raises(LocalizedError) as exc:
        R.local_randomization(x, y, 0.0, k=50)
    assert exc.value.msg.key == "err.rdd_discrete_window"
    with pytest.raises(LocalizedError) as exc:
        R.rule_of_thumb_m(np.array([-1.0, -0.5, 0, 0.5] * 10), np.zeros(40), 0.0)
    assert exc.value.msg.key == "err.rdd_discrete_rot"


def test_locale_keys_in_both_languages():
    en, fr = (json.loads((LOCALES / f"{lang}.json").read_text(encoding="utf-8")) for lang in ("en", "fr"))
    keys = [k for k in en if k.startswith(("rdd_d.", "err.rdd_discrete"))]
    assert len(keys) > 30 and all(k in fr for k in keys)


def test_section_on_the_rd_page():
    from test_methods_page_tools import _app_with_result
    at = _app_with_result("rdd")
    assert any("Discrete running variable" in e.label for e in at.expander)
    assert any("Kolesár" in c.value for c in at.caption)
