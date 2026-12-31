"""Overlap weights, entropy balancing and coarsened exact matching (course
lecture 7, "Matching and Weighting").

Expected values: the exact balance each weighting guarantees (overlap weights
with a logit propensity, Li, Morgan & Zaslavsky 2018; entropy balancing by
construction, Hainmueller 2012), the minimum-divergence property of the
entropy weights checked against a general-purpose optimizer, the exact
matching formula of slide 8 computed by hand, and R MatchIt 4.8.1 (method =
"cem", estimand = "ATT", default Sturges cutpoints) on three simulated worlds.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import optimize

from causal_lab.estimators.matching import estimate_matching
from causal_lab.estimators.weighting import ato, cem_att, coarsen, entropy_weights, overlap_weights, sturges_bins
from causal_lab.simulation_engine.method_worlds import MatchingWorldConfig, matching_world

COVS = ["X1", "X2", "X3"]


def _world(seed=42, **kw):
    df, truth = matching_world(MatchingWorldConfig(seed=seed, **kw))
    return df, truth, df.Y.to_numpy(), df.D.to_numpy(), df[COVS].to_numpy()


def test_overlap_weights_balance_logit_covariates_exactly():
    _, _, y, d, x = _world()
    design = sm.add_constant(x)
    ps = sm.Logit(d, design).fit(disp=0).predict(design)
    w = overlap_weights(d, ps)
    gap = np.average(x[d == 1], axis=0, weights=w[d == 1]) - np.average(x[d == 0], axis=0, weights=w[d == 0])
    assert np.abs(gap).max() < 1e-8


def test_ato_by_hand_and_constant_effect():
    y, d = np.array([3.0, 5, 1, 2]), np.array([1, 1, 0, 0])
    ps = np.array([0.5, 0.8, 0.2, 0.5])
    # treated weights 0.5, 0.2; control weights 0.2, 0.5
    expected = (0.5 * 3 + 0.2 * 5) / 0.7 - (0.2 * 1 + 0.5 * 2) / 0.7
    assert ato(y, d, ps) == pytest.approx(expected)
    _, truth, *_ = _world(effect_heterogeneity=0.0)
    assert truth["true_ato"] == pytest.approx(truth["true_effect"]) == pytest.approx(truth["true_ate"])


def test_entropy_weights_balance_and_minimise_divergence():
    rng = np.random.default_rng(3)
    xc = rng.normal(size=(40, 2))
    target = np.array([0.3, -0.2])
    w = entropy_weights(xc, target)
    assert w.sum() == pytest.approx(1.0) and (w > 0).all()
    assert np.abs(w @ xc - target).max() < 1e-9
    kl = lambda v: np.sum(v * np.log(v * len(v)))
    cons = [{"type": "eq", "fun": lambda v: v @ xc - target}, {"type": "eq", "fun": lambda v: v.sum() - 1}]
    ref = optimize.minimize(kl, np.full(40, 1 / 40), constraints=cons, bounds=[(1e-12, 1)] * 40,
                            method="SLSQP", options=dict(ftol=1e-14, maxiter=500))
    assert kl(w) <= kl(ref.x) + 1e-8
    assert np.abs(w - ref.x).max() < 1e-4


def test_entropy_weights_infeasible_target():
    xc = np.array([[0.0], [1.0], [2.0]])
    assert entropy_weights(xc, np.array([5.0])) is None


def test_cem_is_exact_matching_on_discrete_covariates():
    # Slide 8: with discrete X the estimator is sum_x P(X = x | D = 1) (mean Y1 - mean Y0 in x).
    x = np.array([[0], [0], [0], [1], [1], [1], [1], [2], [2]], dtype=float)
    d = np.array([1, 0, 0, 1, 1, 0, 0, 0, 0])
    y = np.array([5.0, 1, 3, 7, 9, 4, 6, 0, 0])
    r = cem_att(y, d, x)
    assert r["estimate"] == pytest.approx(1 / 3 * (5 - 2) + 2 / 3 * (8 - 5))
    assert r["n_treated_kept"] == 3 and r["n_treated_dropped"] == 0 and r["n_strata"] == 2
    # stratum 0 has one treated unit: its variance is the treated pooled
    # within-stratum variance, here that of stratum 1 (7, 9: 2).
    var = (1 / 3) ** 2 * (2 / 1 + 2 / 2) + (2 / 3) ** 2 * (2 / 2 + 2 / 2)
    assert r["se"] == pytest.approx(np.sqrt(var))
    assert r["n_singleton_strata"] == 1


def test_cem_drops_treated_without_controls():
    x = np.array([[0], [0], [1], [1]], dtype=float)
    d = np.array([1, 0, 1, 1])
    r = cem_att(np.array([2.0, 1, 5, 6]), d, x)
    assert r["n_treated_dropped"] == 2 and r["estimate"] == pytest.approx(1.0)


def test_sturges_coarsening():
    assert sturges_bins(1000) == 11
    x = np.column_stack([np.linspace(0, 1, 1000), np.tile([0, 1], 500)])
    labels = coarsen(x)
    assert len(np.unique(labels)) == 22          # 11 bins x 2 values


@pytest.mark.parametrize("seed, estimate, treated, controls, strata", [
    (42, 1.005740945861, 271, 352, 131),
    (1, 1.039869382039, 285, 380, 126),
    (2, 0.914983521332, 298, 379, 120),
])
def test_cem_matches_r_matchit(seed, estimate, treated, controls, strata):
    _, _, y, d, x = _world(seed)
    r = cem_att(y, d, x)
    assert r["estimate"] == pytest.approx(estimate, abs=1e-10)
    assert (r["n_treated_kept"], r["n_control_kept"], r["n_strata"]) == (treated, controls, strata)


def test_matching_table_has_the_weighting_rows():
    df, truth, *_ = _world()
    res = estimate_matching(df, covariate_cols=COVS, n_bootstrap=60)
    rows = {r["estimator"].key: r for r in res.details["estimates"]}
    for key, estimand in (("est.overlap_weights", "ato"), ("est.entropy_balancing", "att"), ("est.cem", "att_cem")):
        assert rows[key]["estimand"] == estimand and rows[key]["se"] > 0
        assert rows[key]["ci_low"] < rows[key]["estimate"] < rows[key]["ci_high"]
    balance = res.details["balance"].set_index("covariate")
    assert balance["std_diff_overlap"].abs().max() < 1e-8
    assert balance["std_diff_entropy"].abs().max() < 1e-8
    assert balance["std_diff_cem"].abs().max() < balance["std_diff_before"].abs().max()
    assert res.details["cem"]["n_treated_kept"] + res.details["cem"]["n_treated_dropped"] == res.details["n_treated"]
    assert abs(rows["est.overlap_weights"]["estimate"] - truth["true_ato"]) < 4 * rows["est.overlap_weights"]["se"]
