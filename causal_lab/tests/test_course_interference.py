"""Interference (course lecture 21).

No R package for these estimators is installed (interference, inferference).
The checks are exact: on a small network every assignment of the design is
enumerated, so the exposure probabilities are exact, the Horvitz-Thompson
estimator must be unbiased to rounding and Aronow & Samii's variance
estimator must be conservative in expectation. The two-stage estimators are
checked by hand; coverage studies are in docs/reviews/course-coverage.md.
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from causal_lab.estimators.interference import (
    exposure,
    exposure_probabilities,
    network_experiment,
    two_stage,
)
from causal_lab.simulation_engine.method_worlds import (
    NetworkWorldConfig,
    TwoStageWorldConfig,
    network_world,
    two_stage_world,
)
from causal_lab.utils.i18n import LocalizedError


def _exact_design(adjacency, m):
    n = adjacency.shape[0]
    assignments = []
    for treated in itertools.combinations(range(n), m):
        z = np.zeros(n)
        z[list(treated)] = 1
        assignments.append(z)
    z = np.array(assignments)
    labels = exposure(z, adjacency)
    ind = np.stack([(labels == k).astype(float) for k in range(4)])
    pi = ind.mean(axis=1)
    joint = np.stack([np.stack([ind[a].T @ ind[b] / len(z) for b in range(4)]) for a in range(4)])
    return z, labels, pi, joint


def test_the_lecture_exercise_three_units_on_a_line():
    adjacency = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], float)
    _, _, pi, _ = _exact_design(adjacency, 1)
    # Unit 1 (index 0): treated 1/3 (d10), neighbour 2 treated 1/3 (d01), unit 3 treated 1/3 (d00).
    assert pi[:, 0] == pytest.approx([0, 1 / 3, 1 / 3, 1 / 3])
    # Unit 2: treated 1/3 (d10), otherwise a neighbour is always treated (d01 2/3).
    assert pi[:, 1] == pytest.approx([0, 1 / 3, 2 / 3, 0])
    simulated, _ = exposure_probabilities(adjacency, 1, draws=20000)
    assert simulated == pytest.approx(pi, abs=0.02)


def test_horvitz_thompson_is_unbiased_and_its_variance_conservative():
    rng = np.random.default_rng(4)
    n, m = 9, 4
    adjacency = np.zeros((n, n))
    for i in range(n - 1):                      # a line plus two chords
        adjacency[i, i + 1] = adjacency[i + 1, i] = 1
    adjacency[0, 4] = adjacency[4, 0] = adjacency[2, 7] = adjacency[7, 2] = 1
    z, labels, pi, joint = _exact_design(adjacency, m)
    potential = rng.normal(size=(4, n)) + np.array([[2.0], [1.0], [0.5], [0.0]])
    estimates, variances = {}, {}
    for zz, lab in zip(z, labels):
        y = potential[lab, np.arange(n)]
        table = network_experiment(y, zz, adjacency, pi, joint).table
        for row in table[table.estimator == "horvitz_thompson"].itertuples():
            estimates.setdefault(row.effect, []).append(row.estimate)
            variances.setdefault(row.effect, []).append(row.se ** 2)
    for name, k in (("direct", 1), ("spillover", 2), ("total", 0)):
        keep = (pi[k] > 0) & (pi[3] > 0)
        truth = (potential[k, keep] - potential[3, keep]).mean()
        assert np.mean(estimates[name]) == pytest.approx(truth, abs=1e-12), name
        assert np.mean(variances[name]) >= np.var(estimates[name]) - 1e-12, name


def test_network_world_and_naive_contrast():
    y, z, adjacency, _ = network_world(NetworkWorldConfig(n=120, n_treated=40, radius=0.1))
    result = network_experiment(y, z, adjacency)
    assert set(result.table["effect"]) == {"direct", "spillover", "total"}
    assert result.counts["observed"].sum() == 120
    assert result.naive[0] == pytest.approx(y[z == 1].mean() - y[z == 0].mean())
    with pytest.raises(LocalizedError):
        network_world(NetworkWorldConfig(n=10, n_treated=10))


def test_two_stage_estimators_by_hand():
    df = pd.DataFrame({
        "group": [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3],
        "saturation": [0.25] * 8 + [0.75] * 8,
        "Z": [1, 0, 0, 0, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 1, 1],
        "Y": [5.0, 1, 2, 3, 2, 6, 4, 0, 7, 8, 9, 4, 6, 3, 8, 7],
    })
    out = two_stage(df).set_index("effect")
    # Group means of the untreated: g0 2, g1 2, g2 4, g3 3; of the treated: g0 5, g1 6, g2 8, g3 7.
    assert out.loc["direct_low", "estimate"] == pytest.approx(((5 - 2) + (6 - 2)) / 2)
    assert out.loc["direct_high", "estimate"] == pytest.approx(((8 - 4) + (7 - 3)) / 2)
    assert out.loc["indirect", "estimate"] == pytest.approx((4 + 3) / 2 - (2 + 2) / 2)
    assert out.loc["total", "estimate"] == pytest.approx((8 + 7) / 2 - (2 + 2) / 2)
    assert out.loc["overall", "estimate"] == pytest.approx((7 + 6) / 2 - (2.75 + 3) / 2)
    with pytest.raises(LocalizedError):
        two_stage(df.assign(saturation=0.5))


def test_two_stage_world_truths_are_recovered_on_average():
    errors = {k: [] for k in ("direct_low", "direct_high", "indirect", "total", "overall")}
    for seed in range(300):
        df, truth = two_stage_world(TwoStageWorldConfig(seed=seed))
        for row in two_stage(df).itertuples():
            errors[row.effect].append(row.estimate - truth[row.effect])
    for name, e in errors.items():
        assert abs(np.mean(e)) < 3 * np.std(e) / np.sqrt(len(e)), name


def test_interference_section_on_the_rct_page():
    from test_methods_page_tools import _app_with_result
    at = _app_with_result("rct")
    assert any("Interference" in e.label for e in at.expander)
    assert any("Aronow" in c.value for c in at.caption)
