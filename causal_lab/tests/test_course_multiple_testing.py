"""Multiple outcomes and multiple comparisons (course lecture 22).

Expected values come from the lecture's worked examples (slides 32-34: raw
p-values 0.025, 0.40, 0.0001, 0.10, 0.005 for Y1-Y5), from statsmodels'
multipletests (an independent implementation), and from the definition of
the family-wise error rate: under the global null, Romano-Wolf rejects any
hypothesis at most 5% of the time.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pytest
from statsmodels.stats.multitest import multipletests

from causal_lab.estimators.multiple_testing import adjust, romano_wolf
from causal_lab.estimators.registry import run_method, virtual_options
from causal_lab.simulation_engine.method_worlds import RCTWorldConfig, rct_world

LECTURE_P = np.array([0.025, 0.40, 0.0001, 0.10, 0.005])


def test_the_lecture_examples():
    assert adjust(LECTURE_P, "holm") == pytest.approx([0.075, 0.40, 0.0005, 0.20, 0.020])
    assert adjust(LECTURE_P, "bh") == pytest.approx([0.0416667, 0.40, 0.0005, 0.125, 0.0125], abs=1e-6)
    assert list(adjust(LECTURE_P, "bh") <= 0.05) == [True, False, True, False, True]          # BH rejects three
    assert list(adjust(LECTURE_P, "holm") <= 0.05) == [False, False, True, False, True]       # Holm two


@pytest.mark.parametrize("ours, theirs", [("bonferroni", "bonferroni"), ("holm", "holm"), ("bh", "fdr_bh"),
                                          ("by", "fdr_by")])
def test_equal_to_statsmodels(ours, theirs):
    p = np.random.default_rng(1).uniform(size=12) ** 3
    assert adjust(p, ours) == pytest.approx(multipletests(p, method=theirs)[1], abs=1e-12)


def test_romano_wolf_controls_the_family_wise_error_rate():
    rng = np.random.default_rng(2)
    any_rejection = []
    for _ in range(200):
        shared = rng.normal(size=(120, 1))
        y = 0.7 * shared + rng.normal(size=(120, 5))                     # five correlated outcomes, no effect
        d = rng.permutation(np.repeat([0, 1], 60))
        any_rejection.append(np.any(romano_wolf(y, d, draws=199, seed=int(rng.integers(1e6))) <= 0.05))
    assert np.mean(any_rejection) <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / 200)


def test_romano_wolf_is_monotone_in_the_statistic():
    rng = np.random.default_rng(3)
    d = np.repeat([0, 1], 50)
    y = rng.normal(size=(100, 4)) + d[:, None] * np.array([0.0, 0.3, 0.6, 1.0])
    p = romano_wolf(y, d, draws=199)
    assert np.all(np.diff(p[np.argsort(-np.abs(y[d == 1].mean(0) - y[d == 0].mean(0)))]) >= 0)


def test_the_rct_page_tests_the_family():
    df, truth = rct_world(RCTWorldConfig(n=300, ate=0.6, other_outcomes=5, seed=3))
    family = run_method("rct", df, dict(truth["roles"]), virtual_options("rct", truth)).details["multiple_testing"]
    assert [r["outcome"] for r in family] == ["Y", "Y2", "Y3", "Y4", "Y5", "Y6"]
    for r in family:
        assert r["p_raw"] <= r["p_holm"] <= r["p_bonferroni"] and r["p_bh"] <= r["p_by"]
