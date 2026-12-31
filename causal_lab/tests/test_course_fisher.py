"""Fisher's exact test of the sharp null for the RCT (course lecture 5,
"Design-Based Causal Inference", slides 26-29).

Expected values come from the lecture's own exercise and from an independent
implementation: on the slide-29 data (treated 10, 12; control 5, 7) the six
assignments give differences 5, 2, 0, 0, -2, -5, so the one-sided p-value is
1/6 and the two-sided 2/6; on larger samples the p-values must equal those of
scipy.stats.permutation_test, which enumerates the same assignments.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from causal_lab.estimators.rct import FISHER_DRAWS, estimate_rct, fisher_exact_test


def test_the_lecture_exercise():
    r = fisher_exact_test([10, 12, 5, 7], [1, 1, 0, 0])
    assert r["exact"] and r["n_assignments"] == 6
    assert r["means"]["statistic"] == 5.0
    assert r["means"]["p_one_sided"] == pytest.approx(1 / 6)
    assert r["means"]["p_value"] == pytest.approx(2 / 6)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_exact_p_values_equal_scipy_permutation_test(seed):
    rng = np.random.default_rng(seed)
    y = rng.normal(size=14) + np.r_[np.full(7, 0.8), np.zeros(7)]
    d = np.r_[np.ones(7, int), np.zeros(7, int)]
    mine = fisher_exact_test(y, d)
    assert mine["exact"]
    for name, values in (("means", y), ("ranks", stats.rankdata(y))):
        ref = stats.permutation_test((values[d == 1], values[d == 0]), lambda a, b, axis: a.mean(axis) - b.mean(axis),
                                     permutation_type="independent", alternative="two-sided", n_resamples=np.inf,
                                     vectorized=True)
        assert mine[name]["p_value"] == pytest.approx(ref.pvalue, abs=1e-12), name
        greater = stats.permutation_test((values[d == 1], values[d == 0]), lambda a, b, axis: a.mean(axis) - b.mean(axis),
                                         permutation_type="independent", alternative="greater", n_resamples=np.inf,
                                         vectorized=True)
        if mine[name]["statistic"] >= 0:
            assert mine[name]["p_one_sided"] == pytest.approx(greater.pvalue, abs=1e-12), name


def test_large_samples_use_random_assignments_and_keep_the_size():
    # Under the sharp null the test must reject about 5% of the time.
    rejections = []
    for seed in range(200):
        rng = np.random.default_rng(100 + seed)
        y, d = rng.normal(size=60), rng.permutation(np.r_[np.ones(30, int), np.zeros(30, int)])
        r = fisher_exact_test(y, d)
        assert not r["exact"] and r["draws"] == FISHER_DRAWS
        rejections.append(r["means"]["p_value"] <= 0.05)
    assert abs(np.mean(rejections) - 0.05) < 3 * np.sqrt(0.05 * 0.95 / 200)


def test_ranks_resist_an_outlier_that_hides_the_effect():
    y = np.r_[np.arange(10.0) + 5, np.arange(10.0)]
    d = np.r_[np.ones(10, int), np.zeros(10, int)]
    y[10] = 500.0                                   # one control outlier
    r = fisher_exact_test(y, d)
    assert r["ranks"]["p_value"] < 0.05 < r["means"]["p_value"]


def test_rct_result_carries_the_test():
    df = pd.DataFrame({"Y": [10, 12, 5, 7], "D": [1, 1, 0, 0]})
    r = estimate_rct(df)
    assert r.details["fisher"]["means"]["p_one_sided"] == pytest.approx(1 / 6)
    assert "6" in r.summary_text
