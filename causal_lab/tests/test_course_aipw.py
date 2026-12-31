"""Cross-fitted AIPW for the ATE (course lecture 8, "Double Machine Learning
for Treatment Effects", slides 13-18).

Expected values come from the score's algebra and from its double robustness,
the lecture's exercise: with the true propensity and wrong outcome models, or
the true outcome models and a wrong propensity, the average pseudo-outcome is
centred on the ATE; with both wrong it is not. The nuisances here are known
functions, so nothing depends on the forests.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd
import pytest

from causal_lab.estimators.dml import PROPENSITY_CLIP, aipw, estimate_dml
from causal_lab.simulation_engine.method_worlds import DMLWorldConfig, dml_world
from causal_lab.utils.i18n import LocalizedError

N = 400_000


def _world(seed: int = 0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, N)
    e = 1 / (1 + np.exp(-1.5 * x))                       # confounded: x raises the treatment probability
    d = (rng.uniform(size=N) < e).astype(float)
    mu0, tau = 1 + 2 * x, 1 + x ** 2                     # tau(x) varies; ATE = 1 + 1/3
    y = mu0 + tau * d + rng.normal(size=N)
    return y, d, mu0, mu0 + tau, e, 1 + 1 / 3


def test_the_pseudo_outcome_by_hand():
    y, d = np.array([3.0, 1.0]), np.array([1.0, 0.0])
    mu0, mu1, e = np.array([1.0, 0.5]), np.array([2.0, 1.5]), np.array([0.5, 0.25])
    # unit 1: 2 - 1 + (3 - 2) / 0.5 = 3; unit 2: 1.5 - 0.5 - (1 - 0.5) / 0.75 = 1/3
    assert aipw(y, d, mu0, mu1, e)["estimate"] == pytest.approx((3 + 1 / 3) / 2)


def test_doubly_robust_with_the_true_propensity_and_wrong_outcome_models():
    y, d, mu0, mu1, e, ate = _world()
    r = aipw(y, d, np.zeros(N), np.zeros(N), e)
    assert abs(r["estimate"] - ate) < 3 * r["se"]


def test_doubly_robust_with_true_outcome_models_and_a_wrong_propensity():
    y, d, mu0, mu1, e, ate = _world()
    r = aipw(y, d, mu0, mu1, np.full(N, 0.5))
    assert abs(r["estimate"] - ate) < 3 * r["se"]


def test_not_robust_when_both_are_wrong():
    y, d, mu0, mu1, e, ate = _world()
    r = aipw(y, d, np.zeros(N), np.zeros(N), np.full(N, 0.5))
    assert abs(r["estimate"] - ate) > 20 * r["se"]          # the naive difference in means, confounded


def test_extreme_propensities_are_clipped_and_counted():
    y, d = np.array([1.0, 0.0, 1.0]), np.array([1.0, 0.0, 1.0])
    e = np.array([0.001, 0.5, 0.9999])
    r = aipw(y, d, np.zeros(3), np.zeros(3), e)
    assert r["n_clipped"] == 2
    assert r["estimate"] == pytest.approx((1 / PROPENSITY_CLIP + 0 + 1 / (1 - PROPENSITY_CLIP)) / 3)


def test_dml_reports_aipw_only_for_a_binary_treatment():
    df, truth = dml_world(DMLWorldConfig(n=400, binary_treatment=1, heterogeneity=1.0, seed=3))
    r = estimate_dml(df, "Y", "D", truth["roles"]["covariates"])
    a = r.details["aipw"]
    assert a is not None and a["ci_low"] < a["estimate"] < a["ci_high"]
    assert "AIPW" in r.summary_text
    df, truth = dml_world(DMLWorldConfig(n=400, seed=3))
    assert estimate_dml(df, "Y", "D", truth["roles"]["covariates"]).details["aipw"] is None


def test_the_world_ate_is_theta_whatever_the_heterogeneity():
    df, truth = dml_world(DMLWorldConfig(n=200_000, binary_treatment=1, heterogeneity=1.5, theta=0.7, seed=1))
    x2 = df["X2"].to_numpy()
    assert np.mean(0.7 + 1.5 * (x2 ** 2 - 4 / 3)) == pytest.approx(0.7, abs=0.02)
    assert truth["true_effect"] == 0.7
    assert set(df["D"].unique()) == {0.0, 1.0}


def test_aipw_refuses_folds_without_both_groups():
    df = pd.DataFrame({"Y": np.arange(60.0), "D": [1.0] + [0.0] * 59,
                       "X1": np.linspace(0, 1, 60), "X2": np.sin(np.arange(60.0))})
    with pytest.raises(LocalizedError):
        estimate_dml(df, "Y", "D", ["X1", "X2"])
