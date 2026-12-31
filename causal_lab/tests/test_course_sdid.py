"""Synthetic difference-in-differences (course lecture 15).

No R reference is installed (synthdid), so the checks are: each weight
problem reaches the minimum found by a general-purpose optimizer (SLSQP);
with very large regularization the weights are equal and SDID is the plain
DiD; SDID recovers the effect exactly when the treated unit is a constant
shift of a convex combination of the controls and there is no noise; and the
placebo interval covered 95-96.5% on 800 synthetic control worlds
(docs/reviews/course-coverage.md).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pytest
from scipy.optimize import minimize

from causal_lab.estimators.sdid import did_estimate, placebo_se, sdid_estimate, simplex_ridge
from causal_lab.estimators.synthetic_control import estimate_synthetic_control
from causal_lab.simulation_engine.method_worlds import SyntheticControlWorldConfig, synthetic_control_world


def _reference(a, b, penalty):
    a, b = a - a.mean(0), b - b.mean()
    n = a.shape[1]
    f = lambda v: np.sum((a @ v - b) ** 2) + penalty * v @ v
    r = minimize(f, np.full(n, 1 / n), jac=lambda v: 2 * a.T @ (a @ v - b) + 2 * penalty * v,
                 constraints=[{"type": "eq", "fun": lambda v: v.sum() - 1}], bounds=[(0, 1)] * n,
                 method="SLSQP", options=dict(ftol=1e-16, maxiter=3000))
    return f, r.x


@pytest.mark.parametrize("seed, penalty", [(0, 0.0), (1, 1e-12), (2, 0.5), (3, 20.0)])
def test_weights_reach_the_minimum(seed, penalty):
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=(15, 12)), rng.normal(size=15)
    w = simplex_ridge(a, b, penalty)
    f, ref = _reference(a, b, penalty)
    assert w.min() >= 0 and w.sum() == pytest.approx(1.0)
    assert f(w) <= f(ref) + 1e-10


def _matrix(seed=42):
    cfg = SyntheticControlWorldConfig(seed=seed)
    df, _ = synthetic_control_world(cfg)
    wide = df.pivot(index="period", columns="unit", values="Y")
    cols = [c for c in wide.columns if c != "treated"] + ["treated"]
    return wide[cols].to_numpy(), cfg


def test_huge_regularization_gives_the_did():
    y, cfg = _matrix()
    w = simplex_ridge(y[:cfg.treatment_period, :-1], y[:cfg.treatment_period, -1], 1e12)
    assert np.allclose(w, 1 / len(w), atol=1e-8)


def test_exact_recovery_without_noise():
    rng = np.random.default_rng(7)
    periods, controls = 30, 10
    factors = np.cumsum(rng.normal(size=(periods, 2)), axis=0)
    y_co = 3 + factors @ rng.uniform(0, 2, (2, controls)) + rng.normal(0, 1, controls)
    weights = rng.dirichlet(np.ones(controls))
    y_tr = y_co @ weights + 4.0                       # a level shift: SC would miss it, SDID does not
    y_tr[20:] += -1.5
    y = np.column_stack([y_co, y_tr])
    est, omega, _ = sdid_estimate(y, 1, 20)
    # The regularized unit weights are not the true ones, but the time weights
    # reproduce the post-period mean exactly (two factors): either set of
    # weights is enough (lecture 15, slide 29). The plain DiD is off.
    assert np.abs(omega - weights).max() > 0.1
    assert est == pytest.approx(-1.5, abs=1e-6)
    assert abs(did_estimate(y, 1, 20) + 1.5) > 0.1


def test_placebo_se_and_the_table():
    y, cfg = _matrix()
    se, draws = placebo_se(y, 1, cfg.treatment_period, draws=50)
    assert se > 0 and draws == 50
    df, _ = synthetic_control_world(cfg)
    res = estimate_synthetic_control(df, treated_unit="treated", treatment_period=cfg.treatment_period)
    rows = {r["estimator"].key: r for r in res.details["estimates"]}
    assert rows["est.sdid"]["estimate"] == pytest.approx(sdid_estimate(y, 1, cfg.treatment_period)[0])
    assert rows["est.sdid"]["ci_low"] < rows["est.sdid"]["estimate"] < rows["est.sdid"]["ci_high"]
    assert rows["est.sc_did"]["estimate"] == pytest.approx(did_estimate(y, 1, cfg.treatment_period))
    assert res.details["sdid"]["unit_weights"]["weight"].sum() == pytest.approx(1.0)
