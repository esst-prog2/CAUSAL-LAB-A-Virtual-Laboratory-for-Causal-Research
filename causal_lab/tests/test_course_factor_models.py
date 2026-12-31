"""Generalized synthetic control and matrix completion (course lecture 15).

No R reference: gsynth and MCPanel are not installed here. The checks are
identities (r = 0 and lambda = infinity give DiD), exact recovery of a
noiseless factor model, the closed-form factor fit (Bai 2009), the
leave-one-out shortcut against explicit refits, and the optimality (KKT)
conditions of the nuclear-norm problem.
"""
import numpy as np
import pytest

from causal_lab.estimators import factor_models as fm
from causal_lab.estimators.imputation_did import imputation_did
from causal_lab.estimators.sdid import did_estimate
from causal_lab.estimators.staggered_did import _wide
from causal_lab.estimators.synthetic_control import estimate_synthetic_control
from causal_lab.simulation_engine.dgp import VirtualWorldConfig, generate
from causal_lab.simulation_engine.method_worlds import (
    SyntheticControlWorldConfig,
    synthetic_control_world,
)


def factor_panel(seed=1, n_periods=30, n_units=21, n_pre=20, effect=-1.5, noise=0.0, rank=2):
    rng = np.random.default_rng(seed)
    factors = rng.normal(size=(n_periods, rank)).cumsum(axis=0)
    loadings = rng.uniform(0, 2, (n_units, rank))
    y = (rng.normal(5, 1, n_units)[None, :] + rng.normal(size=n_periods).cumsum()[:, None]
         + factors @ loadings.T + rng.normal(0, noise, (n_periods, n_units)))
    y[n_pre:, -1] += effect
    return y


def test_without_factors_both_estimators_are_did():
    y = np.random.default_rng(3).normal(size=(30, 21)).cumsum(axis=0)
    observed = fm.block_observed(30, 21, 1, 20)
    did = did_estimate(y, 1, 20)
    assert fm.gsynth(y, observed, r=0).att == pytest.approx(did, abs=1e-10)
    assert fm.matrix_completion(y, observed, lam=np.inf).att == pytest.approx(did, abs=1e-6)


def test_noiseless_factor_model_is_recovered():
    y = factor_panel()
    observed = fm.block_observed(30, 21, 1, 20)
    gs = fm.gsynth(y, observed)
    assert gs.rank == 2                         # smallest rank with a perfect held-out fit
    assert gs.att == pytest.approx(-1.5, abs=1e-8)
    assert fm.matrix_completion(y, observed).att == pytest.approx(-1.5, abs=0.02)
    assert abs(did_estimate(y, 1, 20) + 1.5) > 1.0          # DiD is far off here


def test_staggered_adoption_with_gsynth():
    y = factor_panel(n_units=24, effect=0.0)
    observed = np.ones_like(y, dtype=bool)
    observed[15:, -1] = False
    observed[22:, -2] = False
    y[~observed] += 2.0
    assert fm.gsynth(y, observed).att == pytest.approx(2.0, abs=1e-8)
    # The nuclear-norm penalty shrinks the factors, so matrix completion is not
    # exact without noise (here 1.68 for 2); it still removes more than half of
    # the TWFE imputation's bias (0.99 for 2).
    twfe = fm.matrix_completion(y, observed, lam=np.inf).att
    assert abs(fm.matrix_completion(y, observed).att - 2.0) < 0.5 * abs(twfe - 2.0)


def test_control_fit_is_the_rank_r_least_squares_fit():
    y = factor_panel(noise=0.5)[:, :-1]
    for r in range(4):
        _, factors = fm.control_factors(y, r)
        assert np.allclose(factors.T @ factors / len(y), np.eye(r))
        centred = y - y.mean(axis=1, keepdims=True) - y.mean(axis=0) + y.mean()
        fitted = factors @ np.linalg.lstsq(factors, centred, rcond=None)[0] if r else 0.0
        singular = np.linalg.svd(centred, compute_uv=False)
        assert ((centred - fitted) ** 2).sum() == pytest.approx((singular[r:] ** 2).sum(), rel=1e-10)


def test_leave_one_out_shortcut_matches_refits():
    rng = np.random.default_rng(5)
    design = np.column_stack([np.ones(12), rng.normal(size=(12, 2))])
    target = rng.normal(size=12)
    explicit = []
    for s in range(12):
        keep = np.arange(12) != s
        coef = np.linalg.lstsq(design[keep], target[keep], rcond=None)[0]
        explicit.append(target[s] - design[s] @ coef)
    assert np.allclose(fm._loo_errors(target, design), explicit, atol=1e-12)


def test_matrix_completion_solves_the_penalized_problem():
    y = factor_panel(noise=0.3)
    observed = fm.block_observed(30, 21, 1, 20)
    lam = 0.1 * fm.lambda_max(y, observed)
    fit, low_rank, _ = fm.mc_fit(y, observed, lam, tol=1e-12)
    resid = np.where(observed, y - fit, 0.0)
    # Fixed effects: the observed residuals sum to zero by row and by column.
    assert np.abs(resid.sum(axis=0)).max() < 1e-6 and np.abs(resid.sum(axis=1)).max() < 1e-6
    # Nuclear norm: 2/|O| P_O(resid) = lambda (U V' + W), ||W|| <= 1, U'W = 0.
    gradient = 2 * resid / observed.sum()
    u, s, vt = np.linalg.svd(low_rank, full_matrices=False)
    k = int((s > 1e-8 * s[0]).sum())
    assert 0 < k < min(y.shape)
    assert np.allclose(u[:, :k].T @ gradient @ vt[:k].T, lam * np.eye(k), atol=1e-6 * lam)
    assert np.linalg.svd(gradient, compute_uv=False)[0] <= lam * (1 + 1e-6)
    # lambda_max is the smallest penalty that zeroes L.
    _, zero, _ = fm.mc_fit(y, observed, fm.lambda_max(y, observed) * 1.001)
    assert not zero.any()


def test_synthetic_control_table_has_factor_model_rows():
    df, _ = synthetic_control_world(SyntheticControlWorldConfig())
    result = estimate_synthetic_control(df, treated_unit="treated", treatment_period=20)
    rows = {row["estimator"].key: row for row in result.details["estimates"]}
    for key in ("est.gsynth", "est.mc"):
        assert rows[key]["se"] > 0 and rows[key]["ci_low"] < rows[key]["estimate"] < rows[key]["ci_high"]
    assert result.details["factor_models"]["gsynth"]["r"] == rows["est.gsynth"]["estimator"].params["r"]
    lean = estimate_synthetic_control(df, treated_unit="treated", treatment_period=20, factor_models=False)
    assert {row["estimator"].key for row in lean.details["estimates"]} == set(rows) - {"est.gsynth", "est.mc"}
    assert lean.details["factor_models"] is None


def test_monte_carlo_runs_skip_the_factor_models():
    from causal_lab.estimators.registry import run_method, virtual_options
    df, truth = synthetic_control_world(SyntheticControlWorldConfig())
    light = run_method("synthetic_control", df, dict(truth["roles"]), virtual_options("synthetic_control", truth),
                       light=True)
    assert light.details["factor_models"] is None


def test_staggered_matrix_completion_without_factors_is_the_imputation_estimator():
    df, _ = generate(VirtualWorldConfig(seed=1, staggered_adoption=True, dynamic_effects="medium",
                                        treatment_heterogeneity="medium"))
    y, periods, first, _ = _wide(df, "Y", "unit", "period", "D")
    observed = periods[:, None] < first[None, :]
    twfe = fm.matrix_completion(y.T, observed, lam=np.inf).att
    assert twfe == pytest.approx(imputation_did(df).att, abs=1e-7)        # BJS: -0.9169235397 in R fixest
    result = fm.factor_staggered(df, draws=20)
    assert set(result) == {"gsynth", "mc"}
    for r in result.values():
        assert r.draws == 20 and r.se > 0 and r.ci_low < r.att < r.ci_high
        assert r.n_treated == 30 and r.n_dropped == 0
    # No factor in this world: cross-validation keeps none, and matrix completion
    # is then exactly the imputation estimator.
    assert result["mc"].rank == 0 and result["mc"].att == pytest.approx(twfe, abs=1e-7)
    assert result["gsynth"].rank == 0


def test_a_large_staggered_panel_waits_for_a_toggle():
    """Regression (page load times, 2026-12-20): on the largest virtual world
    the factor models' bootstrap took most of the estimation page's three
    minutes; above FACTOR_AUTO_CELLS unit-periods it now runs only when asked."""
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    from causal_lab.utils.i18n import t
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=600).run()
    at.sidebar.radio(key="page").set_value("virtual_lab").run()
    at.number_input(key="world_n_units").set_value(520)
    at.number_input(key="world_n_periods").set_value(60).run()
    at.checkbox(key="world_staggered").check().run()
    next(b for b in at.button if b.label == t("virtual.generate", "en")).click().run()
    at.sidebar.radio(key="page").set_value("estimation").run()
    assert not at.exception, [e.message for e in at.exception]

    def gsynth_shown():
        return any("Generalized synthetic control" in str(v) for df in at.dataframe for v in df.value.to_numpy().ravel())
    assert not at.toggle(key="factor_large").value
    assert not gsynth_shown()
    at.toggle(key="factor_large").set_value(True).run()
    assert not at.exception, [e.message for e in at.exception]
    assert gsynth_shown()
