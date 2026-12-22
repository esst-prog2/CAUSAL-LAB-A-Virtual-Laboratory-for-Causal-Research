"""The fast paths of the DiD page give the numbers of the direct computations
they replace (performance pass, 2026-12-20): the Frisch-Waugh-Lovell two-way
fixed effects fit against statsmodels' dense regression with one dummy per
unit, for the DiD and the event study (with statsmodels kept when the
relative-period dummies are collinear), gsynth's imputation solved once per
adoption cohort against one solve per unit, and matrix completion's
soft-thresholding from the Gram matrix against the SVD."""
import sys
import warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

from estimators import factor_models as fm
from estimators.did import _nested_factor, estimate_did
from estimators.event_study import estimate_event_study
from simulation_engine.dgp import VirtualWorldConfig, generate


def _panel(seed, n_units=40, n_periods=8, drop=0.1):
    out = generate(VirtualWorldConfig(n_units=n_units, n_periods=n_periods,
                                      treatment_period=n_periods // 2, seed=seed))
    df = out[0] if isinstance(out, tuple) else out
    return df.sample(frac=1 - drop, random_state=seed).reset_index(drop=True) if drop else df


def _dense(df, formula, cluster):
    data = df.copy()
    data["unit"] = data["unit"].astype("category")
    data["period"] = data["period"].astype("category")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = smf.ols(formula, data=data).fit(cov_type="cluster", cov_kwds={"groups": data[cluster]})
    return fitted, _nested_factor(data, fitted.nobs, len(fitted.params), "unit", cluster)


@pytest.mark.parametrize("seed", range(4))
def test_the_did_matches_the_dense_regression(seed):
    df = _panel(seed).assign(region=lambda d: d["unit"] % 7)
    for cluster in ("unit", "region"):
        fitted, factor = _dense(df, "Y ~ D + C(unit) + C(period)", cluster)
        r = estimate_did(df, cluster_col=None if cluster == "unit" else cluster)
        assert r.att == pytest.approx(fitted.params["D"], abs=1e-10)
        assert r.se == pytest.approx(fitted.bse["D"] * factor, rel=1e-9)


def _dense_event_study(df, treatment_period, window=6, reference=-1):
    data = df.copy()
    rel = np.where(data["treated_unit"] == 1, data["period"] - treatment_period, np.nan)
    rel = pd.Series(rel).clip(-window, window)
    data["rel_bucket"] = ["ref" if pd.isna(x) or int(x) == reference else f"k{int(x):+d}" for x in rel]
    fitted, factor = _dense(data, "Y ~ C(rel_bucket, Treatment('ref')) + C(unit) + C(period)", "unit")
    out = {}
    for name, coef in fitted.params.items():
        if "rel_bucket" in name:
            out[int(name.split("[T.")[-1].rstrip("]").replace("k", ""))] = (coef, fitted.bse[name] * factor)
    return out


@pytest.mark.parametrize("seed", range(4))
def test_the_event_study_matches_the_dense_regression(seed):
    df = _panel(seed, n_periods=10)
    dense = _dense_event_study(df, 5)
    coefs = estimate_event_study(df, fixed_treatment_period=5).coefficients.set_index("rel_period")
    assert set(dense) == set(coefs.index) - {-1}
    for k, (coef, se) in dense.items():
        assert coefs.loc[k, "estimate"] == pytest.approx(coef, abs=1e-10)
        assert coefs.loc[k, "se"] == pytest.approx(se, rel=1e-9)


def test_collinear_relative_periods_keep_the_dense_solution():
    # Every unit treated at the same date: the relative-period dummies are the
    # period dummies, the fast path is not of full rank and statsmodels' own
    # pseudo-inverse solution is reported.
    df = _panel(0, n_periods=8, drop=0).assign(treated_unit=1)
    dense = _dense_event_study(df, 4)
    coefs = estimate_event_study(df, fixed_treatment_period=4).coefficients.set_index("rel_period")
    for k, (coef, se) in dense.items():
        assert coefs.loc[k, "estimate"] == pytest.approx(coef, abs=1e-10)
        assert coefs.loc[k, "se"] == pytest.approx(se, rel=1e-9, nan_ok=True)


def test_gsynth_imputation_matches_one_solve_per_unit():
    rng = np.random.default_rng(3)
    n_periods, n_units = 16, 30
    y = rng.normal(size=(n_periods, 3)) @ rng.normal(size=(3, n_units)) + rng.normal(size=(n_periods, n_units))
    first = np.where(np.arange(n_units) < 20, n_periods, rng.integers(6, 12, n_units))
    observed = np.arange(n_periods)[:, None] < first[None, :]
    controls = observed.all(axis=0)
    for r in range(3):
        xi, factors = fm.control_factors(y[:, controls], r)
        expected = np.empty_like(y)
        for i in range(n_units):
            pre = observed[:, i]
            coef = np.linalg.lstsq(fm._loading_design(factors[pre]), y[pre, i] - xi[pre], rcond=None)[0]
            expected[:, i] = xi + fm._loading_design(factors) @ coef
        assert np.allclose(fm.gsynth_impute(y, observed, controls, r), expected, atol=1e-12)


@pytest.mark.parametrize("shape", [(30, 200), (200, 30), (12, 12)])
def test_soft_thresholding_matches_the_svd(shape):
    z = np.random.default_rng(0).normal(size=shape)
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    for threshold in (0.0, s[len(s) // 2], 0.999 * s[0], 2 * s[0], np.inf):
        kept = np.maximum(s - threshold, 0.0)
        assert np.allclose(fm._shrink(z, threshold), (u * kept) @ vt, atol=1e-10)
    assert not fm._shrink(np.zeros(shape), 1.0).any()


@pytest.mark.parametrize("seed", range(3))
def test_stress_test_regressions_match_the_dense_fits(seed):
    from estimators.did import twfe_residuals
    from robustness_engine.stress_test import _adjacent_effect
    df = _panel(seed, n_units=30, n_periods=7).sort_values(["unit", "period"]).reset_index(drop=True)
    fitted, _ = _dense(df, "Y ~ D + C(unit) + C(period)", "unit")
    resid = twfe_residuals(df["Y"].to_numpy(float), df[["D"]].to_numpy(float),
                           pd.factorize(df["unit"])[0], pd.factorize(df["period"], sort=True)[0])
    assert np.allclose(resid, fitted.resid.to_numpy(), atol=1e-10)
    controls = df[df["treated_unit"] == 0].assign(adj_post=lambda d: ((d["unit"] % 3 == 0) & (d["period"] >= 3)).astype(int))
    fitted, factor = _dense(controls, "Y ~ adj_post + C(unit) + C(period)", "unit")
    effect, se = _adjacent_effect(controls, "Y", "unit", "period")
    assert effect == pytest.approx(fitted.params["adj_post"], abs=1e-10)
    assert se == pytest.approx(fitted.bse["adj_post"] * factor, rel=1e-9)


def test_the_rank_shortcut_agrees_with_matrix_rank():
    from estimators.did import _column_rank
    rng = np.random.default_rng(0)
    for trial in range(200):
        n, k = int(rng.integers(5, 500)), int(rng.integers(1, 20))
        r = int(rng.integers(0, k + 1))
        x = rng.normal(size=(n, max(r, 1))) @ rng.normal(size=(max(r, 1), k)) if r else np.zeros((n, k))
        x *= 10.0 ** int(rng.integers(-6, 6))
        if trial % 4 == 0 and k > 1:
            x[:, -1] = 3 * x[:, 0] + 1e-9 * x[:, 1]
        assert _column_rank(x, x.T @ x) == np.linalg.matrix_rank(x)


def test_serial_correlation_survives_a_missing_outcome():
    # One missing outcome used to crash the check (IndexError): the residuals
    # of the rows statsmodels kept no longer lined up with the unit ids.
    from robustness_engine.stress_test import _check_serial_correlation
    df = _panel(0, n_units=30, n_periods=6, drop=0)
    df.loc[df.index[5], "Y"] = np.nan
    result = _check_serial_correlation(df, "Y", "unit", "period", "D")
    assert result.verdict in ("PASS", "WARNING") and np.isfinite(result.statistic)


def test_the_etwfe_normal_equations_match_lstsq():
    # The saturated ETWFE design solved by the normal equations when x'x is
    # well conditioned gives lstsq's coefficients and the same CR1 covariance
    # as the direct path (lstsq, matrix_rank).
    import estimators.did_lp_etwfe as lpe
    out = generate(VirtualWorldConfig(n_units=120, n_periods=12, treatment_period=6, staggered_adoption=True, seed=4))
    df = out[0] if isinstance(out, tuple) else out
    taken = []
    real = lpe.well_conditioned
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(lpe, "well_conditioned", lambda g: taken.append(real(g)) or taken[-1])
        _, tau, vt, _, _ = lpe._etwfe_fit(df, "Y", "D", "unit", "period")
    assert taken and all(taken), "the well-conditioned path was not taken"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(lpe, "well_conditioned", lambda g: False)
        mp.setattr(lpe, "_column_rank", lambda x, g: int(np.linalg.matrix_rank(x)))
        _, tau_ref, vt_ref, _, _ = lpe._etwfe_fit(df, "Y", "D", "unit", "period")
    assert np.allclose(tau, tau_ref, atol=1e-10)
    assert np.allclose(vt, vt_ref, rtol=1e-8, atol=1e-14)


def test_cluster_scores_match_add_at():
    import estimators.did_lp_etwfe as lpe
    rng = np.random.default_rng(1)
    x, e = rng.normal(size=(400, 6)), rng.normal(size=400)
    groups, w = rng.integers(0, 37, 400), rng.uniform(0.5, 2, 400)
    for weights in (None, w):
        ww = np.ones(400) if weights is None else weights
        xw = x * ww[:, None]
        bread = np.linalg.pinv(x.T @ xw)
        codes, inv = np.unique(groups, return_inverse=True)
        scores = np.zeros((len(codes), 6))
        np.add.at(scores, inv, xw * e[:, None])
        g, n, k = len(codes), 400, np.linalg.matrix_rank(x)
        expected = g / (g - 1) * (n - 1) / (n - k) * bread @ (scores.T @ scores) @ bread
        assert np.allclose(lpe._cluster_cov(x, e, groups, weights), expected, rtol=1e-12)


@pytest.mark.parametrize("seed", range(3))
def test_sun_abraham_matches_the_dense_regression(seed):
    # The saturated regression from cell counts and sparse products gives the
    # dense two-way demeaned regression's coefficients and clustered SEs.
    from estimators.staggered_did import _wide
    from estimators.sun_abraham import REFERENCE, estimate_sun_abraham
    out = generate(VirtualWorldConfig(n_units=60, n_periods=9, treatment_period=4, staggered_adoption=True, seed=seed))
    df = out[0] if isinstance(out, tuple) else out
    r = estimate_sun_abraham(df)
    y, periods, first, _ = _wide(df, "Y", "unit", "period", "D")
    keep = ~(np.isfinite(first) & (first <= periods[0]))
    y, first = y[keep], first[keep]
    n_units, n_periods = y.shape
    columns = list(zip(r.cells["cohort"], r.cells["rel_period"]))
    x = np.zeros((n_units, n_periods, len(columns)))
    for u in np.flatnonzero(np.isfinite(first)):
        for t in range(n_periods):
            e = t - periods.index(first[u]) if isinstance(periods, list) else t - list(periods).index(first[u])
            if e != REFERENCE and (first[u], e) in columns:
                x[u, t, columns.index((first[u], e))] = 1.0

    def within(m):
        cube = m.reshape(n_units, n_periods, -1)
        return (cube - cube.mean(axis=1, keepdims=True) - cube.mean(axis=0, keepdims=True)
                + cube.mean(axis=(0, 1), keepdims=True)).reshape(n_units * n_periods, -1)
    xw, yw = within(x.reshape(n_units * n_periods, -1)), within(y.reshape(-1, 1)).ravel()
    inv = np.linalg.pinv(xw.T @ xw)
    b = inv @ (xw.T @ yw)
    resid = yw - xw @ b
    scores = (xw * resid[:, None]).reshape(n_units, n_periods, -1).sum(axis=1)
    n_obs, k = n_units * n_periods, len(columns) + n_periods
    v = n_units / (n_units - 1) * (n_obs - 1) / (n_obs - k) * inv @ (scores.T @ scores) @ inv
    assert np.allclose(r.cells["estimate"], b, atol=1e-10)
    assert np.allclose(r.cells["se"], np.sqrt(np.diag(v)), rtol=1e-8)


def test_cr2_rank_k_formula_matches_the_dense_inverse_square_root():
    # (I - H_gg)^{-1/2} v from the k x k eigenproblem equals the n_g x n_g one,
    # including clusters where the treatment is constant (X_g of rank 1).
    from estimators import cluster_small_sample as C
    rng = np.random.default_rng(2)
    for trial in range(20):
        n, g, k = int(rng.integers(20, 300)), int(rng.integers(4, 15)), int(rng.integers(2, 5))
        codes = rng.integers(0, g, n)
        x = np.column_stack([np.ones(n), (rng.random(g) < 0.5)[codes].astype(float), rng.normal(size=(n, k - 2))])
        xtx_inv = np.linalg.inv(x.T @ x)
        for c in range(g):
            i = np.flatnonzero(codes == c)
            if len(i) == 0:
                continue
            xg, v = x[i], rng.normal(size=len(i))
            dense = C._inv_sqrt_psd(np.eye(len(i)) - xg @ xtx_inv @ xg.T) @ v
            assert np.allclose(C._cr2_apply(xg, xtx_inv, v), dense, atol=1e-9)


def test_the_spatial_field_in_blocks_is_the_single_pass():
    from estimators import spatial_interference as S
    world = S.SpatialWorld(S.SpatialWorldConfig(points=300, seed=1))
    z = world.assign(np.random.default_rng(0))
    w = world.x[:40, None, :] + np.random.default_rng(1).normal(size=(40, 16, 2))
    dist = np.sqrt(((w[..., None, :] - world.x) ** 2).sum(axis=-1))
    direct = world.baseline(w) + world.cfg.effect * np.exp(-dist / world.cfg.decay) @ z
    assert np.allclose(world.field(w, z), direct, atol=1e-12)
