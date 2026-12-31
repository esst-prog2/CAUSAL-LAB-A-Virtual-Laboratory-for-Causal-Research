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
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

from causal_lab.estimators import factor_models as fm
from causal_lab.estimators.did import _nested_factor, estimate_did
from causal_lab.estimators.event_study import estimate_event_study
from causal_lab.simulation_engine.dgp import VirtualWorldConfig, generate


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
    from causal_lab.estimators.did import twfe_residuals
    from causal_lab.robustness_engine.stress_test import _adjacent_effect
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
    from causal_lab.estimators.did import _column_rank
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
    from causal_lab.robustness_engine.stress_test import _check_serial_correlation
    df = _panel(0, n_units=30, n_periods=6, drop=0)
    df.loc[df.index[5], "Y"] = np.nan
    result = _check_serial_correlation(df, "Y", "unit", "period", "D")
    assert result.verdict in ("PASS", "WARNING") and np.isfinite(result.statistic)


def test_the_etwfe_normal_equations_match_lstsq():
    # The saturated ETWFE design solved by the normal equations when x'x is
    # well conditioned gives lstsq's coefficients and the same CR1 covariance
    # as the direct path (lstsq, matrix_rank).
    import causal_lab.estimators.did_lp_etwfe as lpe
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
    import causal_lab.estimators.did_lp_etwfe as lpe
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
    from causal_lab.estimators.staggered_did import _wide
    from causal_lab.estimators.sun_abraham import REFERENCE, estimate_sun_abraham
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
    from causal_lab.estimators import cluster_small_sample as C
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
    from causal_lab.estimators import spatial_interference as S
    world = S.SpatialWorld(S.SpatialWorldConfig(points=300, seed=1))
    z = world.assign(np.random.default_rng(0))
    w = world.x[:40, None, :] + np.random.default_rng(1).normal(size=(40, 16, 2))
    dist = np.sqrt(((w[..., None, :] - world.x) ** 2).sum(axis=-1))
    direct = world.baseline(w) + world.cfg.effect * np.exp(-dist / world.cfg.decay) @ z
    assert np.allclose(world.field(w, z), direct, atol=1e-12)


def test_conley_covariance_in_blocks_is_the_dense_kernel():
    # S' K S summed over blocks of kernel rows equals the full n x n Bartlett kernel,
    # for samples smaller and larger than one block.
    from causal_lab.estimators import boundary_rd as B
    rng = np.random.default_rng(3)
    for n in (7, 250, 4500):
        design = np.column_stack([np.ones(n), rng.random(n) < 0.5, rng.normal(size=(n, 2))]).astype(float)
        e, w = rng.normal(size=n), rng.uniform(0.1, 1, n)
        xw = design * w[:, None]
        bread = np.linalg.inv(design.T @ xw)
        coords, cutoff = rng.uniform(0, 1, (n, 2)), 0.3
        s = xw * e[:, None]
        dist = np.sqrt(((coords[:, None, :] - coords[None, :, :]) ** 2).sum(axis=2))
        dense = bread @ (s.T @ np.clip(1 - dist / cutoff, 0, None) @ s) @ bread * n / (n - design.shape[1])
        assert np.allclose(B.conley_cov(design, e, bread, xw, coords, cutoff), dense, rtol=1e-10, atol=0)


def test_judge_regressions_within_locations_match_the_dense_dummies():
    # Frisch-Waugh-Lovell: the slope, HC1 SE and p-value of v ~ x1 + location dummies, and
    # the just-identified IV with HC0 SE, computed within locations equal statsmodels and
    # the dense IV, also with locations left empty by a subgroup.
    import statsmodels.api as sm
    from causal_lab.estimators import judge_iv as J
    rng = np.random.default_rng(4)
    for trial in range(30):
        n, g = int(rng.integers(30, 800)), int(rng.integers(1, 12))
        codes = rng.integers(0, g, n) * 7 + 3
        x1, v, d = rng.normal(size=n) + codes / 10, rng.normal(size=n), (rng.random(n) < 0.4).astype(float)
        w = J._dummies(codes)
        fit = sm.OLS(v, np.column_stack([x1, w])).fit(cov_type="HC1")
        assert np.allclose(J._slope_hc1(v, x1, codes), (fit.params[0], fit.bse[0], fit.pvalues[0]), rtol=1e-9)
        inst = d + rng.normal(size=n)
        assert np.allclose(J._robust_iv_within(v, d, codes, inst), J._robust_iv(v, d, w, inst), rtol=1e-9)
        keep = codes != codes[0]
        if keep.sum() > 10:
            sub = sm.OLS(v[keep], np.column_stack([x1[keep], w[keep]])).fit(cov_type="HC1")
            assert np.allclose(J._slope_hc1(v[keep], x1[keep], codes[keep]), (sub.params[0], sub.bse[0], sub.pvalues[0]),
                               rtol=1e-9)
    # a regressor constant within locations has no within slope: statsmodels decides
    codes = np.repeat([0, 1, 2], 20)
    assert J._slope_hc1(rng.normal(size=60), codes.astype(float), codes) is None


def test_the_control_function_bootstrap_shortcut_gives_the_full_fit_effect():
    # A bootstrap draw solves the second stage by least squares and starts its probit
    # at the full sample's coefficients: the same effect as the full statsmodels fit.
    from causal_lab.estimators import iv_compliers as ivc
    for seed in range(6):
        df, _ = ivc.complier_world(ivc.ComplierWorldConfig(n=600 + 200 * seed, skewed=seed % 2, seed=seed))
        y, d = df["Y"].to_numpy(float), df["D"].to_numpy(float)
        zs, xs = df[["Z"]].to_numpy(float), df[["X", "W"]].to_numpy(float)
        i = np.random.default_rng(seed).integers(0, len(y), len(y))
        for probit in (False, True):
            full = ivc._cf_point(y, d, zs, xs, probit)
            draw = ivc._cf_point(y[i], d[i], zs[i], xs[i], probit)
            fast = ivc._cf_point(y[i], d[i], zs[i], xs[i], probit, start=full[3], effect_only=True)
            assert abs(fast[0] - draw[0]) < 1e-10


def test_matched_cluster_pairs_by_index_match_the_pair_loop():
    # The pair differences found by index equal the loop over pairs, in any pair order,
    # and a pair without exactly one treated and one control cluster is still refused.
    from causal_lab.estimators import factorial as fct
    from causal_lab.utils.i18n import LocalizedError
    rng = np.random.default_rng(5)
    for trial in range(40):
        j = int(rng.integers(2, 30)) * 2
        size, ybar = rng.integers(2, 50, j).astype(float), rng.normal(size=j)
        pair = rng.permutation(np.repeat(rng.permutation(j // 2) * 3 + 1, 2))
        d = np.zeros(j)
        for p in np.unique(pair):
            d[rng.choice(np.flatnonzero(pair == p))] = 1
        out = fct.cluster_pairs_estimates(size, ybar, d, pair).set_index("variance")
        theta, mu1, mu0 = fct._cluster_estimate(size, ybar, d)
        nbar1, nbar0 = size[d == 1].mean(), size[d == 0].mean()
        delta = []
        for p in np.unique(pair):
            t = np.flatnonzero((pair == p) & (d == 1))[0]
            c = np.flatnonzero((pair == p) & (d == 0))[0]
            delta.append(size[t] * (ybar[t] - mu1) / nbar1 - size[c] * (ybar[c] - mu0) / nbar0)
        delta = np.array(delta)
        assert out.loc["paired", "se"] == np.sqrt((delta ** 2).sum() / (len(delta) * (len(delta) - 1)))
        broken = d.copy()
        broken[np.flatnonzero(pair == pair[0])] = 1
        with pytest.raises(LocalizedError):
            fct.cluster_pairs_estimates(size, ybar, broken, pair)


def test_blocked_designs_by_bincount_match_the_block_loop():
    # The blocked Neyman estimate and SE, the members of each group and the Fogarty SE
    # without the m x m hat matrix equal the direct computations; the first block with
    # fewer than two units in an arm is still the one refused.
    from causal_lab.estimators import blocked as B
    from causal_lab.utils.i18n import LocalizedError
    rng = np.random.default_rng(6)
    for trial in range(60):
        n = int(rng.integers(8, 120))
        y, d, blk = rng.normal(size=n), (rng.random(n) < 0.5).astype(float), rng.integers(0, 4, n) * 5 - 3
        levels = np.unique(blk)
        assert [(lv, list(m)) for lv, m in B._members(blk)] == [(lv, list(np.flatnonzero(blk == lv))) for lv in levels]
        arms = [(y[(blk == lv) & (d == 1)], y[(blk == lv) & (d == 0)]) for lv in levels]
        bad = [lv for lv, (y1, y0) in zip(levels, arms) if len(y1) < 2 or len(y0) < 2]
        if bad:
            with pytest.raises(LocalizedError) as err:
                B.blocked(y, d, blk)
            assert err.value.msg.params["block"] == str(bad[0])
            continue
        w = np.array([(blk == lv).mean() for lv in levels])
        est = sum(wk * (y1.mean() - y0.mean()) for wk, (y1, y0) in zip(w, arms))
        var = sum(wk ** 2 * (y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0)) for wk, (y1, y0) in zip(w, arms))
        r = B.blocked(y, d, blk)
        assert np.isclose(r.estimate, est, rtol=1e-12, atol=1e-14) and np.isclose(r.se, np.sqrt(var), rtol=1e-12)
        diffs, xbar = rng.normal(size=n), rng.normal(size=n)
        q = np.column_stack([np.ones(n), xbar])
        h = q @ np.linalg.pinv(q.T @ q) @ q.T
        dense = np.sqrt(((diffs - h @ diffs) ** 2 / (1 - np.diag(h))).sum()) / n
        assert np.isclose(B.fogarty_se(diffs, xbar), dense, rtol=1e-12)


def test_factorial_cells_and_the_reused_hc2_covariance_are_unchanged():
    from causal_lab.estimators import factorial as fct
    cfg = fct.FactorialConfig(n=480, status_quo_b=0.3, seed=7)
    df = fct.factorial_data(cfg)
    cell = np.random.default_rng(cfg.seed).permutation(np.repeat(np.arange(4), cfg.n // 4))
    assert (df["a"].to_numpy() == [fct.CELLS[c][0] for c in cell]).all()
    assert (df["b"].to_numpy() == [fct.CELLS[c][1] for c in cell]).all()
    est = fct.factorial_estimates(df, cfg.status_quo_b).set_index("estimand")
    import statsmodels.formula.api as smf_
    fit = smf_.ols("y ~ a * b", df).fit(cov_type="HC2")
    assert np.isclose(est.loc["long_a", "se"], fit.bse["a"], rtol=1e-10)
    grad = np.array([0, 1, 0, cfg.status_quo_b])
    assert np.isclose(est.loc["policy_a", "se"], np.sqrt(grad @ fit.cov_params().to_numpy() @ grad), rtol=1e-10)


def test_attrition_ks_with_y0_sorted_once_is_the_direct_statistic():
    # Exactly the statistics of _stat_r and _stat_p, with ties and with a cell left empty.
    from causal_lab.estimators import attrition as A
    rng = np.random.default_rng(8)
    for trial in range(80):
        n = int(rng.integers(10, 300))
        y0 = np.round(rng.normal(size=n), 1) if trial % 2 else rng.normal(size=n)
        d = (rng.random(n) < 0.5).astype(float)
        r = (rng.random(n) < (1.0 if trial % 9 == 0 else 0.6)).astype(float)
        fast = A._SortedKS(y0, r)
        assert fast.stat_r(d) == A._stat_r(y0, d, r)
        assert fast.stat_p(d, r) == A._stat_p(y0, d, r)


def test_fisher_draws_and_index_permutations_in_blocks_are_the_single_pass():
    # Drawn in blocks, the Fisher random assignments and the inverse-regression permutations
    # are the same draws as one pass (rows / columns are generated in order).
    from causal_lab.estimators import rct as R
    from causal_lab.estimators import summary_index as S
    rng = np.random.default_rng(9)
    values, n1 = rng.normal(size=700), 300
    keys = np.random.default_rng(R.FISHER_SEED).random((R.FISHER_DRAWS, 700))
    single = values[np.argpartition(keys, n1 - 1, axis=1)[:, :n1]].sum(axis=1)
    assert np.array_equal(R._assignment_sums(values, n1, False, np.random.default_rng(R.FISHER_SEED)), single)
    n, k, draws = 3000, 3, 50
    d = (rng.random(n) < 0.5).astype(float)
    z = rng.normal(size=(n, k)) + 0.05 * d[:, None]
    x = np.column_stack([np.ones(n), z])
    xtx_inv = np.linalg.inv(x.T @ x)
    h = ((x @ xtx_inv) * x).sum(axis=1)
    wald = S._wald(x, xtx_inv, h, d[:, None])[0]
    perm_rng = np.random.default_rng(4)
    perm = np.column_stack([perm_rng.permutation(d) for _ in range(draws)])
    p = (1 + np.sum(S._wald(x, xtx_inv, h, perm) >= wald - 1e-12)) / (draws + 1)
    assert S.inverse_regression(z, d, draws=draws, seed=4)["p_value"] == p


def test_admin_truth_without_the_data_frame_is_the_draw_of_the_population(monkeypatch):
    # The same draws as _draw (the population generator), summarized without its data frame.
    from causal_lab.estimators import admin_records as A
    monkeypatch.setattr(A, "TRUTH_DRAWS", 50_000)
    for cfg in (A.AdminConfig(), A.AdminConfig(minority_share=0.6, racial_stop_rate=0.15, force_racial=0.7)):
        p = A._draw(cfg, 50_000, np.random.default_rng(12345))
        rec, eff = p["m"] == 1, p["y_1"] - p["y_0"]
        truth = A.admin_truth(cfg)
        assert truth["att"] == float(eff[rec & (p["d"] == 1)].mean())
        assert truth["atc"] == float(eff[rec & (p["d"] == 0)].mean())
        assert truth["ate"] == float(eff[rec].mean())


def test_matching_blocks_sized_by_the_candidates_give_the_same_matches(monkeypatch):
    from causal_lab.estimators import match_options as M
    rng = np.random.default_rng(10)
    n = 600
    x = rng.normal(size=(n, 3))
    d = (rng.random(n) < 1 / (1 + np.exp(-x[:, 0]))).astype(int)
    y = x.sum(axis=1) + d + rng.normal(size=n)
    base = [M.nn_att(y, d, x, **kw) for kw in (dict(), dict(m=2, caliper=0.5))]
    monkeypatch.setattr(M, "CHUNK_CELLS", 7)          # one row per block
    for ref, kw in zip(base, (dict(), dict(m=2, caliper=0.5))):
        r = M.nn_att(y, d, x, **kw)
        assert (r.att, r.se, r.n_dropped) == (ref.att, ref.se, ref.n_dropped) and np.array_equal(r.weights, ref.weights)
