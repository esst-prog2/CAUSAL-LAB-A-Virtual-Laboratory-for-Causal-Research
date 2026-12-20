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
