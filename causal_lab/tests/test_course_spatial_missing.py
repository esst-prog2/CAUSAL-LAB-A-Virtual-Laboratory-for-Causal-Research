"""Spatial interference (lecture 21) and missing data under MAR (lecture 23)."""
import json
from pathlib import Path

import numpy as np
import pytest
import statsmodels.api as sm

from causal_lab.estimators import missing_data as M
from causal_lab.estimators import spatial_interference as S
from causal_lab.utils.i18n import LocalizedError
from causal_lab.utils.references import METHOD_REFERENCES, REFERENCES

LOCALES = Path(__file__).resolve().parents[1] / "locales"


# ---------------------------------------------------------------- spatial interference
def test_circle_means_of_a_known_field():
    centres = np.array([[1.0, 2.0], [3.0, -1.0]])
    mu = S.circle_means(lambda w: w[..., 0] + 2 * w[..., 1], centres, (0.0, 1.0))
    assert np.allclose(mu, np.c_[[5.0, 1.0], [5.0, 1.0]])                 # a linear field averages to its centre
    mu = S.circle_means(lambda w: (w ** 2).sum(axis=-1), np.zeros((1, 2)), (2.0,))
    assert mu[0, 0] == pytest.approx(4.0)


def test_truth_is_the_effect_of_switching_one_point():
    world = S.SpatialWorld(S.SpatialWorldConfig(points=30, side=5.0, seed=1))
    z = world.assign(np.random.default_rng(0))
    i = 3
    on, off = z.copy(), z.copy()
    on[i], off[i] = 1, 0
    d = (0.0, 0.5, 2.0)
    diff = (S.circle_means(lambda w: world.field(w, on), world.x[i:i + 1], d)
            - S.circle_means(lambda w: world.field(w, off), world.x[i:i + 1], d))[0]
    assert np.allclose(diff, world.truth(d))


def test_estimators_and_variances():
    rng = np.random.default_rng(2)
    n, p = 60, 0.4
    mu = rng.normal(size=(n, 2))
    z = (rng.random(n) < p).astype(float)
    coords = rng.uniform(0, 5, (n, 2))
    t = S.ame_estimates(mu, z, coords, 1e-9, (0.0, 1.0), p, null_draws=50)
    w = z / p - (1 - z) / (1 - p)
    assert np.allclose(t["ht"], (w[:, None] * mu).mean(axis=0))
    assert np.allclose(t["hajek"], mu[z == 1].mean(axis=0) - mu[z == 0].mean(axis=0))
    assert np.allclose(t["se_iid"], t["se_hac"])                             # a zero cutoff keeps each point alone
    big = S.ame_estimates(mu, z, coords, 100.0, (0.0, 1.0), p, null_draws=50)
    assert not np.allclose(big["se_hac"], t["se_hac"])
    assert ((t["p_sharp_null"] >= 0) & (t["p_sharp_null"] <= 1)).all()
    assert (t["null_low"] < t["null_high"]).all()


def test_spatial_experiment_runs_and_errors():
    t, world, z = S.spatial_experiment(S.SpatialWorldConfig(), distances=(0.0, 1.0), null_draws=50)
    assert list(t["truth"]) == pytest.approx([1.0, np.exp(-1)])
    with pytest.raises(LocalizedError) as exc:
        S.SpatialWorld(S.SpatialWorldConfig(points=5))
    assert exc.value.msg.key == "err.spat_design"
    with pytest.raises(LocalizedError) as exc:
        S.ame_estimates(np.zeros((10, 1)), np.r_[np.ones(5), np.zeros(5)], np.zeros((10, 2)), 0.0, (0.0,), 0.5)
    assert exc.value.msg.key == "err.spat_cutoff"
    with pytest.raises(LocalizedError) as exc:
        S.ame_estimates(np.zeros((10, 1)), np.r_[np.ones(1), np.zeros(9)], np.zeros((10, 2)), 1.0, (0.0,), 0.5)
    assert exc.value.msg.key == "err.spat_inputs"


# ---------------------------------------------------------------- missing data
def test_outcome_estimators_identities():
    y, d, x, r, tau = M.outcome_world(M.MissingWorldConfig(seed=4))
    est = M.outcome_point_estimates(y, d, x, r)
    resp = r == 1
    assert est["complete_case"] == pytest.approx(y[resp & (d == 1)].mean() - y[resp & (d == 0)].mean())
    assert est["complete_case_lin"] == pytest.approx(est["imputation"], abs=1e-10)   # Lin on respondents = imputation
    pred = {}
    for arm in (0, 1):
        fit = sm.OLS(y[resp & (d == arm)], sm.add_constant(x[resp & (d == arm)])).fit()
        pred[arm] = fit.predict(sm.add_constant(x)).mean()
    assert est["imputation"] == pytest.approx(pred[1] - pred[0], abs=1e-10)
    full = M.outcome_point_estimates(np.where(np.isnan(y), 0, y), d, x, np.ones(len(d), int))
    assert full["ipw"] == pytest.approx(full["complete_case"], abs=1e-7)          # nothing missing: weights equal


def test_missing_outcomes_table_and_errors():
    y, d, x, r, _ = M.outcome_world(M.MissingWorldConfig(n=400))
    t = M.missing_outcomes(y, d, x, r, boot=30)
    assert list(t["estimator"]) == list(M.OUTCOME_METHODS) and (t["se"] > 0).all()
    with pytest.raises(LocalizedError) as exc:
        M.missing_outcomes(y, d, x, r, boot=5)
    assert exc.value.msg.key == "err.miss_boot"
    with pytest.raises(LocalizedError) as exc:
        M.missing_outcomes(y, np.zeros(len(d)), x, r)
    assert exc.value.msg.key == "err.miss_outcomes"
    with pytest.raises(LocalizedError):
        M.outcome_world(M.MissingWorldConfig(response_rate=0.99))


def test_missing_covariates_strategies():
    y, d, x1, x2, tau = M.covariate_world(M.MissingWorldConfig(seed=5))
    t = M.missing_covariates(y, d, x1, x2).set_index("estimator")
    m = np.isnan(x2)
    filled = np.where(m, 3.7, x2)                                             # MIM is invariant to the imputed value
    assert M.lin(y, d, np.c_[x1, filled, m])[0] == pytest.approx(t.loc["mim", "estimate"], abs=1e-10)
    assert t.loc["unadjusted", "estimate"] == pytest.approx(y[d == 1].mean() - y[d == 0].mean())
    assert t.loc["complete_case", "n"] == (~m).sum()
    xc = np.c_[x1 - x1.mean()]
    fit = sm.OLS(y, np.c_[np.ones(len(y)), d, xc, d[:, None] * xc]).fit(cov_type="HC2")
    assert t.loc["complete_covariate", "estimate"] == pytest.approx(fit.params[1], abs=1e-10)
    assert t.loc["complete_covariate", "se"] == pytest.approx(fit.bse[1], rel=1e-8)
    with pytest.raises(LocalizedError) as exc:
        M.missing_covariates(y, d, x1, np.full(len(y), np.nan))
    assert exc.value.msg.key == "err.miss_covariates"


def test_locale_keys_and_references():
    en, fr = (json.loads((LOCALES / f"{lang}.json").read_text(encoding="utf-8")) for lang in ("en", "fr"))
    keys = [k for k in en if k.startswith(("spat.", "miss.", "err.spat", "err.miss"))]
    assert len(keys) > 60 and all(k in fr for k in keys)
    for m in ("spatial_interference", "missing_data"):
        assert all(item.split(":")[0] in REFERENCES for item in METHOD_REFERENCES[m])


def test_sections_on_the_rct_page():
    from test_methods_page_tools import _app_with_result
    at = _app_with_result("rct")
    assert not at.exception, [e.message for e in at.exception]
    labels = [e.label for e in at.expander]
    assert any("Spatial interference" in v for v in labels) and any("Missing data" in v for v in labels)
    assert any("Zhao" in c.value for c in at.caption)
