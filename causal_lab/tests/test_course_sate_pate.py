"""SATE and PATE (course lecture 5): estimators/sate_pate.py."""
import json
from pathlib import Path

import numpy as np
import pytest
import statsmodels.api as sm

from causal_lab.estimators import sate_pate as S
from causal_lab.utils.i18n import LocalizedError
from causal_lab.utils.references import METHOD_REFERENCES, REFERENCES

LOCALES = Path(__file__).resolve().parents[1] / "locales"


def _experiment(n=60, n1=25, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2))
    d = np.zeros(n)
    d[rng.choice(n, n1, replace=False)] = 1
    y = x @ [1.0, -0.5] + d * (1 + x[:, 0]) + rng.normal(size=n)
    return y, d, x


def test_neyman_equals_hc2():
    y, d, _ = _experiment()
    fit = sm.OLS(y, sm.add_constant(d)).fit(cov_type="HC2")
    v = S.variance_estimates(y, d)
    assert v["estimate"] == pytest.approx(fit.params[1], abs=1e-12)
    assert v["neyman"] == pytest.approx(fit.bse[1] ** 2, rel=1e-10)


def test_lin_equals_the_interacted_hc2_regression():
    y, d, x = _experiment(seed=3)
    xc = x - x.mean(axis=0)
    fit = sm.OLS(y, sm.add_constant(np.column_stack([d, xc, d[:, None] * xc]))).fit(cov_type="HC2")
    b, se = S.lin_hc2(y, d, x)
    assert b == pytest.approx(fit.params[1], abs=1e-12) and se == pytest.approx(fit.bse[1], rel=1e-10)


def test_comonotone_covariance():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=9), rng.exponential(size=9)
    direct = np.mean(np.sort(a) * np.sort(b)) - a.mean() * b.mean()
    assert S.comonotone_cov(a, b) == pytest.approx(direct, abs=1e-12)
    assert S.comonotone_cov(np.repeat(a, 2), np.repeat(b, 3)) == pytest.approx(direct, abs=1e-12)
    assert S.comonotone_cov(a, b) >= np.cov(a, b, ddof=0)[0, 1] - 1e-12   # no coupling has a larger covariance


def test_variance_ordering():
    for seed in range(10):
        v = S.variance_estimates(*_experiment(seed=seed)[:2])
        assert v["neyman"] >= v["corr1"] >= v["agl"] >= 0


def test_design_variance_is_exact_and_neyman_unbiased_for_constant_effects():
    r = S.simulate(S.SatePateConfig(population=2000, n=100, heterogeneity=0, draws=1500))
    v = r.variances.set_index("component")
    assert v.loc["sampling", "theory"] == pytest.approx(0, abs=1e-12)
    assert v.loc["total", "simulated"] == pytest.approx(v.loc["total", "theory"], rel=0.1)
    c = r.coverage.set_index("estimator")
    assert c.loc["neyman", "mean_variance"] == pytest.approx(v.loc["total", "theory"], rel=0.05)


def test_sampling_variance_and_finite_population_total():
    r = S.simulate(S.SatePateConfig(population=400, n=200, heterogeneity=2, draws=1500))
    v = r.variances.set_index("component")
    assert v.loc["sampling", "simulated"] == pytest.approx(v.loc["sampling", "theory"], rel=0.15)
    assert v.loc["total", "theory"] < v.loc["total_infinite", "theory"]
    full = S.simulate(S.SatePateConfig(population=200, n=200, draws=200))
    assert np.allclose(full.sates, full.pate)                      # the sample is the population


def test_errors():
    with pytest.raises(LocalizedError) as exc:
        S.variance_estimates([1, 2, 3], [1, 0, 0])
    assert exc.value.msg.key == "err.sate_arms"
    with pytest.raises(LocalizedError) as exc:
        S.simulate(S.SatePateConfig(population=100, n=200))
    assert exc.value.msg.key == "err.sate_sizes"


def test_sample_table_rows():
    y, d, x = _experiment()
    assert list(S.sample_table(y, d)["variance"]) == ["neyman", "corr1", "agl"]
    assert list(S.sample_table(y, d, x)["variance"])[-1] == "lin_hc2"


def test_locale_keys_and_references():
    en, fr = (json.loads((LOCALES / f"{lang}.json").read_text(encoding="utf-8")) for lang in ("en", "fr"))
    keys = [k for k in en if k.startswith(("sate.", "err.sate"))]
    assert len(keys) > 40 and all(k in fr for k in keys)
    assert en["sate.validation"] != "TBD" and fr["sate.validation"] != "TBD"
    assert all(item.split(":")[0] in REFERENCES for item in METHOD_REFERENCES["sate_pate"])


def test_section_on_the_rct_page():
    from test_methods_page_tools import _app_with_result
    at = _app_with_result("rct")
    assert any("SATE" in e.label for e in at.expander)
    assert any("Aronow" in c.value for c in at.caption)
