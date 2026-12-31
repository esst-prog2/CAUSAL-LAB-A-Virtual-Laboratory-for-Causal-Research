"""Power of a DiD design (course lecture 12): estimators/did_power.py."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

from causal_lab.estimators import did_power as P
from causal_lab.utils.i18n import LocalizedError
from causal_lab.utils.references import METHOD_REFERENCES, REFERENCES

LOCALES = Path(__file__).resolve().parents[1] / "locales"


def _panel(seed=1, n1=5, n0=7, m=3, r=4):
    rng = np.random.default_rng(seed)
    n, t = n1 + n0, m + r
    tr = np.r_[np.ones(n1, bool), np.zeros(n0, bool)]
    y = rng.normal(size=(n, t)) + 3 * rng.normal(size=(n, 1)) + 0.2 * np.arange(t)
    d = np.outer(tr, np.r_[np.zeros(m), np.ones(r)])
    df = pd.DataFrame(dict(y=y.ravel(), d=d.ravel(), unit=np.repeat(np.arange(n), t), t=np.tile(np.arange(t), n)))
    return y, tr, df, m, r


@pytest.mark.parametrize("seed", [1, 2])
def test_twfe_equals_collapsed_did_and_cr1(seed):
    y, tr, df, m, r = _panel(seed)
    fit = smf.ols("y ~ d + C(unit) + C(t)", df).fit(cov_type="cluster", cov_kwds=dict(groups=df["unit"]))
    delta = y @ P._contrast(m, r)
    assert fit.params["d"] == pytest.approx(delta[tr].mean() - delta[~tr].mean(), abs=1e-12)
    assert fit.bse["d"] == pytest.approx(float(P.twfe_cr1_se(delta, tr, m + r)), rel=1e-12)


def test_contrast_variance_matches_brute_force():
    rng = np.random.default_rng(0)
    m, r, rho = 3, 2, 0.6
    e = np.empty((200000, m + r))
    e[:, 0] = rng.standard_normal(len(e))
    for t in range(1, m + r):
        e[:, t] = rho * e[:, t - 1] + np.sqrt(1 - rho ** 2) * rng.standard_normal(len(e))
    assert np.var(e @ P._contrast(m, r)) == pytest.approx(P.contrast_variance(m, r, 1.0, rho), rel=0.02)
    assert P.contrast_variance(2, 3, 2.0, 0.0) == pytest.approx(4 * (1 / 2 + 1 / 3))


def test_mde_and_power():
    cfg = P.DidPowerConfig()
    se = P.analytic_se(cfg)
    d = P.mde(se, 0.05, 0.8)
    assert float(P.power_at(d, se, 0.05)) == pytest.approx(0.8, abs=0.001)
    assert float(P.power_at(0.0, se, 0.05)) == pytest.approx(0.05)


def test_simulation_agrees_with_analytic():
    r = P.simulate(P.DidPowerConfig(sims=1000))
    a = dict(zip(r.analytic["quantity"], r.analytic["value"]))
    assert r.sd_estimate == pytest.approx(a["se"], rel=0.08)
    sim = r.simulation.set_index("method")
    assert list(sim.index) == list(P.METHODS)
    assert sim.loc["cr1_t", "size"] < 0.08 and sim.loc["cr1_normal", "coverage"] > 0.9
    assert sim.loc["cr1_normal", "power"] == pytest.approx(a["power"], abs=0.06)


def test_design_table():
    t = P.design_table(P.DidPowerConfig(), units=(20, 200), periods=(2, 10))
    assert len(t) == 4
    assert (t.query("units == 200")["mde"].to_numpy() < t.query("units == 20")["mde"].to_numpy()).all()


def test_errors():
    with pytest.raises(LocalizedError) as exc:
        P.simulate(P.DidPowerConfig(units=3))
    assert exc.value.msg.key == "err.dpow_design"
    with pytest.raises(LocalizedError) as exc:
        P.analytic_se(P.DidPowerConfig(rho=1.0))
    assert exc.value.msg.key == "err.dpow_design"
    with pytest.raises(LocalizedError) as exc:
        P.simulate(P.DidPowerConfig(power=1.0))
    assert exc.value.msg.key == "err.dpow_levels"
    with pytest.raises(LocalizedError) as exc:
        P.simulate(P.DidPowerConfig(sims=5))
    assert exc.value.msg.key == "err.dpow_sims"


def test_locale_keys_and_references():
    en, fr = (json.loads((LOCALES / f"{lang}.json").read_text(encoding="utf-8")) for lang in ("en", "fr"))
    keys = [k for k in en if k.startswith(("dpow.", "err.dpow"))]
    assert len(keys) > 35 and all(k in fr for k in keys)
    assert all(item.split(":")[0] in REFERENCES for item in METHOD_REFERENCES["did_power"])


def test_section_on_the_did_page():
    from streamlit.testing.v1 import AppTest
    from causal_lab.utils.i18n import t
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=300).run()
    at.sidebar.radio(key="page").set_value("virtual_lab").run()
    next(b for b in at.button if b.label == t("virtual.generate", "en")).click().run()
    at.sidebar.radio(key="page").set_value("estimation").run()
    assert not at.exception, [e.message for e in at.exception]
    assert t("dpow.title", "en") in [e.label for e in at.expander]
    assert any("Burlig" in c.value for c in at.caption)
