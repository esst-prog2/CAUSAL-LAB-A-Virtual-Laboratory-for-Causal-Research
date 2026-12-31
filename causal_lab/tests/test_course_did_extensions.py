"""Bracketing and continuous-dose DiD (course lecture 12): estimators/did_bracketing.py, estimators/did_continuous.py."""
import json
from pathlib import Path

import numpy as np
import pytest
import statsmodels.api as sm

from causal_lab.estimators import did_bracketing as B
from causal_lab.estimators import did_continuous as C
from causal_lab.utils.i18n import LocalizedError
from causal_lab.utils.references import METHOD_REFERENCES, REFERENCES

LOCALES = Path(__file__).resolve().parents[1] / "locales"


def _bracket(**kw):
    return B.bracket_world(B.BracketWorldConfig(**kw))


# ---------------------------------------------------------------- bracketing
def test_did_is_the_difference_in_mean_changes():
    df, _ = _bracket(units=30, seed=1)
    r = B.bracketing(df, 4)
    w = df.pivot_table(index=["unit", "group"], columns="period", values="Y").reset_index()
    w["dY"] = w[[4, 5]].mean(axis=1) - w[[0, 1, 2, 3]].mean(axis=1)
    t, a = w.loc[w.group == "treated", "dY"], w.loc[w.group == "a", "dY"]
    row = r.estimates.set_index("control").loc["a"]
    assert row["estimate"] == pytest.approx(t.mean() - a.mean(), abs=1e-12)
    assert row["se"] == pytest.approx(np.sqrt(t.var() / len(t) + a.var() / len(a)), abs=1e-12)
    assert r.bounds == (min(r.estimates["estimate"]), max(r.estimates["estimate"]))
    assert r.ci == (min(r.estimates["ci_low"]), max(r.estimates["ci_high"]))


def test_pre_checks_are_placebo_dids_on_consecutive_periods():
    df, _ = _bracket(units=30, seed=2)
    r = B.bracketing(df, 4)
    one = B.bracketing(df[df.period.isin([1, 2])], 2).estimates.set_index("control")["estimate"]
    row = r.pre_checks.set_index("period").loc[2]
    assert row["did_a"] == pytest.approx(one["a"], abs=1e-12) and row["did_b"] == pytest.approx(one["b"], abs=1e-12)
    assert len(r.pre_checks) == 3


def test_population_dids_follow_the_exposures():
    _, t = _bracket(units=5000, seed=3)
    df, _ = _bracket(units=5000, seed=3)
    r = B.bracketing(df, 4).estimates.set_index("control")["estimate"]
    assert r["a"] == pytest.approx(t["tau_a"], abs=0.1) and r["b"] == pytest.approx(t["tau_b"], abs=0.1)
    assert min(t["tau_a"], t["tau_b"]) <= t["att"] <= max(t["tau_a"], t["tau_b"])
    assert not _bracket(exposure_treated=1.5)[1]["brackets"]


def test_bracket_errors():
    df, _ = _bracket(units=5)
    with pytest.raises(LocalizedError) as exc:
        B.bracketing(df[df.group != "b"], 4)
    assert exc.value.msg.key == "err.bracket_groups"
    with pytest.raises(LocalizedError) as exc:
        B.bracketing(df, 0)
    assert exc.value.msg.key == "err.bracket_periods"


# ---------------------------------------------------------------- continuous dose
def _dose(**kw):
    return C.continuous_world(C.ContinuousWorldConfig(**kw))


def test_bins_and_att_o_are_differences_in_means():
    df, _ = _dose(n=1500, seed=4)
    r = C.continuous_did(df.dose, df.dY, draws=5)
    y0 = df.dY[df.dose == 0]
    treated = df[df.dose > 0]
    assert r.summary.set_index("quantity").loc["att_o", "estimate"] == pytest.approx(treated.dY.mean() - y0.mean())
    first = r.bins.iloc[0]
    inbin = treated[(treated.dose >= first["dose_low"]) & (treated.dose < first["dose_high"])]
    assert first["att"] == pytest.approx(inbin.dY.mean() - y0.mean(), abs=1e-12)
    assert r.bins["n"].sum() == len(treated)


def test_twfe_is_the_ols_slope():
    df, _ = _dose(n=1000, seed=5)
    r = C.continuous_did(df.dose, df.dY, draws=5).summary.set_index("quantity")
    assert r.loc["twfe", "estimate"] == pytest.approx(sm.OLS(df.dY, sm.add_constant(df.dose)).fit().params["dose"])


def test_spline_recovers_a_linear_effect_exactly_without_noise():
    rng = np.random.default_rng(0)
    dose = np.where(rng.random(400) < 0.3, 0.0, rng.uniform(0.5, 4, 400))
    dy = 0.5 + 2 * dose
    r = C.continuous_did(dose, dy, draws=5)
    assert np.allclose(r.curve["att"], 2 * r.curve["dose"], atol=1e-8)
    assert r.summary.set_index("quantity").loc["acrt_o", "estimate"] == pytest.approx(2, abs=1e-8)


def test_slope_matches_truth_and_selection_breaks_causality():
    est, slope, causal = [], [], []
    for seed in range(20):
        df, t = _dose(selection=0.8, seed=seed)
        est.append(C.continuous_did(df.dose, df.dY, draws=2).summary.set_index("quantity").loc["acrt_o", "estimate"])
        slope.append(t["acrt_o_slope"]), causal.append(t["acrt_o_causal"])
    assert np.mean(est) == pytest.approx(np.mean(slope), abs=0.03)
    assert np.mean(slope) > 2 * np.mean(causal)
    _, t = _dose(seed=1)
    assert t["acrt_o_slope"] == pytest.approx(t["acrt_o_causal"])


def test_dose_errors():
    with pytest.raises(LocalizedError) as exc:
        C.continuous_did([-1, 0, 1], [0, 0, 0])
    assert exc.value.msg.key == "err.cdose_negative"
    with pytest.raises(LocalizedError) as exc:
        C.continuous_did(np.r_[np.zeros(3), np.ones(50)], np.zeros(53))
    assert exc.value.msg.key == "err.cdose_groups"
    with pytest.raises(LocalizedError) as exc:
        _dose(shape="cubic")
    assert exc.value.msg.key == "err.cdose_shape"


# ---------------------------------------------------------------- texts, references, page
def test_locale_keys_and_references():
    en, fr = (json.loads((LOCALES / f"{lang}.json").read_text(encoding="utf-8")) for lang in ("en", "fr"))
    keys = [k for k in en if k.startswith(("brk.", "cdose.", "err.bracket", "err.cdose"))]
    assert len(keys) > 60 and all(k in fr for k in keys)
    for k in ("brk.validation", "cdose.validation"):
        assert en[k] != "TBD" and fr[k] != "TBD"
    for m in ("did_bracketing", "did_continuous"):
        assert all(item.split(":")[0] in REFERENCES for item in METHOD_REFERENCES[m])


def test_the_did_page_shows_both_sections():
    from streamlit.testing.v1 import AppTest
    from causal_lab.utils.i18n import t
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=300).run()
    at.sidebar.radio(key="page").set_value("virtual_lab").run()
    next(b for b in at.button if b.label == t("virtual.generate", "en")).click().run()
    at.sidebar.radio(key="page").set_value("estimation").run()
    assert not at.exception, [e.message for e in at.exception]
    labels = [e.label for e in at.expander]
    assert t("brk.title", "en") in labels and t("cdose.title", "en") in labels
    assert any("Callaway" in c.value for c in at.caption)
