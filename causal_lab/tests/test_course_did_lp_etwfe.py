"""Extended TWFE, LP-DiD and matched DiD (course lecture 13)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from causal_lab.estimators import did_lp_etwfe as E
from causal_lab.estimators import matched_did as M
from causal_lab.estimators.imputation_did import imputation_did
from causal_lab.estimators.staggered_did import estimate_staggered_did
from causal_lab.simulation_engine.dgp import VirtualWorldConfig, generate
from causal_lab.utils.i18n import LocalizedError
from causal_lab.utils.references import METHOD_REFERENCES, REFERENCES

LOCALES = Path(__file__).resolve().parents[1] / "locales"


def _staggered(seed=0):
    cfg = VirtualWorldConfig()
    cfg.staggered_adoption = True
    cfg.seed = seed
    return generate(cfg)[0]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_etwfe_equals_the_imputation_estimator(seed):
    df = _staggered(seed)
    r, imp = E.etwfe(df), imputation_did(df)
    assert r.att == pytest.approx(imp.att, abs=1e-10)
    es = r.event_study.set_index("rel_period")["estimate"]
    ies = imp.event_study.set_index("horizon")["estimate"]
    common = es.index.intersection(ies.index)
    assert len(common) > 3 and np.allclose(es[common], ies[common], atol=1e-10)


def test_etwfe_cohort_dummies_equal_unit_fixed_effects():
    df = _staggered(3)
    first = df[df.D == 1].groupby("unit")["period"].min()
    data = df.assign(g=df["unit"].map(first).fillna(np.inf))
    data = data[data["g"] > data["period"].min()]
    cell = np.where(data["period"] >= data["g"], data["g"].astype(str) + "_" + data["period"].astype(str), "none")
    fe_dummies = pd.get_dummies(pd.DataFrame({"u": data["unit"].astype(str), "t": data["period"].astype(str)}),
                                drop_first=True, dtype=float)
    cells = pd.get_dummies(pd.Series(cell, index=data.index), prefix="c", dtype=float).drop(columns="c_none")
    x = pd.concat([fe_dummies, cells], axis=1)                      # every treated cell has its own dummy
    fe = sm.OLS(data["Y"].to_numpy(), sm.add_constant(x)).fit()
    c_cols = [c for c in x.columns if c.startswith("c_")]
    sizes = data[data["period"] >= data["g"]].groupby(cell[data["period"].to_numpy() >= data["g"].to_numpy()])["unit"].nunique()
    att = sum(fe.params[c] * sizes[c[2:]] for c in c_cols) / sizes[[c[2:] for c in c_cols]].sum()
    assert E.etwfe(df).att == pytest.approx(att, abs=1e-8)


@pytest.mark.parametrize("seed", [0, 4])
def test_reweighted_lp_did_equals_callaway_santanna_not_yet_treated(seed):
    df = _staggered(seed)
    lp = E.lp_did(df, reweight=True).event_study.set_index("rel_period")["estimate"]
    cs = estimate_staggered_did(df, comparison="not_yet_treated").event_study.set_index("rel_period")["estimate"]
    common = lp.index.intersection(cs.index)
    assert len(common) > 5 and np.allclose(lp[common], cs[common], atol=1e-10)


def test_lp_did_horizon_by_hand():
    df = _staggered(5)
    y = df.pivot_table(index="unit", columns="period", values="Y")
    first = df[df.D == 1].groupby("unit")["period"].min().reindex(y.index).fillna(np.inf).to_numpy()
    periods = list(y.columns)
    rows = []
    for ti in range(1, len(periods) - 2):
        t = periods[ti]
        new, clean = first == t, first > periods[ti + 2]
        for i in np.flatnonzero(new | clean):
            rows.append((y.iloc[i, ti + 2] - y.iloc[i, ti - 1], float(new[i]), t))
    s = pd.DataFrame(rows, columns=["dy", "d", "t"])
    fit = sm.OLS(s.dy, sm.add_constant(pd.concat([s.d, pd.get_dummies(s.t, drop_first=True, dtype=float)], axis=1))).fit()
    lp = E.lp_did(df).event_study.set_index("rel_period")
    assert lp.loc[2, "estimate"] == pytest.approx(fit.params["d"], abs=1e-10)


def test_constant_effect_recovered_without_noise():
    rng = np.random.default_rng(0)
    rows = []
    for i in range(60):
        g = [3, 5, np.inf][i % 3]
        a = rng.normal()
        for t in range(8):
            rows.append((i, t, float(t >= g), a + 0.3 * t + 2.0 * (t >= g)))
    df = pd.DataFrame(rows, columns=["unit", "period", "D", "Y"])
    for r in (E.etwfe(df), E.lp_did(df), E.lp_did(df, reweight=True)):
        assert r.att == pytest.approx(2.0, abs=1e-9)


# ---------------------------------------------------------------- matched DiD
def test_matched_event_study_is_the_mean_within_pair_did():
    y, t, x, _ = M.matched_world(M.MatchedWorldConfig(treated=20, controls=60, seed=1))
    r = M.matched_did(y, t, 4, x, "covariate")
    ti, ci = np.flatnonzero(t), np.flatnonzero(~t)
    m = ci[M._match(x[ti, None], x[ci, None])]
    assert len(set(m)) == len(m)                                    # without replacement
    k2 = ((y[ti, 6] - y[ti, 3]) - (y[m, 6] - y[m, 3])).mean()
    assert r.event_study.set_index("rel_period").loc[2, "estimate"] == pytest.approx(k2, abs=1e-12)


def test_regression_to_the_mean_when_matching_on_pre_outcomes():
    est = {k: [] for k in M.MATCH_ON}
    for s in range(30):
        y, t, x, _ = M.matched_world(M.MatchedWorldConfig(trend_on_x=0.0, seed=s))
        for k in M.MATCH_ON:
            est[k].append(M.matched_did(y, t, 4, x, k).att)
    assert abs(np.mean(est["none"]) - 1) < 0.1 and abs(np.mean(est["covariate"]) - 1) < 0.1
    assert np.mean(est["pre_outcome"]) - 1 > 0.2


def test_matched_errors():
    y, t, x, _ = M.matched_world(M.MatchedWorldConfig(treated=10, controls=10))
    with pytest.raises(LocalizedError) as exc:
        M.matched_did(y[:15], t[:15], 4, x[:15], "covariate")
    assert exc.value.msg.key == "err.mdid_controls"
    with pytest.raises(LocalizedError) as exc:
        M.matched_did(y, t, 4, None, "covariate")
    assert exc.value.msg.key == "err.mdid_match_on"
    with pytest.raises(LocalizedError) as exc:
        M.matched_did(y, t, 0, x, "none")
    assert exc.value.msg.key == "err.mdid_event"


# ---------------------------------------------------------------- texts, references, page
def test_locale_keys_and_references():
    en, fr = (json.loads((LOCALES / f"{lang}.json").read_text(encoding="utf-8")) for lang in ("en", "fr"))
    keys = [k for k in en if k.startswith(("lpe.", "mdid.", "err.mdid", "est.did_lp", "est.did_etwfe"))]
    assert len(keys) > 40 and all(k in fr for k in keys)
    for k in ("lpe.validation", "mdid.validation"):
        assert en[k] != "TBD" and fr[k] != "TBD"
    for m in ("did_lp_etwfe", "matched_did"):
        assert all(item.split(":")[0] in REFERENCES for item in METHOD_REFERENCES[m])


def test_the_did_page_shows_the_new_estimators():
    from streamlit.testing.v1 import AppTest
    from causal_lab.utils.i18n import t
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=300).run()
    at.sidebar.radio(key="page").set_value("virtual_lab").run()
    next(b for b in at.button if b.label == t("virtual.generate", "en")).click().run()
    at.sidebar.radio(key="page").set_value("estimation").run()
    assert not at.exception, [e.message for e in at.exception]
    labels = [e.label for e in at.expander]
    assert t("mdid.title", "en") in labels and t("lpe.title", "en") in labels
    assert any("Daw" in c.value for c in at.caption)
