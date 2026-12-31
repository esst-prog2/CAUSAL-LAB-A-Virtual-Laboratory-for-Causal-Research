"""Partially pooled synthetic control for staggered adoption (course lecture 15): estimators/pooled_sc.py."""
import json
from pathlib import Path

import numpy as np
import pytest

from causal_lab.estimators import pooled_sc as P
from causal_lab.estimators.sdid import project_simplex
from causal_lab.estimators.staggered_did import _wide
from causal_lab.utils.i18n import LocalizedError
from causal_lab.utils.references import METHOD_REFERENCES, REFERENCES

LOCALES = Path(__file__).resolve().parents[1] / "locales"


def test_masked_projection_matches_the_simplex_projection():
    rng = np.random.default_rng(0)
    v, m = rng.normal(size=(6, 9)), rng.random((6, 9)) > 0.3
    m[:, 0] = True
    g = P._project_rows(v, m)
    for i in range(6):
        assert np.allclose(g[i][m[i]], project_simplex(v[i][m[i]])) and (g[i][~m[i]] == 0).all()


def test_solver_meets_the_kkt_conditions_whatever_the_warm_start():
    df, _ = P.pooled_world(P.PooledWorldConfig(seed=42))
    y, periods, first, _ = _wide(df, "Y", "unit", "period", "D")
    pr = P._problem(y, periods, first, 4, 3, True)
    cs, cp = P._imbalance(pr, P._solve(pr, 0.0, 1.0, 1.0))
    for nu in (0.0, cp / cs, 1.0):
        ws, wp = (1 - nu) / cs ** 2, nu / cp ** 2
        g = P._solve(pr, nu, cs, cp)
        assert np.allclose(g.sum(axis=1), 1) and (g >= 0).all() and (g[~pr.mask] == 0).all()
        # fixed point of the projected gradient step: no feasible descent direction left
        assert np.abs(P._project_rows(g - P._gradient(pr, g, ws, wp), pr.mask) - g).max() < 1e-8
        assert np.abs(P._solve(pr, nu, cs, cp, iters=30) - g).max() < 1e-9


def test_uniform_weights_with_intercept_are_a_two_period_did():
    df, _ = P.pooled_world(P.PooledWorldConfig(donors=12, treated=4, seed=3))
    y, periods, first, _ = _wide(df, "Y", "unit", "period", "D")
    r = P.pooled_sc(df, lags=4, horizons=2, jackknife=False, frontier=False)
    did = r.event.query("estimator == 'did'").set_index("k")["estimate"]
    taus = {k: [] for k in range(3)}
    for j in np.flatnonzero(np.isfinite(first)):
        t0 = int(np.searchsorted(periods, first[j]))
        donors = np.flatnonzero(~np.isfinite(first) | (first > periods[min(t0 + 2, len(periods) - 1)]))
        pre = y[:, t0 - 4:t0].mean(axis=1)
        for k in range(3):
            taus[k].append((y[j, t0 + k] - pre[j]) - (y[donors, t0 + k] - pre[donors]).mean())
    assert did.to_numpy() == pytest.approx([np.mean(taus[k]) for k in range(3)])


def test_pooling_trades_unit_fit_for_the_fit_of_the_average():
    df, _ = P.pooled_world(P.PooledWorldConfig(seed=1))
    r = P.pooled_sc(df, lags=6, horizons=3, jackknife=False)
    t = r.table.set_index("estimator")
    assert t.loc["pooled", "q_pool"] <= t.loc["partial", "q_pool"] + 1e-6 <= t.loc["separate", "q_pool"] + 2e-6
    assert t.loc["separate", "q_sep"] <= t.loc["partial", "q_sep"] + 1e-6
    assert t.loc["did", "q_pool"] > t.loc["partial", "q_pool"]
    assert 0 <= r.nu_default <= 1 and r.frontier["nu"].tolist() == pytest.approx(np.linspace(0, 1, 6))
    assert r.frontier["q_pool"].is_monotonic_decreasing


def test_partial_pooling_beats_did_when_parallel_trends_fail():
    err_did, err_part = [], []
    for s in range(6):
        df, truth = P.pooled_world(P.PooledWorldConfig(selection=1.5, seed=100 + s))
        t = P.pooled_sc(df, lags=8, horizons=4, jackknife=False, frontier=False).table.set_index("estimator")["att"]
        err_did.append(t["did"] - truth)
        err_part.append(t["partial"] - truth)
    assert np.mean(err_did) > 0.3 and abs(np.mean(err_part)) < np.mean(err_did) / 2


def test_errors():
    with pytest.raises(LocalizedError) as exc:
        P.pooled_world(P.PooledWorldConfig(treated=1))
    assert exc.value.msg.key == "err.psc_design"
    df, _ = P.pooled_world(P.PooledWorldConfig(donors=5, treated=3, seed=2))
    with pytest.raises(LocalizedError) as exc:
        P.pooled_sc(df[df["unit"] >= 5], jackknife=False, frontier=False)      # treated units only: no donors
    assert exc.value.msg.key == "err.psc_no_donors"


def test_locale_keys_and_references():
    en, fr = (json.loads((LOCALES / f"{lang}.json").read_text(encoding="utf-8")) for lang in ("en", "fr"))
    keys = [k for k in en if k.startswith(("psc.", "err.psc"))]
    assert len(keys) > 35 and all(k in fr for k in keys)
    assert "PENDING" not in en["psc.validation"] + fr["psc.validation"]
    assert all(item.split(":")[0] in REFERENCES for item in METHOD_REFERENCES["pooled_sc"])


def test_the_did_page_computes_on_demand():
    from streamlit.testing.v1 import AppTest
    from causal_lab.utils.i18n import t
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=600).run()
    at.sidebar.radio(key="page").set_value("virtual_lab").run()
    at.checkbox(key="world_staggered").check().run()
    next(b for b in at.button if b.label == t("virtual.generate", "en")).click().run()
    at.sidebar.radio(key="page").set_value("estimation").run()
    at.toggle(key="psc_run").set_value(True).run()
    assert not at.exception, [e.message for e in at.exception]
    assert any(c.value.startswith("True average effect") for c in at.caption)
    assert sum(c.value.endswith("default nu = " + c.value.split("default nu = ")[-1]) for c in at.caption
               if "default nu" in c.value) == 2                                    # page panel and simulated world
