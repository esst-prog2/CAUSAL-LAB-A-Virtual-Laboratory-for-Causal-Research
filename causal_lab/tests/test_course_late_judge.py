"""LATE tests and judge designs (course lecture 10): estimators/late_tests.py, estimators/judge_iv.py."""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from linearmodels.iv import IV2SLS

from causal_lab.estimators import judge_iv as J
from causal_lab.estimators import late_tests as T
from causal_lab.utils.i18n import LocalizedError
from causal_lab.utils.references import METHOD_REFERENCES, REFERENCES

LOCALES = Path(__file__).resolve().parents[1] / "locales"
warnings.filterwarnings("ignore")


def _late(**kw):
    return T.late_test_world(T.LateTestWorldConfig(**kw))[0]


def _judge(**kw):
    return J.judge_world(J.JudgeWorldConfig(**kw))[0]


# ---------------------------------------------------------------- Kitagawa
def test_interval_probabilities_match_brute_force():
    rng = np.random.default_rng(0)
    y, d = rng.normal(size=300), rng.binomial(1, 0.4, 300)
    grid = np.quantile(y, np.linspace(0, 1, 9))
    p = T._interval_probs(y, d, grid)
    for a in range(len(grid)):
        for b in range(a, len(grid)):
            inside = (y >= grid[a]) & (y <= grid[b])
            assert p[0, a, b] == pytest.approx(np.mean(inside & (d == 1)), abs=1e-12)
            assert p[1, a, b] == pytest.approx(np.mean(inside & (d == 0)), abs=1e-12)


def test_kitagawa_statistic_is_the_weighted_largest_violation():
    df = _late(n=800, defiers=0.2, compliers=0.4, seed=3)
    y, d, z = df.Y.to_numpy(), df.D.to_numpy(), df.Z.to_numpy()
    grid = np.unique(np.quantile(y, np.linspace(0, 1, 15)))
    n1, n0 = (z == 1).sum(), (z == 0).sum()
    lam, best = n1 / len(z), 0.0
    for a in range(len(grid)):
        for b in range(a, len(grid)):
            inside = (y >= grid[a]) & (y <= grid[b])
            for dv, sign in ((1, -1), (0, 1)):
                p1 = np.sum(inside[z == 1] & (d[z == 1] == dv)) / n1
                p0 = np.sum(inside[z == 0] & (d[z == 0] == dv)) / n0
                sigma = np.sqrt(lam * p1 * (1 - p1) + (1 - lam) * p0 * (1 - p0))
                best = max(best, sign * (p1 - p0) / max(1.0, sigma))
    stat = T._kitagawa_stat(y, d, z, grid, 1.0)
    assert stat == pytest.approx(np.sqrt(n1 * n0 / len(z)) * best, rel=1e-12)


def test_kitagawa_rejects_defiers_and_direct_effects_but_not_a_valid_instrument():
    assert T.kitagawa_test(*_late(seed=1)[["Y", "D", "Z"]].T.values, draws=99)["p_value"] > 0.05
    for kw in (dict(defiers=0.2, compliers=0.4), dict(exclusion_violation=2.5)):
        df = _late(seed=1, **kw)
        assert T.kitagawa_test(df.Y, df.D, df.Z, draws=99)["p_value"] < 0.05


# ---------------------------------------------------------------- Huber-Mellace
def test_huber_mellace_moments_by_hand():
    df = _late(n=1500, seed=4)
    y, d, z = df.Y.to_numpy(), df.D.to_numpy(), df.Z.to_numpy()
    p1, p0 = d[z == 1].mean(), d[z == 0].mean()
    y11 = np.sort(y[(d == 1) & (z == 1)])
    k = int(round(p0 / p1 * len(y11)))
    always = y[(d == 1) & (z == 0)].mean()
    theta = T._hm_moments(y, d, z)
    assert theta[0] == pytest.approx(y11[:k].mean() - always, abs=1e-12)
    assert theta[1] == pytest.approx(always - y11[-k:].mean(), abs=1e-12)


def test_huber_mellace_joint_is_bonferroni_and_detects_a_direct_effect():
    df = _late(seed=2)
    t = T.huber_mellace_test(df.Y, df.D, df.Z, draws=99).set_index("moment")
    assert t.loc["joint", "p_value"] == pytest.approx(min(1, 4 * t["p_value"].iloc[:4].min()))
    assert t.loc["joint", "p_value"] > 0.05
    bad = _late(seed=2, exclusion_violation=2.5)
    assert T.huber_mellace_test(bad.Y, bad.D, bad.Z, draws=99).set_index("moment").loc["joint", "p_value"] < 0.05


def test_late_errors():
    df = _late(n=500, seed=1)
    with pytest.raises(LocalizedError) as exc:
        T.kitagawa_test(df.Y, df.D, df.Z * 2)
    assert exc.value.msg.key == "err.compliers_binary"
    with pytest.raises(LocalizedError) as exc:
        T.huber_mellace_test(df.Y, df.D, 1 - df.Z)
    assert exc.value.msg.key == "err.compliers_share"
    with pytest.raises(LocalizedError) as exc:
        T.late_test_world(T.LateTestWorldConfig(compliers=0.7, always_takers=0.4))
    assert exc.value.msg.key == "err.bp_shares"


# ---------------------------------------------------------------- judges
def test_leave_one_out_leniency():
    d = np.array([1, 0, 1, 1, 0, 0.0])
    q = np.array([0, 0, 0, 1, 1, 1])
    assert J.leave_one_out_leniency(d, q) == pytest.approx([0.5, 1, 0.5, 0, 0.5, 0.5])


@pytest.mark.parametrize("kw", [dict(judges=30), dict(judges=40, locations=8)])
def test_closed_form_equals_the_dense_regressions(kw):
    df = _judge(n=2000, **kw)
    loc = "location" if kw.get("locations") else None
    r = J.judge_iv(df, "Y", "D", "judge", loc, ["X", "W"])
    e = r.estimates.set_index("estimator")
    w = pd.get_dummies(df[loc]).astype(float) if loc else pd.DataFrame({"c": np.ones(len(df))})
    z = pd.get_dummies(df.judge).astype(float)
    first = set(np.atleast_1d(df.groupby(loc).judge.transform("min").unique() if loc else df.judge.min()))
    z = z[[c for c in z.columns if c not in first]]
    tsls = IV2SLS(df.Y, w, df.D, z).fit(cov_type="robust")
    assert e.loc["tsls_dummies", "estimate"] == pytest.approx(tsls.params["D"], abs=1e-10)
    assert e.loc["tsls_dummies", "se"] == pytest.approx(tsls.std_errors["D"], abs=1e-10)
    full, red = sm.OLS(df.D, pd.concat([w, z], axis=1)).fit(), sm.OLS(df.D, w).fit()
    f = ((red.ssr - full.ssr) / z.shape[1]) / (full.ssr / full.df_resid)
    assert r.first_stage_f == pytest.approx(f, rel=1e-10)
    y, d, wm = df.Y.to_numpy(), df.D.to_numpy(float), w.to_numpy()
    jive = J._robust_iv(y, d, wm, J._loo_fit(pd.concat([w, z], axis=1).to_numpy(), d))
    assert e.loc["leniency_loo", "estimate"] == pytest.approx(jive[0], abs=1e-10)
    inst = J._loo_fit(pd.concat([w, z], axis=1).to_numpy(), d) - J._loo_fit(wm, d)
    assert e.loc["ujive", "estimate"] == pytest.approx(inst @ y / (inst @ d), abs=1e-10)


def test_crossed_judges_report_jive_separately():
    df = _judge(n=2000, judges=30)
    df["location"] = np.random.default_rng(0).integers(0, 4, len(df))
    rows = set(J.judge_iv(df, "Y", "D", "judge", "location").estimates["estimator"])
    assert rows == {"ols", "tsls_dummies", "leniency_loo", "jive", "ujive"}


def test_many_judges_bias_2sls_towards_ols_not_the_jackknife():
    e = J.judge_iv(_judge(judges=500), "Y", "D", "judge").estimates.set_index("estimator")["estimate"]
    assert e["ols"] > e["tsls_dummies"] > 1.8                # 2SLS with dummies pulled far towards OLS (about 3)
    assert abs(e["leniency_loo"] - 1) < 0.5 and abs(e["ujive"] - 1) < 0.5


def test_monotonicity_check_flags_rank_reversal_only():
    ok = J.judge_iv(_judge(), "Y", "D", "judge", None, ["X", "W"])
    assert (ok.monotonicity["p_negative"] > 0.05).all()
    bad = J.judge_iv(_judge(rank_reversal=1.0), "Y", "D", "judge", None, ["X", "W"])
    assert (bad.monotonicity["p_negative"] < 0.05).any()
    assert set(ok.balance["covariate"]) == {"X", "W"}


def test_judge_errors():
    df = _judge(n=600, judges=3)
    with pytest.raises(LocalizedError) as exc:
        J.judge_iv(df[df.judge < 2], "Y", "D", "judge")
    assert exc.value.msg.key == "err.judge_few"
    with pytest.raises(LocalizedError) as exc:
        J.judge_world(J.JudgeWorldConfig(judges=4, locations=5))
    assert exc.value.msg.key == "err.judge_few"


# ---------------------------------------------------------------- texts, references, page
def test_locale_keys_and_references():
    en, fr = (json.loads((LOCALES / f"{lang}.json").read_text(encoding="utf-8")) for lang in ("en", "fr"))
    keys = [k for k in en if k.startswith(("late.", "judge.", "err.judge"))]
    assert len(keys) > 60 and all(k in fr for k in keys)
    for k in ("late.validation", "judge.validation"):
        assert en[k] != "TBD" and fr[k] != "TBD"
    for method in ("late_tests", "judge_iv"):
        assert all(item.split(":")[0] in REFERENCES for item in METHOD_REFERENCES[method])


def test_sections_on_the_iv_page():
    from test_methods_page_tools import _app_with_result
    at = _app_with_result("iv")
    labels = [e.label for e in at.expander]
    assert any("Kitagawa" in lab for lab in labels) and any("UJIVE" in lab for lab in labels)
    assert any("Kitagawa" in c.value for c in at.caption)
    assert any("Goldsmith-Pinkham" in c.value for c in at.caption)
