"""Lecture 23: attrition tests (estimators/attrition.py) and selection into records (estimators/admin_records.py)."""
import json
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from causal_lab.estimators import admin_records as K
from causal_lab.estimators import attrition as A
from causal_lab.utils.i18n import LocalizedError
from causal_lab.utils.references import METHOD_REFERENCES, REFERENCES

LOCALES = Path(__file__).resolve().parents[1] / "locales"


def test_response_rates_do_not_depend_on_selection():
    for s in (0.0, 1.0, 2.0):
        df = A.attrition_world(A.AttritionConfig(n=40000, rate_control=0.7, rate_treated=0.7, sel_control=s,
                                                 sel_treated=s, seed=3))
        assert df.groupby("d")["r"].mean().to_numpy() == pytest.approx([0.7, 0.7], abs=0.015)
        assert df.loc[df.r == 0, "y1"].isna().all() and df.loc[df.r == 1, "y1"].notna().all()


def test_mean_tests_match_direct_formulas_and_ks_matches_scipy():
    df = A.attrition_world(A.AttritionConfig(n=600, seed=1))
    summary, tests = A.attrition_tests(df.d, df.y0, df.r, permutations=19)
    t = tests.set_index("test")
    cell = lambda a, k: df.y0[(df.d == a) & (df.r == k)]
    chi_r = sum((cell(1, k).mean() - cell(0, k).mean()) ** 2
                / (cell(1, k).var(ddof=1) / len(cell(1, k)) + cell(0, k).var(ddof=1) / len(cell(0, k))) for k in (0, 1))
    assert t.loc["ivalr_mean", "statistic"] == pytest.approx(chi_r)
    a, b = cell(1, 1).to_numpy(), cell(0, 1).to_numpy()
    ks = stats.ks_2samp(a, b).statistic * np.sqrt(len(a) * len(b) / (len(a) + len(b)))
    assert A._ks(a, b) == pytest.approx(ks)
    assert summary["n"].sum() == 600
    assert 0 < t.loc["ivalr_ks", "p_value"] <= 1


def test_tests_tell_the_scenarios_apart():
    def pvals(name):
        df = A.attrition_world(A.AttritionConfig(n=6000, **A.PRESETS[name], seed=8))
        return A.attrition_tests(df.d, df.y0, df.r, permutations=99)[1].set_index("test")["p_value"]
    p = pvals("differential_rates")
    assert p["rate"] < 0.001 and p["ivalr_mean"] > 0.01 and p["ivalp_mean"] > 0.01
    p = pvals("same_selection")
    assert p["rate"] > 0.01 and p["ivalr_mean"] > 0.01 and p["ivalp_mean"] < 0.001
    p = pvals("differential_selection")
    assert p["rate"] > 0.01 and p["ivalr_mean"] < 0.001 and p["ivalp_ks"] < 0.05


def test_respondent_estimate_targets_ate_r_under_ivalr():
    cfg = A.AttritionConfig(n=40000, **A.PRESETS["same_selection"], seed=2)
    tr = A.attrition_truth(cfg)
    df = A.attrition_world(cfg)
    e = A.respondent_estimate(df.d, df.y1, df.r)
    assert tr["ate_r"] > tr["ate"] + 0.05
    assert abs(e["estimate"] - tr["ate_r"]) < 4 * e["se"]


def test_admin_identities_and_truth():
    cfg = K.AdminConfig(encounters=400_000, seed=4)
    pop, rec = K.admin_world(cfg)
    tr = K.admin_truth(cfg)
    assert tr["rho"] == pytest.approx(1 / 3)
    assert K.rho_from_benchmark(pop) == pytest.approx(tr["rho"], abs=0.02)
    naive, t = K.admin_estimates(rec, (0.0, tr["rho"]))
    m1, m0 = rec.y[rec.d == 1].mean(), rec.y[rec.d == 0].mean()
    assert naive["estimate"] == pytest.approx(m1 - m0)
    assert t.loc[0, "att"] == pytest.approx(naive["estimate"])                # rho = 0: no correction
    row = t.loc[1]
    assert row["att"] == pytest.approx(m1 - (1 - tr["rho"]) * m0)
    assert abs(row["att"] - tr["att"]) < 4 * row["att_se"]
    assert naive["estimate"] < tr["att"] - 0.05                               # the records mask the bias
    assert row["atc_low"] <= tr["atc"] <= row["atc_high"] and row["ate_low"] <= tr["ate"] <= row["ate_high"]
    assert set(rec.columns) == {"d", "y"} and len(rec) == int(pop.m.sum())


def test_errors():
    with pytest.raises(LocalizedError) as exc:
        A.attrition_world(A.AttritionConfig(rate_control=1.0))
    assert exc.value.msg.key == "err.attr_design"
    with pytest.raises(LocalizedError) as exc:
        A.attrition_tests([0, 1, 1, 0] * 3, np.zeros(12), [1] * 12)
    assert exc.value.msg.key == "err.attr_cells"
    with pytest.raises(LocalizedError) as exc:
        K.admin_world(K.AdminConfig(stop_rate=0.7, racial_stop_rate=0.4))
    assert exc.value.msg.key == "err.admin_design"
    rec = K.admin_world(K.AdminConfig(encounters=5000))[1]
    with pytest.raises(LocalizedError) as exc:
        K.admin_estimates(rec, (1.0,))
    assert exc.value.msg.key == "err.admin_inputs"


def test_locale_keys_and_references():
    en, fr = (json.loads((LOCALES / f"{lang}.json").read_text(encoding="utf-8")) for lang in ("en", "fr"))
    keys = [k for k in en if k.startswith(("attr.", "admin.", "err.attr", "err.admin"))]
    assert len(keys) > 70 and all(k in fr for k in keys)
    assert "PENDING" not in en["attr.validation"] + en["admin.validation"] + fr["attr.validation"] + fr["admin.validation"]
    for name in ("attrition", "admin_records"):
        assert all(item.split(":")[0] in REFERENCES for item in METHOD_REFERENCES[name])


def test_sections_on_the_rct_page():
    from test_methods_page_tools import _app_with_result
    at = _app_with_result("rct")
    assert not at.exception, [e.message for e in at.exception]
    labels = [e.label for e in at.expander]
    assert any("Attrition" in s for s in labels) and any("administrative" in s for s in labels)
    assert any("Ghanem" in c.value for c in at.caption) and any("Knox" in c.value for c in at.caption)
