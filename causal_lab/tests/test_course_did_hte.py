"""Lal's F-test of cohort homogeneity in staggered DiD (course lecture 13): estimators/did_lp_etwfe.py."""
import json
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from causal_lab.estimators import did_lp_etwfe as E
from causal_lab.utils.i18n import LocalizedError
from causal_lab.utils.references import METHOD_REFERENCES, REFERENCES

LOCALES = Path(__file__).resolve().parents[1] / "locales"


def test_cells_are_the_etwfe_cells_and_the_common_effect_their_weighted_mean():
    df = E.homogeneity_world(seed=2)
    r = E.cohort_homogeneity_test(df)
    es = E.etwfe(df).event_study.set_index("rel_period")["estimate"]
    common = r.cells.drop_duplicates("rel_period").set_index("rel_period")["common"]
    assert np.allclose(common.loc[es.index], es)              # equal cohort sizes: ETWFE event study = weighted mean
    assert set(r.cells["cohort"]) == {4.0, 6.0} and r.df == (3, 299)   # horizons 0..2 reached by both cohorts


def test_wald_statistic_by_hand():
    df = E.homogeneity_world(heterogeneity=0.3, seed=5)
    cells, tau, vt, sizes, n = E._etwfe_fit(df, "Y", "D", "unit", "period")
    pos = {c: i for i, c in enumerate(cells)}
    R = []
    for s in range(3):
        row = np.zeros(len(tau))
        row[pos[(6.0, 6.0 + s)]], row[pos[(4.0, 4.0 + s)]] = 1, -1
        R.append(row)
    R = np.array(R)
    f = (R @ tau) @ np.linalg.solve(R @ vt @ R.T, R @ tau) / 3
    r = E.cohort_homogeneity_test(df)
    assert r.f == pytest.approx(f) and r.p_value == pytest.approx(stats.f.sf(f, 3, n - 1))


def test_size_and_power_direction():
    p0 = [E.cohort_homogeneity_test(E.homogeneity_world(seed=s)).p_value for s in range(10)]
    p1 = [E.cohort_homogeneity_test(E.homogeneity_world(heterogeneity=1.0, seed=s)).p_value for s in range(10)]
    assert np.mean(np.array(p0) < 0.05) <= 0.3 and np.mean(np.array(p1) < 0.05) >= 0.9


def test_one_cohort_is_an_error():
    df = E.homogeneity_world(cohorts=(5,), seed=1)
    with pytest.raises(LocalizedError) as exc:
        E.cohort_homogeneity_test(df)
    assert exc.value.msg.key == "err.hte_one_cohort"


def test_locale_keys_and_references():
    en, fr = (json.loads((LOCALES / f"{lang}.json").read_text(encoding="utf-8")) for lang in ("en", "fr"))
    keys = [k for k in en if k.startswith(("hte.", "err.hte"))]
    assert len(keys) >= 16 and all(k in fr for k in keys)
    assert "PENDING" not in en["hte.validation"] + fr["hte.validation"]
    assert all(item.split(":")[0] in REFERENCES for item in METHOD_REFERENCES["did_hte_test"])


def test_the_did_page_shows_the_test():
    from streamlit.testing.v1 import AppTest
    from causal_lab.utils.i18n import t
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=300).run()
    at.sidebar.radio(key="page").set_value("virtual_lab").run()
    at.checkbox(key="world_staggered").check().run()
    next(b for b in at.button if b.label == t("virtual.generate", "en")).click().run()
    at.sidebar.radio(key="page").set_value("estimation").run()
    assert not at.exception, [e.message for e in at.exception]
    labels = [e.label for e in at.expander]
    assert t("hte.title", "en") in labels and t("psc.title", "en") in labels
    assert any("Chiu" in c.value for c in at.caption)
    assert any(m.value.startswith("Joint F-test") for m in at.markdown)       # the test ran on a staggered panel
    assert any(tg.label == t("psc.run", "en") for tg in at.toggle)
