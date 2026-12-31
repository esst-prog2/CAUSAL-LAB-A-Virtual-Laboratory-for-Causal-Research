"""Replications page (user: "fais la page des réplications", 2026-12-31): utils/replications.py, ui/replications_page.py.

The published values were read on the printed pages (data/lalonde_nsw/SOURCE.md,
data/prop99/SOURCE.md), not computed here. The tests check that each row keeps
the agreement status the page shows, that the numbers the page's text relies
on still say what the text says, and that the page renders in both languages.
"""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import pytest
from streamlit.testing.v1 import AppTest

from causal_lab.utils import replications as rep
from causal_lab.utils.i18n import t
from causal_lab.utils.real_data import NSW_DIR, PROP99_DIR, load_nsw, load_nsw_psid, load_prop99

PKG = Path(__file__).resolve().parent.parent
APP = str(PKG / "app.py")


@pytest.fixture(scope="module")
def lalonde():
    return {r.key: r for r in rep.replicate_lalonde()["rows"]}


@pytest.fixture(scope="module")
def prop99():
    res = rep.replicate_prop99()
    return res, {r.key: r for r in res["rows"]}


def test_the_files_are_the_published_samples():
    nsw = load_nsw()
    assert len(nsw) == 445 and nsw["treat"].sum() == 185                   # SOURCE.md: 185 treated, 260 controls
    obs = load_nsw_psid()
    assert (obs["treat"] == 0).sum() == 2490 and obs["treat"].sum() == 185
    smoking = load_prop99()
    assert smoking["state"].nunique() == 39 and (smoking["year"].min(), smoking["year"].max()) == (1970, 2000)
    assert "California" in set(smoking["state"])


def test_published_values_are_those_of_the_source_notes():
    # Each published number appears in the SOURCE.md written from the printed page.
    notes = (NSW_DIR / "SOURCE.md").read_text(encoding="utf-8") + (PROP99_DIR / "SOURCE.md").read_text(encoding="utf-8")
    rows = rep.replicate_lalonde()["rows"] + rep.replicate_prop99()["rows"]
    for row in rows:
        pub = row.published
        if pub.quote:
            assert pub.quote in notes, row.key
        elif row.key == "p_value":
            assert "1/39 = 0.026" in notes
        else:
            forms = {f"{pub.value:{sep}.{pub.digits}f}".replace("-", "−") for sep in (",", "")}
            assert any(text in notes for text in forms), (row.key, forms)
    for state, weight in rep.ADH_WEIGHTS.items():
        assert f"{state} {weight:.3f}" in notes


def test_lalonde_rows(lalonde):
    expected = {"nsw_raw": rep.AGREE, "nsw_raw_se": rep.AGREE_PAPER_SPEC, "nsw_adj": rep.AGREE_PAPER_SPEC,
                "nsw_adj_se": rep.AGREE_PAPER_SPEC, "psid_raw": rep.AGREE, "psid_raw_se": rep.DIFFERS,
                "psid_nn": rep.OTHER_ESTIMATOR, "psid_ipw": rep.OTHER_ESTIMATOR, "psid_entropy": rep.OTHER_ESTIMATOR}
    assert {k: r.status for k, r in lalonde.items()} == expected
    assert lalonde["nsw_raw"].ours == pytest.approx(1794.3424, abs=1e-3)
    assert lalonde["nsw_adj"].paper_spec == pytest.approx(1672.2031, abs=1e-3)
    assert lalonde["psid_raw"].ours == pytest.approx(-15204.7774, abs=1e-3)
    # rep.note.psid_se: the textbook SE rounds to one dollar above the printed 1,154.
    assert round(lalonde["psid_raw_se"].paper_spec) == 1155


def test_the_lalonde_reading_holds(lalonde):
    # rep.lalonde.reading: the app's three estimators bracket the experimental answer and disagree with one another.
    estimates = [lalonde[k].ours for k in ("psid_nn", "psid_ipw", "psid_entropy")]
    assert min(estimates) < lalonde["nsw_raw"].ours < max(estimates)
    assert max(estimates) - min(estimates) > 1000
    assert lalonde["psid_raw"].ours < 0 < lalonde["nsw_raw"].ours


def test_prop99_rows(prop99):
    res, rows = prop99
    statuses = {k: r.status for k, r in rows.items()}
    assert [k for k, s in statuses.items() if s == rep.DIFFERS] == ["t1_age15to24", "p_value"]
    assert [k for k, s in statuses.items() if s == rep.VERBAL] == ["sc_mean", "sc_1997", "sc_2000", "mspe_ca",
                                                                     "mspe_median"]
    assert all(s == rep.AGREE for k, s in statuses.items() if k.startswith("t1_") and k != "t1_age15to24")
    assert statuses["mspe_nh"] == rep.AGREE
    # The synthetic control is fitted by an optimizer: pinned to the hundredth.
    for key, value in {"sc_mean": -19.51, "sc_1997": -26.26, "sc_2000": -26.60, "mspe_ca": 2.74,
                       "mspe_median": 21.89, "mspe_nh": 3436.66}.items():
        assert rows[key].ours == pytest.approx(value, abs=0.01), key
    assert (res["n_donors"], res["pre_years"], res["post_years"]) == (38, 19, 12)


def test_the_prop99_notes_hold(prop99):
    res, rows = prop99
    p = rows["p_value"].extra
    assert (p["rank"], p["units"]) == (3, 39)
    assert p["above_california"] == ["Missouri", "Virginia"]           # rep.note.placebo_fit
    w = res["weights"]
    four = ["Utah", "Nevada", "Montana", "Connecticut"]                 # rep.prop99.weights_note
    assert w.loc[four, "published"].sum() > 0.8 and w.loc[four, "ours"].sum() > 0.8
    assert abs(w.loc["Colorado", "published"] - w.loc["Colorado", "ours"]) > 0.1
    assert w["ours"].sum() == pytest.approx(1.0, abs=1e-6)


def test_locale_keys_are_complete():
    en = json.loads((PKG / "locales" / "en.json").read_text(encoding="utf-8"))
    fr = json.loads((PKG / "locales" / "fr.json").read_text(encoding="utf-8"))
    rows = rep.replicate_lalonde()["rows"] + rep.replicate_prop99()["rows"]
    needed = {f"rep.row.{r.key}" for r in rows} | {f"rep.status.{r.status}" for r in rows}
    needed |= {f"rep.note.{r.note}" for r in rows if r.note}
    assert needed <= set(en) and needed <= set(fr)
    assert t("nav.replications", "en") == "Replications" and t("nav.replications", "fr") == "Réplications"


@pytest.mark.parametrize("lang", ["en", "fr"])
def test_the_page_renders(lang):
    at = AppTest.from_file(APP, default_timeout=300).run()
    if lang == "fr":
        at.sidebar.radio[0].set_value("fr").run()
    at.sidebar.radio(key="page").set_value("replications").run()
    assert not at.exception, [e.message for e in at.exception]
    assert at.title[0].value == t("nav.replications", lang)
    assert [tab.label for tab in at.tabs] == [t(f"rep.tab.{k}", lang) for k in ("ck", "lalonde", "prop99")]
    assert len(at.dataframe) == 4                     # Card & Krueger, LaLonde, Prop 99 rows, Prop 99 weights
    assert any(t("rep.status.agree", lang) in df.value.to_string() for df in at.dataframe)
