"""TWFE = VWATT + VWCT - DeltaATT (Goodman-Bacon 2021, equation 15; course
lectures 13 and 24).

Expected values come from the theorem and from hand derivations on noise-free
panels, not from the program's output:
- the three parts add up to the TWFE coefficient exactly, and that coefficient
  equals an OLS regression of Y on D with unit and period dummies (statsmodels);
- with constant effects and parallel trends, VWCT = DeltaATT = 0 and TWFE is the
  effect;
- with effects that differ by cohort, TWFE = VWATT but not the ATT;
- with an early-cohort effect 1 + g (t - 4), periods 1..10 and the late cohort
  adopting at 7, the early cohort's mean effect is 1 + g over periods 4..6 and
  1 + 4.5 g over 7..10, so DeltaATT = 3.5 g times the weight of the
  later-vs-earlier 2x2;
- with a trend gap c * t in the early cohort's Y(0), the 2x2 DiDs of Y(0) are
  5c (early vs never), 3c (early vs late, before 7), -3.5c (late vs early,
  from 4) and 0 (late vs never).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pytest
import statsmodels.formula.api as smf

from causal_lab.estimators import bacon_att as ba
from causal_lab.estimators.bacon import bacon_decomposition
from causal_lab.utils.i18n import LocalizedError


@pytest.mark.parametrize("change", [{}, {"growth": 0.5}, {"trend_gap": 0.2, "late_ratio": 2.0},
                                    {"n_units": 91, "periods": 12, "early": 2, "late": 9, "seed": 4}])
def test_the_three_parts_add_up_to_twfe(change):
    df = ba.stagger_world(ba.StaggerWorldConfig(**change))
    r = ba.decompose(df)
    assert r.identity_gap < 1e-10
    ols = smf.ols("Y ~ D + C(unit) + C(period)", data=df).fit()
    assert r.twfe == pytest.approx(ols.params["D"], abs=1e-9)
    assert r.twfe == pytest.approx(bacon_decomposition(df).twfe, abs=1e-12)
    assert r.by_kind["weight"].sum() == pytest.approx(1.0, abs=1e-12)


def test_constant_effects_and_parallel_trends_leave_only_the_effect():
    r = ba.decompose(ba.stagger_world(ba.StaggerWorldConfig(noise=0.0, effect=1.5)))
    assert r.vwct == pytest.approx(0.0, abs=1e-10)
    assert r.delta_att == pytest.approx(0.0, abs=1e-10)
    assert r.twfe == pytest.approx(1.5, abs=1e-10)
    assert r.att == pytest.approx(1.5, abs=1e-12)


def test_cohort_specific_effects_make_twfe_a_variance_weighted_average():
    r = ba.decompose(ba.stagger_world(ba.StaggerWorldConfig(noise=0.0, late_ratio=3.0)))
    assert r.twfe == pytest.approx(r.vwatt, abs=1e-10)
    assert abs(r.twfe - r.att) > 0.2


def test_growing_effects_subtract_their_growth_through_already_treated_controls():
    growth = 0.5
    df = ba.stagger_world(ba.StaggerWorldConfig(noise=0.0, growth=growth))
    r = ba.decompose(df)
    comps = bacon_decomposition(df).comparisons
    w_le = float(comps.loc[comps["kind"] == "later_vs_earlier", "weight"].sum())
    assert r.delta_att == pytest.approx(3.5 * growth * w_le, abs=1e-10)
    assert r.twfe == pytest.approx(r.vwatt - r.delta_att, abs=1e-10)
    assert r.twfe < r.att


def test_a_trend_gap_enters_through_vwct_only():
    gap = 0.2
    df = ba.stagger_world(ba.StaggerWorldConfig(noise=0.0, trend_gap=gap))
    r = ba.decompose(df)
    comps = bacon_decomposition(df).comparisons
    w = {(row.kind, row.treated, row.control): row.weight for row in comps.itertuples()}
    expected = gap * (5 * w[("treated_vs_never", 4, np.inf)] + 3 * w[("earlier_vs_later", 4, 7)]
                      - 3.5 * w[("later_vs_earlier", 7, 4)])
    assert r.vwct == pytest.approx(expected, abs=1e-10)
    assert r.vwatt == pytest.approx(1.0, abs=1e-10)
    assert r.delta_att == pytest.approx(0.0, abs=1e-10)


def test_the_scenario_table_and_bad_inputs():
    table = ba.scenario_table(ba.StaggerWorldConfig(noise=0.0))
    assert list(table["scenario"]) == list(ba.SCENARIOS)
    assert (table["gap"] < 1e-10).all()
    static = table.set_index("scenario").loc["static"]
    assert static["twfe"] == pytest.approx(static["att"], abs=1e-10)
    with pytest.raises(LocalizedError):
        ba.decompose(ba.stagger_world(ba.StaggerWorldConfig()).drop(columns="Y0"))
    with pytest.raises(LocalizedError):
        ba.stagger_world(ba.StaggerWorldConfig(early=7, late=4))


def test_the_estimation_page_shows_the_decomposition():
    from streamlit.testing.v1 import AppTest
    from causal_lab.utils.i18n import t
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=300).run()
    at.sidebar.radio(key="page").set_value("virtual_lab").run()
    at.checkbox(key="world_staggered").check().run()
    next(b for b in at.button if b.label == t("virtual.generate", "en")).click().run()
    at.sidebar.radio(key="page").set_value("estimation").run()
    assert not at.exception, [e.message for e in at.exception]
    assert any(e.label == t("batt.title", "en") for e in at.expander)
    assert any(t("batt.col.vwatt", "en") in str(df.value.columns.tolist()) for df in at.dataframe)
