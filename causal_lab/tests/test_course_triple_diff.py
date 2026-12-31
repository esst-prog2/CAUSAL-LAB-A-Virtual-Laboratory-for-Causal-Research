"""Triple differences (course lecture 12, slide 35).

Expected values: R fixest 0.14.2 (feols with standard errors clustered by
state) on the collapsed data of three simulated worlds, estimates and SEs to
1e-9; the lecture's saturated regression Y ~ G * S * Post on the panel; and
the design of the simulated world: the triple difference does not move when
a drift of the treated states or of the targeted subgroup is added, while the
matching simple DiD moves by exactly that drift times the gap between the
pre and post mean periods (5 here).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import pytest
import statsmodels.formula.api as smf

from causal_lab.estimators.triple_diff import triple_difference
from causal_lab.simulation_engine.method_worlds import DDDWorldConfig, ddd_world
from causal_lab.utils.i18n import LocalizedError

# seed: (across est, se), (within est, se), (ddd est, se) from R fixest
R_FIXEST = {
    1: ((1.5077214452, 0.0921776754), (0.7249524207, 0.0924112901), (1.0503242135, 0.1459819269)),
    2: ((1.4381758793, 0.0974107268), (0.7238040955, 0.0782349079), (1.0757367858, 0.1040790507)),
    3: ((1.5627028206, 0.0895736263), (0.8430282452, 0.0865642611), (1.0801292306, 0.1129421981)),
}


def _rows(**kw):
    df, truth = ddd_world(DDDWorldConfig(**kw))
    return df, {r["estimator"].key: r for r in triple_difference(df, truth["treatment_period"])["rows"]}


@pytest.mark.parametrize("seed", list(R_FIXEST))
def test_equal_to_r_fixest(seed):
    _, rows = _rows(seed=seed, state_trend=0.1, group_trend=-0.05)
    for key, (est, se) in zip(("est.ddd_across_states", "est.ddd_within_states", "est.ddd"), R_FIXEST[seed]):
        assert rows[key]["estimate"] == pytest.approx(est, abs=1e-9)
        assert rows[key]["se"] == pytest.approx(se, abs=1e-9)


def test_equal_to_the_saturated_regression():
    df, rows = _rows(seed=1, state_trend=0.1, group_trend=-0.05)
    sat = smf.ols("Y ~ G * S * post", df.assign(post=(df["period"] >= 5).astype(int))).fit()
    assert rows["est.ddd"]["estimate"] == pytest.approx(sat.params["G:S:post"], abs=1e-10)


def test_drifts_bias_the_simple_did_not_the_triple_difference():
    _, base = _rows(seed=7)
    _, state = _rows(seed=7, state_trend=0.1)
    _, group = _rows(seed=7, group_trend=0.1)
    # Pre mean period 2, post mean period 7: a drift of 0.1 per period adds 0.5.
    assert state["est.ddd_across_states"]["estimate"] - base["est.ddd_across_states"]["estimate"] == pytest.approx(0.5)
    assert group["est.ddd_within_states"]["estimate"] - base["est.ddd_within_states"]["estimate"] == pytest.approx(0.5)
    for other in (state, group):
        assert other["est.ddd"]["estimate"] == pytest.approx(base["est.ddd"]["estimate"], abs=1e-10)


def test_needs_all_cells():
    df, _ = ddd_world(DDDWorldConfig(seed=1))
    with pytest.raises(LocalizedError):
        triple_difference(df[df["G"] == 1], 5)


def test_the_did_page_shows_the_example():
    from streamlit.testing.v1 import AppTest
    from causal_lab.utils.i18n import t
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=300).run()
    at.sidebar.radio(key="page").set_value("virtual_lab").run()
    next(b for b in at.button if b.label == t("virtual.generate", "en")).click().run()
    at.sidebar.radio(key="page").set_value("estimation").run()
    assert not at.exception, [e.message for e in at.exception]
    assert any(e.label == t("ddd.title", "en") for e in at.expander)
