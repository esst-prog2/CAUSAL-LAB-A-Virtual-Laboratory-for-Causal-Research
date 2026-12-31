"""A Virtual World drawn by hand (simulation_engine.drawn_world).

The expected values come from the algebra of the design, not from the
program's output: with one adoption date on a balanced panel, two-way fixed
effects equal the 2x2 difference of period means, so on data with almost no
noise the estimate must equal that difference of the drawn curves, and the
true effect is the gap drawn between the treated curve and its counterfactual.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pytest

from causal_lab.estimators.did import estimate_did
from causal_lab.simulation_engine.dgp import VirtualWorldConfig, generate
from causal_lab.simulation_engine.drawn_world import (PRESETS, Drawing, assumed_counterfactual, default_drawing, expected_did,
                                          generate_drawn, preset_drawing)
from causal_lab.simulation_engine.monte_carlo import run_monte_carlo
from causal_lab.utils.i18n import LocalizedError
from causal_lab.utils.validation import REQUIRED_COLUMNS, invalid_required_columns

CFG = VirtualWorldConfig(n_units=60, n_periods=8, treatment_period=4, share_treated=0.5, noise_sd=1.0, seed=3)


def _diverging() -> Drawing:
    # Control flat at 1; treated 2 before; without treatment the treated group
    # would have risen by 0.5 a period after the date; with it, 1 below that.
    control = [1.0] * 8
    counterfactual = [2.0] * 4 + [2.5, 3.0, 3.5, 4.0]
    treated = [2.0] * 4 + [v - 1.0 for v in counterfactual[4:]]
    return Drawing(control, treated, counterfactual)


def test_the_default_drawing_has_parallel_trends_and_no_bias():
    expected = expected_did(default_drawing(8, 4, effect=-1.0), 4)
    assert expected["true_att"] == pytest.approx(-1.0)
    assert expected["expected_did"] == pytest.approx(-1.0)
    assert expected["bias"] == pytest.approx(0.0, abs=1e-9)


def test_a_diverging_counterfactual_gives_the_bias_of_the_gap_it_opens():
    # Post-period mean of the counterfactual minus the control: 1 + (0.5+1+1.5+2)/4 = 2.25;
    # pre-period gap: 1. Bias = 2.25 - 1 = 1.25; true effect -1; DiD +0.25.
    expected = expected_did(_diverging(), 4)
    assert expected["true_att"] == pytest.approx(-1.0)
    assert expected["bias"] == pytest.approx(1.25)
    assert expected["expected_did"] == pytest.approx(0.25)


def test_the_counterfactual_before_the_date_is_the_treated_curve():
    d = _diverging()
    d.counterfactual[:4] = [9.0] * 4                  # ignored: nothing has happened yet
    assert expected_did(d, 4) == expected_did(_diverging(), 4)


def test_generated_data_follow_the_drawing_and_the_estimator_finds_the_expected_did():
    d = _diverging()
    df, truth = generate_drawn(d, VirtualWorldConfig(**{**CFG.__dict__, "noise_sd": 1e-6}))
    means = df.groupby(["treated_unit", "period"])["Y"].mean()
    assert np.allclose(means.loc[0].to_numpy(), d.control, atol=1e-5)
    assert np.allclose(means.loc[1].to_numpy(), d.treated, atol=1e-5)
    assert truth["true_att"] == pytest.approx(-1.0) and truth["drawn"]
    assert estimate_did(df).att == pytest.approx(0.25, abs=1e-5)


def test_generated_data_have_the_columns_of_a_parametric_world():
    df, _ = generate_drawn(default_drawing(8, 4), CFG)
    reference, _ = generate(CFG)
    assert list(df.columns) == list(reference.columns)
    assert set(REQUIRED_COLUMNS) <= set(df.columns) and not invalid_required_columns(df)
    assert (df["Y1"] - df["Y0"])[df["D"] == 1].mean() == pytest.approx(-1.0)


def test_monte_carlo_on_a_drawing_recovers_the_effect_when_trends_are_parallel():
    d = default_drawing(8, 4, effect=-1.0)
    summary = run_monte_carlo(CFG, n_reps=60, base_seed=1, generator=lambda c: generate_drawn(d, c))
    assert abs(summary.bias) < 0.1
    assert summary.true_att == pytest.approx(-1.0)


def test_the_bias_is_the_gap_between_the_drawn_and_the_assumed_counterfactual():
    for name in PRESETS:
        d = preset_drawing(name, 12, 6)
        assumed = np.array(assumed_counterfactual(d, 6))
        cf = np.array(d.counterfactual)
        assert expected_did(d, 6)["bias"] == pytest.approx(np.mean(cf[6:] - assumed[6:])), name


def test_each_teaching_case_teaches_what_it_says():
    bias = {name: expected_did(preset_drawing(name, 12, 6), 6)["bias"] for name in PRESETS}
    assert bias["parallel"] == pytest.approx(0) and bias["growing"] == pytest.approx(0)
    assert bias["diverging"] > 0.1 and bias["dip"] > 0.1 and bias["hidden"] > 0.1
    # The hidden violation leaves the pre-period parallel: nothing before the date shows it.
    d = preset_drawing("hidden", 12, 6)
    gaps = np.array(d.treated[:6]) - np.array(d.control[:6])
    assert np.allclose(gaps, gaps[0])
    with pytest.raises(ValueError):
        preset_drawing("unknown", 12, 6)


@pytest.mark.parametrize("drawing", [
    Drawing([1.0] * 8, [1.0] * 7, [1.0] * 8),
    Drawing([1.0] * 8, [1.0] * 8, [1.0] * 7 + [float("nan")]),
])
def test_bad_drawings_are_refused(drawing):
    with pytest.raises(LocalizedError):
        expected_did(drawing, 4)


def test_the_virtual_lab_generates_a_drawn_world():
    from streamlit.testing.v1 import AppTest
    from causal_lab.utils.i18n import t
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=300).run()
    at.sidebar.radio(key="page").set_value("virtual_lab").run()
    at.session_state["world_mode"] = "draw"
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    assert any(t("drawn.parallel_ok", "en") in m.value for m in at.success)
    next(b for b in at.button if b.label == t("virtual.generate", "en")).click().run()
    assert not at.exception, [e.message for e in at.exception]
    truth = at.session_state.virtual_truth
    assert truth["drawn"] and truth["true_att"] == pytest.approx(-1.0)
    assert any("-1.0000" in m.value for m in at.success)          # the message survives the rerun
    at.selectbox(key="drawn_preset").set_value("hidden").run()
    next(b for b in at.button if b.label == t("drawn.load", "en")).click().run()
    assert not at.exception, [e.message for e in at.exception]
    assert any(t("drawn.parallel_broken", "en") in m.value for m in at.warning)
    at.sidebar.radio(key="page").set_value("estimation").run()
    assert not at.exception, [e.message for e in at.exception]
