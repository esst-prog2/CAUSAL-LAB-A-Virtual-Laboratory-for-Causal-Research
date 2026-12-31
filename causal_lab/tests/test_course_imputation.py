"""Imputation (Borusyak, Jaravel & Spiess 2024) and DID_M (de Chaisemartin
& D'Haultfoeuille 2020) for staggered adoption (course lecture 13).

Expected values: the imputation ATT equals the average coefficient of a TWFE
regression with one dummy per treated observation (R fixest 0.14.2, three
simulated worlds, to 1e-9), recovers a constant effect exactly without noise,
and equals TWFE with a single treatment date; DID_M equals the
cohort-size-weighted Callaway & Sant'Anna ATT(g, g) with not-yet-treated
controls, and the period-by-period formula of slide 20 by hand.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd
import pytest

from causal_lab.estimators.did import estimate_did
from causal_lab.estimators.imputation_did import did_m, imputation_did
from causal_lab.estimators.staggered_did import estimate_staggered_did
from causal_lab.simulation_engine.dgp import VirtualWorldConfig, generate

R_FIXEST = {1: -0.9169235397, 2: -0.7149156364, 3: -0.7452652919}


def _staggered(seed):
    return generate(VirtualWorldConfig(seed=seed, staggered_adoption=True, dynamic_effects="medium",
                                       treatment_heterogeneity="medium"))


@pytest.mark.parametrize("seed", list(R_FIXEST))
def test_imputation_equals_saturated_twfe_in_r(seed):
    df, _ = _staggered(seed)
    assert imputation_did(df).att == pytest.approx(R_FIXEST[seed], abs=1e-9)


def test_imputation_recovers_a_constant_effect_without_noise():
    rng = np.random.default_rng(0)
    units, periods = 12, 8
    first = np.array([3, 3, 5, 5, 6, np.inf, np.inf, 4, 4, np.inf, 7, np.inf])
    alpha, lam = rng.normal(size=units), rng.normal(size=periods)
    rows = [dict(unit=i, period=t, D=int(t >= first[i]), Y=alpha[i] + lam[t] + 2.5 * (t >= first[i]))
            for i in range(units) for t in range(periods)]
    r = imputation_did(pd.DataFrame(rows))
    assert r.att == pytest.approx(2.5, abs=1e-10)
    assert np.allclose(r.event_study["estimate"], 2.5)
    assert r.se == pytest.approx(0.0, abs=1e-8)


def test_imputation_equals_twfe_with_one_treatment_date():
    df, _ = generate(VirtualWorldConfig(seed=5))
    assert imputation_did(df).att == pytest.approx(estimate_did(df).att, abs=1e-10)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_did_m_equals_callaway_santanna_at_switching(seed):
    df, _ = _staggered(seed)
    cs = estimate_staggered_did(df, comparison="not_yet_treated", n_bootstrap=2)
    gt = cs.group_time[cs.group_time["period"] == cs.group_time["cohort"]]
    assert did_m(df, draws=20).estimate == pytest.approx(np.average(gt["att"], weights=gt["n_cohort"]), abs=1e-12)


def test_did_m_by_hand():
    # Two periods of switching. Units: A joins at 1, B joins at 2, C and D never.
    y = {"A": [0, 3, 4], "B": [1, 1, 5], "C": [0, 1, 2], "D": [2, 2, 2]}
    first = {"A": 1, "B": 2, "C": 99, "D": 99}
    df = pd.DataFrame([dict(unit=u, period=t, Y=v[t], D=int(t >= first[u])) for u, v in y.items() for t in range(3)])
    # t = 1: joiner A (+3) vs stable B, C, D (0, +1, 0): 3 - 1/3
    # t = 2: joiner B (+4) vs stable C, D (+1, 0): 4 - 1/2
    assert did_m(df, draws=20).estimate == pytest.approx(((3 - 1 / 3) + (4 - 1 / 2)) / 2)


def test_the_staggered_tab_shows_them():
    from streamlit.testing.v1 import AppTest
    from causal_lab.utils.i18n import t
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=300).run()
    at.sidebar.radio(key="page").set_value("virtual_lab").run()
    at.checkbox(key="world_staggered").check().run()
    next(b for b in at.button if b.label == t("virtual.generate", "en")).click().run()
    at.sidebar.radio(key="page").set_value("estimation").run()
    assert not at.exception, [e.message for e in at.exception]
    assert any(t("staggered.estimators_note", "en") == c.value for c in at.caption)
    shown = pd.concat([d.value for d in at.dataframe], ignore_index=True).astype(str)
    assert shown.apply(lambda col: col.str.contains("Borusyak")).any().any()
