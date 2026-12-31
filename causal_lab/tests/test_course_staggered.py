"""Goodman-Bacon decomposition and Sun & Abraham (course lecture 13,
"Difference in Differences with Multiple Events").

Expected values come from the theorem, the lecture and an independent
implementation, not from the program's output:
- the weighted 2x2 estimates must add up to the TWFE coefficient exactly
  (Goodman-Bacon 2021, Theorem 1), on any balanced panel;
- the lecture's three-group example (slide 8, Goodman-Bacon's Figure 2: equal
  groups, treated shares 0.67 and 0.16) gives weights 0.365, 0.222, 0.278 and
  0.135;
- with effects that grow over time, the comparison that uses already-treated
  units as controls has the wrong sign although every effect is positive;
- Sun & Abraham's cell estimates recover cohort-specific effects drawn into a
  noise-free panel, and its estimates and clustered SEs equal those of R fixest
  sunab() on the same data (run on 2026-12-14, fixest under R 4.6.1).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd
import pytest

from causal_lab.estimators.bacon import bacon_decomposition
from causal_lab.estimators.did import estimate_did
from causal_lab.estimators.sun_abraham import estimate_sun_abraham
from causal_lab.simulation_engine.dgp import VirtualWorldConfig, generate
from causal_lab.utils.i18n import LocalizedError


def _panel(first: dict, n_periods: int, effect=lambda g, e: 0.0, seed: int | None = None) -> pd.DataFrame:
    """Units with given first treated period (np.inf: never), unit and period
    effects, an effect `effect(cohort, periods since adoption)` once treated,
    and noise if a seed is given."""
    rng = np.random.default_rng(seed)
    rows = []
    for unit, g in first.items():
        alpha = 0.3 * unit
        for t in range(n_periods):
            treated = t >= g
            y = alpha + 0.5 * t + (effect(g, t - g) if treated else 0.0)
            if seed is not None:
                y += rng.normal()
            rows.append(dict(unit=unit, period=t, D=int(treated), Y=y))
    return pd.DataFrame(rows)


@pytest.mark.parametrize("seed", range(4))
def test_the_weighted_2x2_estimates_add_up_to_twfe(seed):
    df, _ = generate(VirtualWorldConfig(n_units=60, n_periods=10, treatment_period=5, staggered_adoption=True,
                                        dynamic_effects="medium", seed=seed))
    r = bacon_decomposition(df)
    assert r.twfe == pytest.approx(estimate_did(df).att, abs=1e-10)
    assert r.identity_gap < 1e-10
    assert r.comparisons["weight"].sum() == pytest.approx(1.0)
    assert (r.comparisons["weight"] > 0).all()


def test_the_lecture_three_group_weights():
    # 100 periods (0-99); early group treated from period 33 (share 0.67), late from 84 (0.16).
    first = {u: g for u, g in enumerate([33] * 5 + [84] * 5 + [np.inf] * 5)}
    r = bacon_decomposition(_panel(first, 100, seed=0))
    w = {(row.kind, row.treated): row.weight for row in r.comparisons.itertuples()}
    assert w[("treated_vs_never", 33)] == pytest.approx(0.365, abs=5e-4)
    assert w[("treated_vs_never", 84)] == pytest.approx(0.222, abs=5e-4)
    assert w[("earlier_vs_later", 33)] == pytest.approx(0.278, abs=5e-4)
    assert w[("later_vs_earlier", 84)] == pytest.approx(0.135, abs=5e-4)


def test_already_treated_controls_reverse_the_sign_when_effects_grow():
    # Effects 1, 2, 3, ... periods after adoption: all positive.
    first = {u: g for u, g in enumerate([3] * 4 + [6] * 4)}
    r = bacon_decomposition(_panel(first, 10, effect=lambda g, e: 1.0 + e))
    forbidden = r.comparisons.loc[r.comparisons["kind"] == "later_vs_earlier", "estimate"].iloc[0]
    assert forbidden < 0
    assert r.identity_gap < 1e-10


def test_always_treated_units_only_serve_as_controls():
    first = {u: g for u, g in enumerate([0] * 3 + [4] * 3 + [np.inf] * 3)}
    r = bacon_decomposition(_panel(first, 8, effect=lambda g, e: 2.0, seed=1))
    assert set(r.comparisons["kind"]) == {"treated_vs_never", "later_vs_earlier"}
    assert r.identity_gap < 1e-10


def test_sun_abraham_recovers_cohort_specific_effects():
    effect = lambda g, e: (1.0 if g == 3 else 4.0) + 0.5 * e          # cohorts differ, effects grow
    first = {u: g for u, g in enumerate([3] * 3 + [5] * 3 + [np.inf] * 4)}
    r = estimate_sun_abraham(_panel(first, 9, effect=effect))
    for row in r.cells.itertuples():
        truth = effect(row.cohort, row.rel_period) if row.rel_period >= 0 else 0.0
        assert row.estimate == pytest.approx(truth, abs=1e-9), (row.cohort, row.rel_period)
    # Overall ATT: mean of the effects over treated unit-periods.
    cells = [(g, e) for g in (3, 5) for e in range(9 - g)]
    assert r.att == pytest.approx(np.mean([effect(g, e) for g, e in cells]), abs=1e-9)


def test_sun_abraham_equals_r_fixest_sunab():
    # Reference: feols(Y ~ sunab(g, period) | unit + period, cluster = ~unit), summary(agg = "ATT").
    df, _ = generate(VirtualWorldConfig(n_units=60, n_periods=10, treatment_period=5, staggered_adoption=True,
                                        dynamic_effects="medium", seed=1))
    r = estimate_sun_abraham(df)
    assert r.att == pytest.approx(-0.62359841610389, abs=1e-10)
    assert r.se == pytest.approx(0.20581678280949, abs=1e-10)
    es = r.event_study.set_index("rel_period")
    for e, est, se in [(-7, -0.03138491869164, 0.479013977311), (-2, -0.30424438122706, 0.289203441089),
                       (0, -0.58291547056449, 0.245806265633), (4, -0.65402317895713, 0.411372916944)]:
        assert es.loc[e, "estimate"] == pytest.approx(est, abs=1e-10)
        assert es.loc[e, "se"] == pytest.approx(se, abs=1e-9)


def test_sun_abraham_needs_never_treated_units():
    first = {u: g for u, g in enumerate([3] * 3 + [5] * 3)}
    with pytest.raises(LocalizedError):
        estimate_sun_abraham(_panel(first, 8, seed=0))


def test_the_estimation_page_shows_both_on_a_staggered_world():
    from streamlit.testing.v1 import AppTest
    from causal_lab.utils.i18n import t
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=300).run()
    at.sidebar.radio(key="page").set_value("virtual_lab").run()
    at.checkbox(key="world_staggered").check().run()
    next(b for b in at.button if b.label == t("virtual.generate", "en")).click().run()
    at.sidebar.radio(key="page").set_value("estimation").run()
    assert not at.exception, [e.message for e in at.exception]
    assert any(t("bacon.title", "en") in m.value for m in at.markdown)
    assert any("Sun & Abraham" in c.value for c in at.caption)
