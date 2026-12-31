"""Blocked and matched-pair experiments (course lectures 18-19).

R reference: estimatr (difference_in_means with blocks; lm_robust with block
fixed effects, se_type = "HC2") on tests/data/blocked_reference.csv (120
units, the lecture's data-generating process, assigned as blocks of X
quartiles, matched quartets and matched pairs). No R package for Fogarty
(2018) or Bai, Romano & Shaikh (2022) is installed: their formulas are
checked by hand and by simulation.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from causal_lab.estimators.blocked import (
    block_fixed_effects,
    blocked,
    brs_se,
    design_study,
    fogarty_se,
    neyman,
    pairs,
)
from causal_lab.utils.i18n import LocalizedError

DATA = Path(__file__).resolve().parent / "data" / "blocked_reference.csv"
# difference_in_means(y ~ d, blocks): estimate, SE; lm_robust(y ~ d, fixed_effects = ~block, HC2): estimate, SE.
R_ESTIMATR = {
    "blocks": (0.418111594545, 0.245695379835, 0.418111594545, 0.283056059377),
    "quartets": (0.560495300348, 0.191764560366, 0.560495300348, 0.291806981206),
    "pairs": (0.338442693418, 0.262473893554, 0.338442693418, 0.262473893554),
}


@pytest.mark.parametrize("design", list(R_ESTIMATR))
def test_blocked_estimators_equal_estimatr(design):
    d = pd.read_csv(DATA)
    s = d[d.design == design]
    y, t, b = s.y.to_numpy(), s.d.to_numpy(), s.block.to_numpy()
    if design == "pairs":
        p = pairs(y, t, b, s.x.to_numpy())
        main = (p.estimate, p.se_paired)
    else:
        e = blocked(y, t, b)
        main = (e.estimate, e.se)
    f = block_fixed_effects(y, t, b)
    assert main + (f.estimate, f.se) == pytest.approx(R_ESTIMATR[design], abs=1e-10)


def test_one_block_is_complete_randomization():
    rng = np.random.default_rng(1)
    y, d = rng.normal(size=60), rng.permutation(np.repeat([0.0, 1.0], 30))
    a, b = blocked(y, d, np.zeros(60)), neyman(y, d)
    assert (a.estimate, a.se) == pytest.approx((b.estimate, b.se), abs=1e-12)


def test_fogarty_with_an_intercept_only_is_the_paired_se():
    rng = np.random.default_rng(2)
    diffs = rng.normal(1, 1, 40)
    paired = np.sqrt(((diffs - diffs.mean()) ** 2).sum() / (40 * 39))
    assert fogarty_se(diffs, np.zeros(40)) == pytest.approx(paired, abs=1e-12)


def test_pairs_of_pairs_formula_by_hand():
    diffs = np.array([1.0, 3.0, 2.0, 0.0, 4.0, 2.0])
    tau = diffs.mean()
    v2 = (diffs ** 2).mean() - 0.5 * ((2 / 6) * (1 * 3 + 2 * 0 + 4 * 2) + tau ** 2)
    assert brs_se(diffs) == pytest.approx(np.sqrt(v2 / 6), abs=1e-12)


def test_pair_structure_is_checked():
    with pytest.raises(LocalizedError):
        pairs(np.arange(6.0), np.array([1, 1, 0, 0, 1, 0.0]), np.array([0, 0, 1, 1, 2, 2]))


def test_design_study_shows_the_lecture_results():
    table = design_study(n=200, reps=400, seed=0).set_index(["design", "se_type"])
    # Pairs are far more precise than complete randomization ...
    assert table.loc[("pairs", "paired"), "sd_sate"] < 0.6 * table.loc[("complete", "neyman"), "sd_sate"]
    # ... the paired SE is conservative for the SATE, Fogarty's less so,
    paired, fogarty = table.loc[("pairs", "paired")], table.loc[("pairs", "fogarty")]
    assert paired["mean_se"] > 1.2 * paired["sd_sate"] and paired["coverage_sate"] > 0.97
    assert fogarty["mean_se"] < paired["mean_se"] and 0.9 < fogarty["coverage_sate"] < 0.98
    # ... and Bai, Romano & Shaikh's is close to nominal for tau.
    assert 0.92 < table.loc[("pairs", "brs"), "coverage_pate"] < 0.97


def test_design_section_on_the_rct_page():
    from test_methods_page_tools import _app_with_result
    at = _app_with_result("rct")
    assert any("Blocked and matched-pair designs" in e.label for e in at.expander)
    assert any("Bai" in c.value for c in at.caption)
