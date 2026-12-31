"""Bounds on the ATE with a binary instrument (course lecture 11).

No R package for these bounds is installed (causaloptim, bpbounds). The checks
are exact: Balke & Pearl's closed form must equal the linear program's
optimum, the true ATE of any response-type distribution must lie inside its
bounds and the bounds must be attained, the program must be infeasible
exactly when Pearl's instrumental inequality fails, and the bounds must nest
(worst case, natural, sharp). Coverage studies are in
docs/reviews/course-coverage.md.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from causal_lab.estimators.iv_bounds import (
    BinaryIVWorldConfig,
    _program,
    binary_iv_world,
    closed_form_bounds,
    instrumental_inequality,
    iv_bounds,
    lp_bounds,
    manski_no_instrument,
    natural_bounds,
    probabilities,
    wald,
)
from causal_lab.utils.i18n import LocalizedError

_, A, _, EFFECT = _program(np.zeros((2, 2, 2)), False)


def _from_types(q):
    return (A @ q).reshape(2, 2, 2)


def test_closed_form_equals_the_linear_program_and_contains_the_truth():
    rng = np.random.default_rng(0)
    for _ in range(500):
        q = rng.dirichlet(np.ones(16) * rng.choice([0.2, 1.0, 3.0]))
        p = _from_types(q)
        low, high = lp_bounds(p)
        assert closed_form_bounds(p) == pytest.approx((low, high), abs=1e-6)
        assert low - 1e-9 <= EFFECT @ q <= high + 1e-9
        nat = natural_bounds(p)
        assert nat[0] <= low + 1e-9 and high <= nat[1] + 1e-9


def test_the_bounds_are_attained_by_some_response_type_distribution():
    from scipy.optimize import linprog
    p = _from_types(np.random.default_rng(1).dirichlet(np.ones(16)))
    low, high = lp_bounds(p)
    _, a, b, eff = _program(p, False)
    res = linprog(eff, A_eq=a, b_eq=b, bounds=[(0, 1)] * 16, method="highs")
    assert _from_types(res.x) == pytest.approx(p, abs=1e-9) and eff @ res.x == pytest.approx(low, abs=1e-9)


def test_infeasible_exactly_when_the_instrumental_inequality_fails():
    rng = np.random.default_rng(2)
    seen = {True: 0, False: 0}
    for _ in range(600):
        p = np.stack([rng.dirichlet(np.ones(4) * 0.3).reshape(2, 2) for _ in range(2)], axis=2)
        feasible = lp_bounds(p) is not None
        assert feasible == (instrumental_inequality(p) <= 1 + 1e-12)
        seen[feasible] += 1
        if feasible:
            assert closed_form_bounds(p) == pytest.approx(lp_bounds(p), abs=1e-6)
    assert min(seen.values()) > 100


def test_monotonicity_does_not_narrow_the_ate_bounds_but_identifies_the_late():
    rng = np.random.default_rng(3)
    for _ in range(200):
        q = rng.dirichlet(np.ones(16))
        q[8:12] = 0                                # no defiers (rows of TYPES 8-11)
        q /= q.sum()
        p = _from_types(q)
        assert lp_bounds(p, monotone=True) == pytest.approx(lp_bounds(p), abs=1e-7)
        compliers = q[4:8]
        late = (compliers[1] - compliers[2]) / compliers.sum()      # helped - hurt among compliers
        assert wald(p) == pytest.approx(late, abs=1e-9)


def test_worst_case_bounds_have_width_one_and_contain_the_natural_ones():
    df, _ = binary_iv_world(BinaryIVWorldConfig(seed=4))
    lo, hi = manski_no_instrument(df.Y, df.D)
    assert hi - lo == pytest.approx(1.0)
    nat = natural_bounds(probabilities(df.Y, df.D, df.Z))
    assert lo <= nat[0] + 1e-12 and nat[1] <= hi + 1e-12


def test_world_and_report():
    df, truth = binary_iv_world(BinaryIVWorldConfig(n=4000, seed=5))
    r = iv_bounds(df.Y, df.D, df.Z, draws=50)
    bp = r.table.set_index("assumption").loc["balke_pearl"]
    assert bp.ci_low <= truth["ate"] <= bp.ci_high and bp.ci_low <= bp.low <= bp.high <= bp.ci_high
    assert r.inequality <= 1 and r.draws == 50
    assert truth["ate"] == pytest.approx(0.3)
    with pytest.raises(LocalizedError):
        probabilities([0, 2], [0, 1], [0, 1])
    with pytest.raises(LocalizedError):
        binary_iv_world(BinaryIVWorldConfig(compliers=0.8, always_takers=0.3))


def test_balke_pearl_section_on_the_iv_page():
    from test_methods_page_tools import _app_with_result
    at = _app_with_result("iv")
    assert any("Balke" in e.label for e in at.expander)
    assert any("Balke" in c.value for c in at.caption)
