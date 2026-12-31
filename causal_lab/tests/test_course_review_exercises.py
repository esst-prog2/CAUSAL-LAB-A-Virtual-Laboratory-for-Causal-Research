"""The pen-and-paper exercises of the review lecture (course lecture 24),
solved by hand and checked against the app's estimators.

Lecture 14, synthetic control where parallel trends fails. Treated
Y1 = (3, 5, 7, 9); donors Y2 = (1, 2, 3, 4), Y3 = (5, 8, 11, 14),
Y4 = (10, 11, 12, 13). Per-period changes are 2 for the treated unit and
1, 3, 1 for the donors, so parallel trends fails against any donor and their
mean. Matching the changes needs w2 + 3 w3 + w4 = 2 with weights summing to
one, so w3 = 1/2; the first period then needs w2 + 10 w4 = 1/2 with
w2 + w4 = 1/2, so w4 = 0 and w = (1/2, 1/2, 0) fits exactly. With
Y1 = (0, 2, 4, 6), the same step gives w2 + 10 w4 = -5/2: no non-negative
weights exist.

Lecture 15, completing the 4 x 3 matrix Y(0) with rows (1, 2, 4), (2, 4, 8),
(3, 6, ?), (1, 2, ?). Every row is a multiple of (1, 2, 4): the rank-one answer
is 12 and 4. An additive two-way model instead adds the treated unit's mean
pre-period gap to the control mean of period 3: 6 + 2.25 = 8.25 and
6 - 0.75 = 5.25.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pytest

from causal_lab.estimators import factor_models as fm
from causal_lab.estimators import sc_refinements as scr
from causal_lab.utils.i18n import LocalizedError

DONORS = np.array([[1, 5, 10], [2, 8, 11], [3, 11, 12], [4, 14, 13], [5, 17, 14]], float)  # 4 pre + 1 post


def test_the_synthetic_control_exercise():
    w, gaps = scr.sc_fit(np.array([3, 5, 7, 9, 11.0]), DONORS, 4)
    assert w == pytest.approx([0.5, 0.5, 0.0], abs=1e-6)
    assert np.abs(gaps[:4]).max() < 1e-5
    _, gaps = scr.sc_fit(np.array([0, 2, 4, 6, 8.0]), DONORS, 4)
    assert np.sqrt(np.mean(gaps[:4] ** 2)) > 0.5                 # outside the donors' hull


Y = np.array([[1, 2, 3, 1], [2, 4, 6, 2], [4, 8, 0, 0]], float)   # periods x units
OBSERVED = np.ones_like(Y, bool)
OBSERVED[2, 2:] = False


def test_the_matrix_completion_exercise():
    controls = OBSERVED.all(axis=0)
    assert fm.gsynth_impute(Y, OBSERVED, controls, 1)[2, 2:] == pytest.approx([12.0, 4.0], abs=1e-9)
    assert fm.gsynth_impute(Y, OBSERVED, controls, 0)[2, 2:] == pytest.approx([8.25, 5.25], abs=1e-9)
    assert fm.matrix_completion(Y, OBSERVED, lam=np.inf).y0[2, 2:] == pytest.approx([8.25, 5.25], abs=1e-6)


def test_matrix_completion_cross_validates_on_a_tiny_panel():
    fit = fm.matrix_completion(Y, OBSERVED)
    assert np.isfinite(fit.y0).all() and np.isfinite(fit.tuning)


def test_matrix_completion_refuses_when_no_cell_can_be_held_out():
    y = np.array([[1.0, 0.0], [0.0, 2.0]])
    with pytest.raises(LocalizedError):
        fm.mc_cv(y, np.eye(2, dtype=bool))
