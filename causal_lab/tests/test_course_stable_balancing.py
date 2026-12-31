"""Stable balancing weights (course lecture 7): estimators/stable_balancing.py."""
import json
from pathlib import Path

import numpy as np
import pytest
from scipy import optimize

from causal_lab.estimators import stable_balancing as B
from causal_lab.utils.i18n import LocalizedError
from causal_lab.utils.references import METHOD_REFERENCES, REFERENCES

LOCALES = Path(__file__).resolve().parents[1] / "locales"


def test_weights_match_a_generic_qp_solver():
    rng = np.random.default_rng(0)
    xs, t, delta = rng.standard_normal((40, 2)), np.array([0.3, -0.2]), 0.05
    w = B.sbw_weights(xs, t, delta, np.ones(2))
    cons = [{"type": "eq", "fun": lambda v: v.sum() - 1}]
    for k in range(2):
        cons += [{"type": "ineq", "fun": lambda v, k=k: delta - (v @ xs[:, k] - t[k])},
                 {"type": "ineq", "fun": lambda v, k=k: delta + (v @ xs[:, k] - t[k])}]
    r = optimize.minimize(lambda v: np.sum((v - 1 / 40) ** 2), np.full(40, 1 / 40), constraints=cons,
                          bounds=[(0, None)] * 40, method="SLSQP", options={"ftol": 1e-14, "maxiter": 1000})
    assert np.allclose(w, r.x, atol=1e-7)


def test_balance_constraints_and_dispersion():
    y, d, x, _ = B.balance_world(B.BalanceWorldConfig(seed=1))
    xc, tgt, sc = x[d == 0], x[d == 1].mean(0), x[d == 1].std(0)
    ess = []
    for delta in (0.0, 0.02, 0.1):
        w = B.sbw_weights(xc, tgt, delta, sc)
        assert w.min() >= 0 and w.sum() == pytest.approx(1)
        assert np.max(np.abs((w @ xc - tgt) / sc)) <= delta + 1e-5
        ess.append(B.ess(w))
    assert ess[0] < ess[1] < ess[2]


def test_unreachable_target_is_infeasible():
    xc = np.random.default_rng(2).uniform(0, 1, (50, 1))
    assert B.sbw_weights(xc, np.array([3.0]), 0.0, np.array([0.3])) is None


def test_estimates_table():
    y, d, x, tau = B.balance_world(B.BalanceWorldConfig(seed=4))
    r = B.balancing_estimates(y, d, x, draws=30).table.set_index("method")
    assert list(r.index) == list(B.METHODS)
    assert r.loc["entropy", "max_imbalance"] < 1e-6 and r.loc["sbw_exact", "max_imbalance"] < 1e-5
    assert r.loc["sbw_large", "ess"] > r.loc["sbw_exact", "ess"]
    assert abs(r.loc["sbw_exact", "estimate"] - tau) < 0.3


def test_errors():
    with pytest.raises(LocalizedError):
        B.balancing_estimates(np.zeros(20), np.r_[np.ones(5), np.zeros(15)], np.zeros((20, 2)))


def test_locales_and_references():
    en, fr = (json.loads((LOCALES / f"{lang}.json").read_text(encoding="utf-8")) for lang in ("en", "fr"))
    keys = [k for k in en if k.startswith(("sbw.", "err.sbw"))]
    assert len(keys) > 20 and all(k in fr for k in keys)
    assert "PENDING" not in en["sbw.validation"] and "PENDING" not in fr["sbw.validation"]
    assert all(k in REFERENCES for k in METHOD_REFERENCES["stable_balancing"])


def test_section_on_the_matching_page():
    from test_methods_page_tools import _app_with_result
    at = _app_with_result("matching")
    assert not at.exception, [e.message for e in at.exception]
    assert any("Stable balancing" in e.label for e in at.expander)
