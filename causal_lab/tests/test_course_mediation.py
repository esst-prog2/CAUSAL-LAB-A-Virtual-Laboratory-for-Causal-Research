"""Mediation analysis (course lecture 20).

R reference: lavaan 0.6 (`M ~ a*T + X; Y ~ b*M + T + X; ab := a*b`) on
tests/data/mediation_reference.csv (mediation_world, n = 500, seed 11). The R
package mediation is not installed; the other checks are identities and
simulated worlds whose true effects are computed from the potential outcomes.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from causal_lab.estimators.mediation import acme_at_rho, mediation, sobel
from causal_lab.simulation_engine.method_worlds import MediationWorldConfig, mediation_world
from causal_lab.utils.i18n import LocalizedError

DATA = Path(__file__).resolve().parent / "data" / "mediation_reference.csv"
R_LAVAAN = (0.430643705892, 0.059060405161)          # ab estimate and its delta-method SE


def _table(result):
    return result.table.set_index("estimand")["estimate"]


def test_product_and_sobel_se_equal_lavaan():
    d = pd.read_csv(DATA)
    est = _table(mediation(d, "Y", "T", "M", ["X"], draws=20))
    assert est["acme_product"] == pytest.approx(R_LAVAAN[0], abs=1e-10)
    assert sobel(d["T"].to_numpy(), d["M"].to_numpy(), d["Y"].to_numpy(), d[["X"]].to_numpy(),
                 ml=True) == pytest.approx(R_LAVAAN[1], abs=1e-10)


def test_decomposition_identities():
    df, truth = mediation_world(MediationWorldConfig(interaction=0.4, n=800))
    est = _table(mediation(df, "Y", "T", "M", ["X"], draws=20))
    assert est["total"] == pytest.approx(est["acme_1"] + est["ande_0"], abs=1e-12)
    assert est["total"] == pytest.approx(est["acme_0"] + est["ande_1"], abs=1e-10)
    # The sample true values obey the same decomposition.
    assert truth["total"] == pytest.approx(truth["acme_1"] + truth["ande_0"], abs=1e-12)


def test_large_sample_recovers_the_true_effects():
    for change in ({}, {"interaction": 0.4}, {"binary_mediator": 1, "interaction": 0.4}):
        df, truth = mediation_world(MediationWorldConfig(n=40000, seed=5, **change))
        est = _table(mediation(df, "Y", "T", "M", ["X"], m_ref=truth["m_ref"], draws=20))
        for key in ("total", "acme_1", "acme_0", "ande_1", "ande_0", "acde"):
            assert est[key] == pytest.approx(truth[key], abs=0.05), (change, key)


def test_post_treatment_confounder_biases_natural_effects_but_not_the_acde():
    df, truth = mediation_world(MediationWorldConfig(n=40000, seed=5, post_treatment=1.0))
    est = _table(mediation(df, "Y", "T", "M", ["X"], ["Z"], m_ref=truth["m_ref"], draws=20))
    assert est["acde"] == pytest.approx(truth["acde"], abs=0.05)
    assert abs(est["acme_0"] - truth["acme_0"]) > 0.2


def test_sensitivity_curve():
    df, truth = mediation_world(MediationWorldConfig(n=40000, seed=5, error_correlation=0.5))
    t, m, y, x = df["T"].to_numpy(), df["M"].to_numpy(), df["Y"].to_numpy(), df[["X"]].to_numpy()
    acme, rho_zero = acme_at_rho(t, m, y, x, np.array([0.0, 0.5]))
    est = _table(mediation(df, "Y", "T", "M", ["X"], draws=5))
    assert acme[0] == pytest.approx(est["acme_product"], abs=1e-10)       # rho = 0: a x b
    assert acme[1] == pytest.approx(truth["acme_0"], abs=0.05)              # the true rho recovers the ACME
    assert acme_at_rho(t, m, y, x, np.array([rho_zero]))[0][0] == pytest.approx(0.0, abs=1e-10)


def test_binary_treatment_required():
    df, _ = mediation_world(MediationWorldConfig(n=200))
    df["T"] = df["T"] * 2
    with pytest.raises(LocalizedError):
        mediation(df, "Y", "T", "M", ["X"], draws=5)


def test_mediation_section_on_the_rct_page():
    from test_methods_page_tools import _app_with_result
    at = _app_with_result("rct")
    assert any("Mediation" in e.label for e in at.expander)
    assert any("Imai" in c.value for c in at.caption)
