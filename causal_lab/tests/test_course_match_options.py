"""Matching choices (course lecture 7): estimators/match_options.py.

Reference values from R 4.6.1, Matching 4.10.15:
Match(Y, Tr, X, Z = X, estimand = "ATT", M, caliper, BiasAdjust, ties = TRUE, replace = TRUE, Var.calc = 1,
      Weight = 2, or X = fitted logit score for the propensity rows, or Weight.matrix for the weighted rows),
on matching_world(n = 300, seed = 1) and matching_world(n = 500, seed = 2).
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pytest

from causal_lab.estimators import match_options as mo
from causal_lab.estimators.matching import _mahalanobis_coordinates
from causal_lab.simulation_engine import method_worlds as mw
from causal_lab.utils.i18n import LocalizedError

warnings.filterwarnings("ignore")
LOCALES = Path(__file__).resolve().parents[1] / "locales"
COVS = ["X1", "X2", "X3"]

# seed, M, caliper, bias adjust, metric, R estimate, R SE, R treated dropped
R_MATCH = [
    (1, 1, None, True, "mahalanobis", 1.1887287906, 0.1755412681, 0),
    (1, 4, None, True, "mahalanobis", 1.2088090274, 0.1588890654, 0),
    (1, 4, None, False, "mahalanobis", 1.4899873118, 0.1761919899, 0),
    (1, 1, 0.25, True, "mahalanobis", 0.5546169434, 0.0846406171, 74),
    (1, 2, 0.5, True, "mahalanobis", 0.9237775132, 0.1277697450, 42),
    (1, 1, None, True, "pscore", 1.0748641077, 0.1968143949, 0),
    (1, 3, 0.1, False, "pscore", 0.9172170343, 0.1567803309, 28),
    (2, 1, None, True, "mahalanobis", 1.0234925658, 0.1294214515, 0),
    (2, 4, None, True, "mahalanobis", 0.9034678922, 0.1097468871, 0),
    (2, 4, None, False, "mahalanobis", 1.1500614013, 0.1208822952, 0),
    (2, 1, 0.25, True, "mahalanobis", 1.0135305619, 0.0931509524, 115),
    (2, 2, 0.5, True, "mahalanobis", 0.8925776821, 0.0978718559, 57),
    (2, 1, None, True, "pscore", 0.8659320560, 0.1727262485, 0),
    (2, 3, 0.1, False, "pscore", 0.6577951529, 0.1547429178, 25),
]
# Weight.matrix = S L diag(2, 0.5, 1) L' S (S: SDs of X, L: Cholesky factor of the inverse covariance):
# seed, M, caliper, bias adjust, R estimate, R SE, R dropped
R_WEIGHTED = [(1, 1, None, True, 1.2397260470, 0.1773086415, 0), (1, 2, 0.5, False, 0.9997395158, 0.1340551259, 42),
              (2, 1, None, True, 0.9938131518, 0.1230206124, 0), (2, 2, 0.5, False, 0.9680470226, 0.0984283417, 57)]
WEIGHTS = np.array([2.0, 0.5, 1.0])


def _data(seed):
    df, _ = mw.matching_world(mw.MatchingWorldConfig(n=300 if seed == 1 else 500, seed=seed))
    return df.Y.to_numpy(), df.D.to_numpy(), df[COVS].to_numpy()


@pytest.mark.parametrize("seed,m,cal,ba,metric,est,se,drops", R_MATCH)
def test_equal_to_r_matching(seed, m, cal, ba, metric, est, se, drops):
    y, d, x = _data(seed)
    f = mo.nn_att(y, d, x, m, cal, ba, metric)
    assert f.att == pytest.approx(est, abs=1e-8)
    assert f.n_dropped == drops
    if cal is None:
        assert f.se == pytest.approx(se, abs=1e-8)


@pytest.mark.parametrize("seed,m,cal,ba,metric,est,se,drops", [r for r in R_MATCH if r[2] is not None and not r[3]])
def test_caliper_se_reproduces_r_with_its_convention(monkeypatch, seed, m, cal, ba, metric, est, se, drops):
    """R divides by all treated units, the dropped ones included, each adding est^2 (Rmatch: iot.t, YCAUS = 0).
    Exact here (one-dimensional score); with several covariates R's SE also differs in a way not traced (~1e-3)."""
    y, d, x = _data(seed)
    default = mo.nn_att(y, d, x, m, cal, ba, metric).se
    monkeypatch.setattr(mo, "R_CALIPER_SE", True)
    assert mo.nn_att(y, d, x, m, cal, ba, metric).se == pytest.approx(se, abs=1e-8)
    assert default > se


@pytest.mark.parametrize("seed,m,cal,ba,est,se,drops", R_WEIGHTED)
def test_weighted_distance_equal_to_r_weight_matrix(monkeypatch, seed, m, cal, ba, est, se, drops):
    y, d, x = _data(seed)
    f = mo.nn_att(y, d, x, m, cal, ba, "genetic", WEIGHTS)
    assert f.att == pytest.approx(est, abs=1e-8)
    assert f.n_dropped == drops
    if cal is None:
        assert f.se == pytest.approx(se, abs=1e-8)
    else:   # several covariates and a caliper: R's SE convention is matched only to ~1e-3 (documented)
        monkeypatch.setattr(mo, "R_CALIPER_SE", True)
        assert mo.nn_att(y, d, x, m, cal, ba, "genetic", WEIGHTS).se == pytest.approx(se, abs=2e-3)


def test_genetic_metric_is_a_weighted_mahalanobis_distance():
    _, _, x = _data(1)
    z = _mahalanobis_coordinates(x) * np.sqrt(WEIGHTS)
    cov = np.cov(x, rowvar=False)
    cov += np.eye(3) * 1e-9 * np.trace(cov)
    chol = np.linalg.cholesky(np.linalg.inv(cov))
    w = chol @ np.diag(WEIGHTS) @ chol.T
    dx = x[0] - x[1]
    assert np.sum((z[0] - z[1]) ** 2) == pytest.approx(dx @ w @ dx, rel=1e-10)


def test_genetic_search_improves_balance():
    df, _ = mw.matching_world(mw.MatchingWorldConfig(seed=1))
    y, d, x = df.Y.to_numpy(), df.D.to_numpy(), df[COVS].to_numpy()
    base = mo.balance(x, COVS, d, mo.nn_att(y, d, x)).std_diff.abs().max()
    w = mo.genetic_weights(y, d, x)
    tuned = mo.balance(x, COVS, d, mo.nn_att(y, d, x, metric="genetic", genetic_weights=w)).std_diff.abs().max()
    assert tuned < base


def test_balance_and_equivalence():
    y, d, x = _data(2)
    fit = mo.nn_att(y, d, x)
    b = mo.balance(x, COVS, d, fit, delta=0.2)
    pairs = np.array([x[t] - x[c].mean(axis=0) for t, c in fit.pairs])
    sd = x[d == 1].std(axis=0, ddof=1)
    assert list(b["std_diff"]) == pytest.approx(list(pairs.mean(axis=0) / sd))
    assert (b["ci90_low"] < b["std_diff"]).all() and (b["std_diff"] < b["ci90_high"]).all()
    assert list(b["smallest_delta"]) == pytest.approx(list(np.maximum(b["ci90_low"].abs(), b["ci90_high"].abs())))
    assert list(b["equivalent"]) == list(b["smallest_delta"] < 0.2)
    # TOST: equivalent at delta exactly when its p-value is below 5%
    for delta in (0.05, 0.1, 0.3):
        bd = mo.balance(x, COVS, d, fit, delta=delta)
        assert list(bd["equivalent"]) == list(bd["p_equivalence"] < 0.05)
    before = mo.balance(x, COVS, d, None)
    assert before["std_diff"].abs().max() > b["std_diff"].abs().max()


def test_more_neighbours_use_more_controls_and_caliper_drops():
    y, d, x = _data(2)
    one, four = mo.nn_att(y, d, x, 1), mo.nn_att(y, d, x, 4)
    assert four.n_controls_used > one.n_controls_used
    tight = mo.nn_att(y, d, x, 1, 0.1)
    assert tight.n_dropped > 0 and tight.n_treated + tight.n_dropped == d.sum()


def test_match_options_table():
    df, _ = mw.matching_world(mw.MatchingWorldConfig(n=600, seed=3))
    r = mo.match_options(df, "Y", "D", COVS, m=2, caliper=0.5)
    assert r.table["variant"].iloc[0] == "chosen" and len(r.table) == 6
    assert set(r.balance.columns) >= {"std_diff_before", "std_diff", "equivalent", "p_ttest"}
    r1 = mo.match_options(df, "Y", "D", COVS)
    assert len(r1.table) == 5          # the chosen variant is not repeated


def test_errors():
    y, d, x = _data(1)
    with pytest.raises(LocalizedError) as exc:
        mo.nn_att(y, d, x, metric="euclid")
    assert exc.value.msg.key == "err.match_metric"
    with pytest.raises(LocalizedError) as exc:
        mo.nn_att(y, d, x, m=0)
    assert exc.value.msg.key == "err.match_m"
    with pytest.raises(LocalizedError) as exc:
        mo.nn_att(y, d, x, 1, 1e-6)
    assert exc.value.msg.key == "err.match_caliper_empty"


def test_locale_keys_in_both_languages():
    en, fr = (json.loads((LOCALES / f"{lang}.json").read_text(encoding="utf-8")) for lang in ("en", "fr"))
    keys = [k for k in en if k.startswith(("mo.", "err.match_"))]
    assert len(keys) > 50 and all(k in fr for k in keys)
    assert en["mo.validation"] != "TBD" and fr["mo.validation"] != "TBD"


def test_section_on_the_matching_page():
    from test_methods_page_tools import _app_with_result
    at = _app_with_result("matching")
    assert any("Matching choices" in e.label for e in at.expander)
    assert any("Hartman" in c.value for c in at.caption)
