"""Threshold blocking, matched tuples, matched pairs with noncompliance (lectures 18-19): estimators/design_extensions.py."""
import json
from pathlib import Path

import numpy as np
import pytest

from causal_lab.estimators import design_extensions as X
from causal_lab.estimators.blocked import brs_se
from causal_lab.utils.i18n import LocalizedError
from causal_lab.utils.references import METHOD_REFERENCES, REFERENCES

LOCALES = Path(__file__).resolve().parents[1] / "locales"


def test_threshold_blocks_have_at_least_two_units_and_keep_clusters_together():
    rng = np.random.default_rng(0)
    x = X.clustered_covariates(60, 2, rng, spread=0.01)
    b = X.threshold_blocks(x)
    assert np.bincount(b).min() >= 2
    # every tight cluster of three ends up in one block
    assert all(len(set(b[3 * k:3 * k + 3])) == 1 for k in range(20))
    p = X.greedy_pairs(x)
    assert (np.bincount(p) == 2).all()
    assert X.max_within_distance(x, b)[0] < X.max_within_distance(x, p)[0]


def test_assignment_treats_about_half_in_each_block():
    rng = np.random.default_rng(1)
    b = np.repeat(np.arange(50), 3)
    d = np.mean([X.assign_within(b, rng) for _ in range(400)], axis=0)
    assert np.allclose(d, 0.5, atol=0.1)


def test_tuple_se_reduces_to_bai_romano_shaikh_for_pairs():
    rng = np.random.default_rng(2)
    diffs = rng.normal(1, 1, 41)
    assert X.tuple_se(diffs, 2)[1] == pytest.approx(brs_se(diffs))


def test_pair_late_estimates_and_wald_identity():
    rng = np.random.default_rng(3)
    n = 200
    pair = np.repeat(np.arange(n // 2), 2)
    z = np.tile([1.0, 0.0], n // 2)
    d = z * (rng.random(n) < 0.7)
    y = 2 * d + rng.normal(size=n)
    r = X.pair_late(y, d, z, pair).set_index("quantity")
    itt_y = y[z == 1].mean() - y[z == 0].mean()
    itt_d = d[z == 1].mean() - d[z == 0].mean()
    assert r.loc["itt_y", "estimate"] == pytest.approx(itt_y) and r.loc["late", "estimate"] == pytest.approx(itt_y / itt_d)
    assert (r[["se_paired", "se_pairs_of_pairs"]] > 0).all().all()
    with pytest.raises(LocalizedError) as exc:
        X.pair_late(y, np.zeros(n), z, pair)
    assert exc.value.msg.key == "err.dx_weak"
    with pytest.raises(LocalizedError) as exc:
        X.pair_late(y, d, np.ones(n), pair)
    assert exc.value.msg.key == "err.dx_pairs"


def test_studies_show_the_expected_ordering():
    b = X.blocking_study(n=60, reps=60, seed=4).set_index("design")
    assert b.loc["threshold", "sd"] < b.loc["complete", "sd"] and b.loc["threshold", "max_dist"] < b.loc["pairs", "max_dist"]
    t = X.tuple_study(n=200, reps=150, seed=5)
    inter = t[t.contrast == "interaction"].set_index(["design", "se_type"])["sd"]
    assert inter[("tuples", "pairs_of_tuples")] < inter[("complete", "neyman")]
    c = X.compliance_study(n_pairs=100, reps=150, seed=6).set_index("se_type")["mean_se"]
    assert c["se_pairs_of_pairs"] < c["se_paired"] < c["se_unpaired"]
    with pytest.raises(LocalizedError) as exc:
        X.tuple_study(n=30)
    assert exc.value.msg.key == "err.dx_tuples"


def test_locale_keys_and_references():
    en, fr = (json.loads((LOCALES / f"{lang}.json").read_text(encoding="utf-8")) for lang in ("en", "fr"))
    keys = [k for k in en if k.startswith(("dx.", "err.dx"))]
    assert len(keys) > 50 and all(k in fr for k in keys)
    assert "PENDING" not in en["dx.validation"] + fr["dx.validation"]
    assert all(item.split(":")[0] in REFERENCES for item in METHOD_REFERENCES["design_extensions"])


def test_section_on_the_rct_page():
    from test_methods_page_tools import _app_with_result
    at = _app_with_result("rct")
    assert not at.exception, [e.message for e in at.exception]
    assert any("threshold blocking" in e.label for e in at.expander)
    at.toggle(key="dx_run").set_value(True)
    at.number_input(key="dx_reps").set_value(20)
    at.run(timeout=600)
    assert not at.exception, [e.message for e in at.exception]
    assert any("Higgins" in c.value for c in at.caption)
