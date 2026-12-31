"""Causal graphs and the choice of controls (course lectures 2 and 6).

No R package for graphs is installed (dagitty, pcalg). The checks are exact:
two independent computations of d-separation and of the adjustment criterion
must agree on random graphs, and in linear Gaussian models a valid adjustment
set must give the total effect exactly while an invalid one must not (random
coefficients). The verdicts on the catalogue are those of Cinelli, Forney &
Pearl (2024).
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from causal_lab.estimators.dag import (
    CATALOGUE,
    adjustment_sets,
    analyse,
    catalogue_dag,
    coefficients,
    covariance,
    d_separated,
    is_adjustment_set,
    is_adjustment_set_by_paths,
    make_dag,
    minimal_sets,
    optimal_set,
    parse_dag,
    path_blocker,
    paths,
    population_ols,
    sample_ols,
    satisfies_backdoor,
    simulate,
    to_dot,
    total_effect,
)
from causal_lab.utils.i18n import LocalizedError


def _random_dags(count, seed=1, k=7, p=0.35):
    rng = np.random.default_rng(seed)
    names = [f"V{i}" for i in range(k)]
    out = []
    while len(out) < count:
        edges = [(names[i], names[j]) for i in range(k) for j in range(i + 1, k) if rng.random() < p]
        if len(edges) < 2:
            continue
        g = make_dag(edges)
        latent = [v for v in g.nodes if rng.random() < 0.2]
        g = make_dag(edges, latent)
        if len(g.observed) < 2:
            continue
        d, y = rng.choice(list(g.observed), 2, replace=False)
        out.append((g, str(d), str(y), int(rng.integers(10 ** 9))))
    return out


def test_parser_chains_reverse_arrows_and_errors():
    g = parse_dag("A -> B -> C\nD <- C; A -> D", "B")
    assert g.edges == {("A", "B"), ("B", "C"), ("C", "D"), ("A", "D")}
    assert g.latent == {"B"} and g.observed == ("A", "C", "D")
    for text, latent in (("A -> B -> A", ""), ("A B", ""), ("A ->", ""), ("A -> B", "Q"), ("", ""),
                         ("1A -> B", "")):
        with pytest.raises(LocalizedError):
            parse_dag(text, latent)


def test_d_separation_by_paths_equals_the_moral_graph():
    rng = np.random.default_rng(0)
    checked = 0
    for g, _, _, _ in _random_dags(150, seed=0):
        for _ in range(6):
            a, b = rng.choice(list(g.nodes), 2, replace=False)
            z = [v for v in g.nodes if v not in (a, b) and rng.random() < 0.4]
            by_paths = all(path_blocker(g, p, z) is not None for p in paths(g, a, b))
            assert d_separated(g, {a}, {b}, z) == by_paths
            checked += 1
    assert checked == 900


def test_valid_sets_give_the_total_effect_and_invalid_ones_do_not():
    """Linear Gaussian models with random coefficients, every subset of observed nodes."""
    n_valid = n_invalid = 0
    for g, d, y, seed in _random_dags(200):
        b = coefficients(g, seed=seed)
        s = covariance(b)
        truth = total_effect(g, b, d, y)
        others = [v for v in g.observed if v not in (d, y)]
        for r in range(len(others) + 1):
            for z in itertools.combinations(others, r):
                valid = is_adjustment_set(g, d, y, z)
                assert valid == is_adjustment_set_by_paths(g, d, y, z)
                coef, _ = population_ols(g, s, d, y, z)
                if valid:
                    assert coef == pytest.approx(truth, abs=1e-9)
                    n_valid += 1
                else:
                    assert abs(coef - truth) > 1e-8
                    n_invalid += 1
    assert n_valid > 300 and n_invalid > 300


def test_the_optimal_set_has_the_smallest_asymptotic_variance():
    found = 0
    for g, d, y, seed in _random_dags(200, seed=3):
        o = optimal_set(g, d, y)
        if o is None:
            continue
        s = covariance(coefficients(g, seed=seed))
        best = population_ols(g, s, d, y, o)[1]
        assert all(population_ols(g, s, d, y, v)[1] >= best - 1e-10 for v in adjustment_sets(g, d, y))
        found += 1
    assert found > 50


@pytest.mark.parametrize("key", list(CATALOGUE))
def test_catalogue_verdicts_of_cinelli_forney_pearl(key):
    g, d, y, z = catalogue_dag(key)
    entry = CATALOGUE[key]
    b = coefficients(g)
    s = covariance(b)
    truth = total_effect(g, b, d, y)
    bias_without = population_ols(g, s, d, y, ())[0] - truth
    bias_with, sd_with = population_ols(g, s, d, y, (z,))
    bias_with -= truth
    without, with_z = is_adjustment_set(g, d, y, ()), is_adjustment_set(g, d, y, {z})
    if entry["verdict"] == "good":
        assert not without and with_z and abs(bias_without) > 0.05
    elif entry["verdict"] == "bad":
        assert not with_z and abs(bias_with) > abs(bias_without) + 0.05
    elif entry["verdict"] == "neutral":
        assert without and with_z
        sd_without = population_ols(g, s, d, y, ())[1]
        assert (sd_with < sd_without) == (entry["precision"] == "+")
    else:
        assert not without and not with_z and not adjustment_sets(g, d, y)


def test_model_10_amplifies_the_bias_for_every_coefficient():
    """Cinelli, Forney & Pearl (2024), appendix: |bias with Z| > |bias without| always."""
    g, d, y, z = catalogue_dag("model_10")
    for seed in range(50):
        b = coefficients(g, seed=seed)
        s = covariance(b)
        truth = total_effect(g, b, d, y)
        assert abs(population_ols(g, s, d, y, (z,))[0] - truth) > abs(population_ols(g, s, d, y, ())[0] - truth)


def test_back_door_is_sufficient_but_not_necessary():
    g, d, y, z = catalogue_dag("model_14")       # Z a child of X only
    assert is_adjustment_set(g, d, y, {z}) and not satisfies_backdoor(g, d, y, {z})
    for g, d, y, _ in _random_dags(100, seed=5):
        others = [v for v in g.observed if v not in (d, y)]
        for r in range(len(others) + 1):
            for zs in itertools.combinations(others, r):
                if satisfies_backdoor(g, d, y, zs):
                    assert is_adjustment_set(g, d, y, zs)


def test_minimal_sets_and_the_lecture_examples():
    g = parse_dag("U -> D; U -> X; X -> Y; D -> Y; W -> D; W -> Y", "U")
    valid = adjustment_sets(g, "D", "Y")
    assert set(map(frozenset, ({"X", "W"},))) == set(minimal_sets(valid))
    assert optimal_set(g, "D", "Y") == {"X", "W"}
    with pytest.raises(LocalizedError):
        adjustment_sets(g, "U", "Y")


def test_sample_ols_matches_statsmodels_hc2():
    g, d, y, z = catalogue_dag("model_1")
    df = simulate(g, coefficients(g), 400, 7)
    est, se = sample_ols(df, d, y, [z])
    fit = sm.OLS(df[y], sm.add_constant(df[[d, z]])).fit(cov_type="HC2")
    assert est == pytest.approx(fit.params[d], abs=1e-10)
    assert se == pytest.approx(fit.bse[d], abs=1e-10)


def test_analyse_report_and_dot():
    g, d, y, z = catalogue_dag("model_7")
    rep = analyse(g, d, y, [z])
    assert not rep.adjustment and not rep.backdoor
    assert set(rep.paths["kind"]) == {"causal", "backdoor"}
    opened = rep.paths[rep.paths["kind"] == "backdoor"]
    assert opened["open"].all()                       # conditioning on the collider Z opens X <- U1 -> Z <- U2 -> Y
    roles = dict(zip(rep.comparison["set"], rep.comparison["valid"]))
    assert roles["{}"] and not roles["{Z}"]
    dot = to_dot(g, d, y, [z])
    assert '"U1" [style=dashed]' in dot and '"Z" [shape=box, penwidth=2]' in dot


def test_dag_section_on_the_matching_page():
    from test_methods_page_tools import _app_with_result
    at = _app_with_result("matching")
    assert any("DAG" in e.label for e in at.expander)
    assert any("Cinelli" in c.value for c in at.caption)
