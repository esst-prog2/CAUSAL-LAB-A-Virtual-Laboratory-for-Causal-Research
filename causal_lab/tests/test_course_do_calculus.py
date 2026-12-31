"""The do-calculus and the front-door criterion (course lecture 2).

The rules are checked against interventions computed directly: in a linear
Gaussian model, do(X) removes the arrows into X, and X keeps its own error so
that every value is reached; P(y | do(x), w) is then the Gaussian regression
of Y on X and W in that model. Whenever a rule's d-separation holds, the two
sides it equates must be the same regression (coefficients and residual
covariance), for random coefficients. The front-door criterion is computed
twice (d-separation in mutilated graphs, and path by path) and the two must
agree; in linear models a valid front-door set must give the total effect.
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from causal_lab.estimators.dag import coefficients, covariance, make_dag, parse_dag, satisfies_backdoor, simulate, total_effect
from causal_lab.estimators.do_calculus import (
    CATALOGUE,
    analyse,
    backdoor_derivation,
    catalogue_dag,
    frontdoor_derivation,
    frontdoor_sets,
    mutilate,
    population_frontdoor,
    rule,
    sample_frontdoor,
    satisfies_frontdoor,
    satisfies_frontdoor_by_paths,
)
from test_course_dag import _random_dags
from causal_lab.utils.i18n import LocalizedError


def _regression(g, b, cut, y, regressors):
    """Coefficients and residual covariance of Y on the regressors after do(cut)."""
    b = b.copy()
    for v in cut:
        b[:, g.nodes.index(v)] = 0.0
    s = covariance(b)
    iy = [g.nodes.index(v) for v in y]
    ix = [g.nodes.index(v) for v in regressors]
    if not ix:
        return np.zeros((0, len(iy))), s[np.ix_(iy, iy)]
    beta = np.linalg.solve(s[np.ix_(ix, ix)], s[np.ix_(ix, iy)])
    return beta, s[np.ix_(iy, iy)] - s[np.ix_(iy, ix)] @ beta


def _sides(g, b, k, y, x, z, w):
    """The two distributions a rule equates, as regressions on (X, Z, W)."""
    x, z, w = list(x), list(z), list(w)
    full = x + z + w
    if k == 1:
        lhs = _regression(g, b, x, y, full)
        rhs = _regression(g, b, x, y, x + w)
    elif k == 2:
        lhs = _regression(g, b, x + z, y, full)
        rhs = _regression(g, b, x, y, full)
    else:
        lhs = _regression(g, b, x + z, y, full)
        rhs = _regression(g, b, x, y, x + w)
    if k in (1, 3):     # the right side does not depend on z: zero coefficients
        beta = np.zeros((len(full), len(y)))
        beta[:len(x)] = rhs[0][:len(x)]
        beta[len(x) + len(z):] = rhs[0][len(x):]
        rhs = (beta, rhs[1])
    return lhs, rhs


def _gap(lhs, rhs):
    return max(np.abs(lhs[0] - rhs[0]).max(initial=0.0), np.abs(lhs[1] - rhs[1]).max())


def test_the_lecture_derivation_of_the_adjustment_formula():
    g, d, y, _ = catalogue_dag("lecture")
    steps = backdoor_derivation(g, d, y, ["X"])
    first, total, third, result = steps
    assert (first.check.rule, first.check.lhs, first.check.rhs) == (2, "P(Y | do(D), X)", "P(Y | D, X)")
    assert first.check.out_of == ("D",) and first.check.holds                 # (Y _||_ D | X) in G_{D-underbar}
    assert total.rhs == "sum_{X} P(Y | do(D), X) P(X | do(D))"
    assert (third.check.rule, third.check.lhs, third.check.rhs) == (3, "P(X | do(D))", "P(X)")
    assert third.check.into == ("D",) and third.check.holds                   # (X _||_ D) in G_{D-bar}
    assert result.rhs == "sum_{X} P(Y | D, X) P(X)"
    assert not backdoor_derivation(g, d, y, [])[0].check.holds                # X confounds: P(Y | do(D)) != P(Y | D)


def test_mutilated_graphs():
    g = parse_dag("U -> D; U -> Y; D -> M; M -> Y", "U")
    assert mutilate(g, into=["D"]).edges == {("U", "Y"), ("D", "M"), ("M", "Y")}
    assert mutilate(g, out_of=["D", "M"]).edges == {("U", "D"), ("U", "Y")}
    assert mutilate(g, into=["M"], out_of=["M"]).latent == g.latent


def test_rules_equate_the_interventional_distributions_they_claim():
    rng = np.random.default_rng(7)
    held = {1: 0, 2: 0, 3: 0}
    failed_and_differ = {1: [0, 0], 2: [0, 0], 3: [0, 0]}
    for g, _, _, seed in _random_dags(60, seed=3, k=6, p=0.4):
        b = coefficients(g, seed=seed)
        for _ in range(8):
            nodes = list(g.nodes)
            rng.shuffle(nodes)
            ny, nz, nx, nw = 1, 1, int(rng.integers(0, 2)), int(rng.integers(0, 2))
            y, z = nodes[:ny], nodes[ny:ny + nz]
            x, w = nodes[ny + nz:ny + nz + nx], nodes[ny + nz + nx:ny + nz + nx + nw]
            for k in (1, 2, 3):
                check = rule(g, k, y, x, z, w)
                gap = _gap(*_sides(g, b, k, y, x, z, w))
                if check.holds:
                    held[k] += 1
                    assert gap < 1e-9, (k, g.edges, y, x, z, w, gap)
                else:
                    failed_and_differ[k][0] += 1
                    failed_and_differ[k][1] += gap > 1e-8
    assert min(held.values()) > 30
    for k, (failed, differ) in failed_and_differ.items():
        assert failed > 30 and differ == failed, (k, failed, differ)       # generic coefficients: never equal


def test_rule_3_uses_the_z_nodes_that_are_not_ancestors_of_w():
    g = parse_dag("Z -> W; W -> Y; U -> Z; U -> Y", "U")
    # P(y | do(z), w) = P(y | w) fails: Z is an ancestor of W, so its incoming arrows stay and Z <- U -> Y opens
    check = rule(g, 3, ["Y"], z=["Z"], w=["W"])
    assert check.into == () and not check.holds
    g2 = parse_dag("Z -> Y; W -> Y", "")
    check2 = rule(g2, 3, ["Y"], z=["Z"], w=["W"])
    assert check2.into == ("Z",) and not check2.holds                        # Z -> Y is a direct effect


def test_frontdoor_criterion_by_d_separation_equals_the_path_definition():
    agree = valid = 0
    for g, d, y, _ in _random_dags(150, seed=11, k=6, p=0.45):
        others = [v for v in g.observed if v not in (d, y)]
        for r in range(1, min(3, len(others)) + 1):
            for m in itertools.combinations(others, r):
                a, b = satisfies_frontdoor(g, d, y, m), satisfies_frontdoor_by_paths(g, d, y, m)
                assert a == b, (g.edges, g.latent, d, y, m)
                agree += 1
                valid += a
    assert agree > 500 and valid > 20


def test_each_criterion_licenses_every_step_of_its_derivation():
    fronts = backs = 0
    for g, d, y, _ in _random_dags(200, seed=5, k=6, p=0.45):
        for m in frontdoor_sets(g, d, y):
            assert all(s.check.holds for s in frontdoor_derivation(g, d, y, m) if s.check), (g.edges, d, y, m)
            fronts += 1
        others = [v for v in g.observed if v not in (d, y)]
        for r in range(len(others) + 1):
            for z in itertools.combinations(others, r):
                if satisfies_backdoor(g, d, y, z):
                    assert all(s.check.holds for s in backdoor_derivation(g, d, y, z) if s.check)
                    backs += 1
    assert fronts > 10 and backs > 50


def test_a_frontdoor_set_gives_the_total_effect_in_linear_models():
    checked = 0
    for g, d, y, seed in _random_dags(300, seed=2, k=6, p=0.45):
        b = coefficients(g, seed=seed)
        s = covariance(b)
        for m in frontdoor_sets(g, d, y):
            assert abs(population_frontdoor(g, s, d, y, m) - total_effect(g, b, d, y)) < 1e-10
            checked += 1
    assert checked > 10
    for key, biased in (("front_door", False), ("front_door_two", False),
                        ("front_door_confounded", True), ("front_door_direct", True)):
        g, d, y, m = catalogue_dag(key)
        for seed in range(5):
            b = coefficients(g, seed=seed)
            gap = population_frontdoor(g, covariance(b), d, y, m) - total_effect(g, b, d, y)
            assert (abs(gap) > 1e-3) == biased, (key, seed, gap)


def test_catalogue_strategies():
    expected = {"lecture": "backdoor", "front_door": "frontdoor", "front_door_two": "frontdoor",
                "front_door_confounded": "none", "front_door_direct": "none"}
    assert set(CATALOGUE) == set(expected)
    for key, strategy in expected.items():
        g, d, y, m = catalogue_dag(key)
        rep = analyse(g, d, y, m)
        assert rep.derivation == strategy
        valid = rep.comparison[rep.comparison["valid"]]
        if strategy == "none":
            assert valid.empty and not all(s.check.holds for s in rep.steps if s.check)
        else:
            assert (valid["bias"].abs() < 1e-10).all() and len(valid) >= 1
        assert not rep.comparison.iloc[0]["valid"]                          # every catalogue graph is confounded
    g, d, y, _ = catalogue_dag("front_door_two")
    assert frontdoor_sets(g, d, y) == [frozenset({"M1", "M2"})]            # neither mediator alone


def test_frontdoor_bootstrap_se_matches_the_sampling_spread():
    g, d, y, m = catalogue_dag("front_door")
    b = coefficients(g, 0.7)
    truth = total_effect(g, b, d, y)
    est, ses = [], []
    for seed in range(150):
        e, se = sample_frontdoor(simulate(g, b, 800, seed), d, y, m, seed)
        est.append(e)
        ses.append(se)
    est = np.array(est)
    assert abs(est.mean() - truth) < 3 * est.std() / np.sqrt(len(est))
    assert 0.85 < np.mean(ses) / est.std() < 1.15


def test_errors():
    g, d, y, m = catalogue_dag("front_door")
    with pytest.raises(LocalizedError):
        rule(g, 2, ["Y"], x=["D"], z=["D"])                                  # overlapping sets
    with pytest.raises(LocalizedError):
        rule(g, 1, [], z=["D"])
    with pytest.raises(LocalizedError):
        rule(g, 4, ["Y"], z=["D"])
    with pytest.raises(LocalizedError):
        frontdoor_derivation(g, d, y, ["D"])
    with pytest.raises(LocalizedError):
        analyse(g, "U", y)                                                   # latent treatment
    assert not satisfies_frontdoor(g, d, y, ["U"])                           # latent mediators do not count
    g2 = make_dag([("D", "Y")])
    assert frontdoor_sets(g2, "D", "Y") == []


def test_locale_keys_and_references():
    import json
    from causal_lab.utils.references import METHOD_REFERENCES
    root = Path(__file__).resolve().parent.parent
    en = json.loads((root / "locales" / "en.json").read_text(encoding="utf-8"))
    fr = json.loads((root / "locales" / "fr.json").read_text(encoding="utf-8"))
    keys = [k for k in en if k.startswith("dc.") or k.startswith("err.dc_")]
    assert len(keys) > 30 and all(k in fr for k in keys)
    for key in CATALOGUE:
        assert f"dc.model.{key}" in en and f"dc.why.{key}" in en
    assert "do_calculus" in METHOD_REFERENCES


def test_do_calculus_section_on_the_matching_page():
    from test_methods_page_tools import _app_with_result
    at = _app_with_result("matching")
    assert any("do-calculus" in e.label for e in at.expander)

    def derivation(app):
        tables = [d.value for d in app.dataframe if "Equality" in d.value.columns]
        assert len(tables) == 1
        return tables[0]

    lecture = derivation(at)
    assert lecture["Equality"].iloc[-1] == "P(Y | do(D)) = sum_{X} P(Y | D, X) P(X)"
    assert (lecture["Holds in this graph"].replace("", "yes") == "yes").all()
    assert any(e.value.startswith("P(Y | do(D)) = P(Y | D)") and "fails" in e.value for e in at.error)  # X confounds
    at.multiselect(key="dc_rw_lecture").set_value(["X"]).run()
    assert any(s.value.startswith("P(Y | do(D), X) = P(Y | D, X)") and "holds" in s.value for s in at.success)
    at.selectbox(key="dc_model").set_value("front_door").run()
    assert not at.exception
    front = derivation(at)
    assert front["Equality"].iloc[-1] == "P(Y | do(D)) = sum_{M} P(M | D) sum_{D'} P(Y | M, D') P(D')"
    assert (front["Holds in this graph"] != "no").all() and len(front) == 8
    assert any("P(Y | do(D)) = P(Y | D)" in e.value and "fails" in e.value for e in at.error)   # U confounds
    at.selectbox(key="dc_model").set_value("front_door_direct").run()
    assert (derivation(at)["Holds in this graph"] == "no").sum() == 1
