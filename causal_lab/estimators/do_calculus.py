"""
The do-calculus and identification beyond adjustment (course lecture 2).

Pearl's three rules (Pearl 2009, theorem 3.4.1) rewrite an interventional
distribution when a d-separation holds in a graph with some arrows removed.
G with the arrows into X removed is written G_{X-bar}, with the arrows out of
Z removed G_{Z-underbar}.

* Rule 1 (insertion/deletion of observations):
  P(y | do(x), z, w) = P(y | do(x), w) if (Y _||_ Z | X, W) in G_{X-bar}.
* Rule 2 (action/observation exchange):
  P(y | do(x), do(z), w) = P(y | do(x), z, w) if (Y _||_ Z | X, W) in
  G_{X-bar, Z-underbar}.
* Rule 3 (insertion/deletion of actions):
  P(y | do(x), do(z), w) = P(y | do(x), w) if (Y _||_ Z | X, W) in
  G_{X-bar, Z(W)-bar}, where Z(W) is the set of Z-nodes that are not
  ancestors of any W-node in G_{X-bar}.

`rule` checks one rule on any graph. Two derivations are written out step by
step, each rule with the d-separation that licenses it:

* the adjustment formula P(y | do(d)) = sum_z P(y | d, z) P(z), from rule 2
  and rule 3, as on the lecture's slide 25;
* the front-door formula P(y | do(d)) = sum_m P(m | d) sum_d' P(y | m, d')
  P(d'), from rules 2 and 3 applied five times (Pearl 2009, section 3.3.2).
  It identifies the effect when an unobserved confounder of D and Y rules
  out every adjustment set, provided a set M of observed mediators meets the
  front-door criterion (Pearl 2009, definition 3.3.3): M intercepts every
  directed path from D to Y, no back-door path from D to M is open, and D
  blocks every back-door path from M to Y. `satisfies_frontdoor` checks the
  criterion through d-separation in mutilated graphs; the tests check it
  against the path-by-path definition on random graphs.

Linear Gaussian models check the result exactly, with the tools of
`estimators.dag`: the front-door estimate is sum_j a_j b_j, with a_j the
coefficient of D in the regression of M_j on D and b the coefficients of M in
the regression of Y on M and D. When M meets the criterion its population
value equals the total effect of D on Y. A general identification algorithm
(Shpitser & Pearl 2006, which decides any graph) is not implemented: when
neither adjustment nor the front door applies, the page says only that these
two strategies fail.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

from causal_lab.estimators.dag import (
    DAG,
    MAX_CANDIDATES,
    _check,
    adjustment_sets,
    coefficients,
    covariance,
    d_separated,
    is_adjustment_set,
    minimal_sets,
    parse_dag,
    path_blocker,
    paths,
    population_ols,
    sample_ols,
    satisfies_backdoor,
    simulate,
    total_effect,
)
from causal_lab.utils.i18n import LocalizedError

BOOTSTRAP = 200      # resamples for the standard error of the front-door estimate


# ---------------------------------------------------------------- the rules
def mutilate(g: DAG, into=(), out_of=()) -> DAG:
    """g without the arrows into the nodes of `into` and out of the nodes of `out_of`."""
    into, out_of = set(into), set(out_of)
    return DAG(g.nodes, frozenset(e for e in g.edges if e[1] not in into and e[0] not in out_of), g.latent)


@dataclass(frozen=True)
class RuleCheck:
    rule: int
    holds: bool
    graph: DAG               # the mutilated graph the d-separation is read in
    into: tuple              # arrows into these nodes removed
    out_of: tuple            # arrows out of these nodes removed
    given: tuple             # the conditioning set X + W of the d-separation
    y: tuple
    z: tuple
    lhs: str
    rhs: str


def _names(g: DAG, vs) -> tuple:
    return tuple(v for v in g.nodes if v in set(vs))


def _prob(y, do=(), given=()) -> str:
    parts = [f"do({', '.join(do)})"] if do else []
    parts += list(given)
    return f"P({', '.join(y)} | {', '.join(parts)})" if parts else f"P({', '.join(y)})"


def _do(*sets) -> str:
    return ", ".join(v for s in sets for v in s)


def rule(g: DAG, k: int, y, x=(), z=(), w=()) -> RuleCheck:
    """Check rule k of the do-calculus for disjoint sets y, x, z, w (z and y non-empty)."""
    y, x, z, w = (_names(g, s) for s in (y, x, z, w))
    sets = [set(s) for s in (y, x, z, w)]
    if not y or not z or len(set().union(*sets)) < sum(len(s) for s in sets):
        raise LocalizedError("err.dc_sets")
    for v in set().union(*sets):
        if v not in g.nodes:
            raise LocalizedError("err.dag_node", name=v)
    gx = mutilate(g, into=x)
    if k == 1:
        into, out_of = x, ()
        lhs, rhs = _prob(y, x, z + w), _prob(y, x, w)
    elif k == 2:
        into, out_of = x, z
        lhs = f"P({', '.join(y)} | {', '.join(['do(' + _do(x, z) + ')'] + list(w))})" if x else \
            _prob(y, z, w)
        rhs = _prob(y, x, z + w)
    elif k == 3:
        an_w = gx.ancestors(set(w)) if w else set()
        zw = tuple(v for v in z if v not in an_w)
        into, out_of = x + zw, ()
        lhs = f"P({', '.join(y)} | {', '.join(['do(' + _do(x, z) + ')'] + list(w))})" if x else \
            _prob(y, z, w)
        rhs = _prob(y, x, w)
    else:
        raise LocalizedError("err.dc_rule", k=k)
    graph = mutilate(g, into=into, out_of=out_of)
    holds = d_separated(graph, set(y), set(z), set(x) | set(w))
    return RuleCheck(k, holds, graph, tuple(into), tuple(out_of), x + w, y, z, lhs, rhs)


# ------------------------------------------------------------ derivations
@dataclass(frozen=True)
class Step:
    kind: str                # "rule", "probability" (law of total probability) or "result"
    lhs: str
    rhs: str
    check: RuleCheck | None = None


def _total(y, do, over) -> Step:
    """P(y | do(d)) = sum over `over` of P(y | do(d), over) P(over | do(d))."""
    return Step("probability", _prob(y, do),
                f"sum_{{{', '.join(over)}}} {_prob(y, do, over)} {_prob(over, do)}")


def backdoor_derivation(g: DAG, d: str, y: str, z) -> list[Step]:
    """The adjustment formula from rules 2 and 3 (lecture 2, slide 25)."""
    _check(g, d, y)
    z = _names(g, z)
    if not z:
        return [Step("rule", "", "", rule(g, 2, [y], z=[d])),
                Step("result", _prob([y], [d]), _prob([y], given=[d]))]
    return [Step("rule", "", "", rule(g, 2, [y], z=[d], w=z)),
            _total([y], [d], z),
            Step("rule", "", "", rule(g, 3, z, z=[d])),
            Step("result", _prob([y], [d]), f"sum_{{{', '.join(z)}}} {_prob([y], given=(d,) + z)} {_prob(z)}")]


def frontdoor_derivation(g: DAG, d: str, y: str, m) -> list[Step]:
    """The front-door formula from rules 2 and 3 (Pearl 2009, section 3.3.2)."""
    _check(g, d, y)
    m = _names(g, m)
    if not m or d in m or y in m:
        raise LocalizedError("err.dc_mediators")
    ms, dp = ", ".join(m), d + "'"
    return [Step("rule", "", "", rule(g, 2, m, z=[d])),
            _total([y], m, [d]),
            Step("rule", "", "", rule(g, 3, [d], z=m)),
            Step("rule", "", "", rule(g, 2, [y], z=m, w=[d])),
            _total([y], [d], m),
            Step("rule", "", "", rule(g, 2, [y], x=[d], z=m)),
            Step("rule", "", "", rule(g, 3, [y], x=m, z=[d])),
            Step("result", _prob([y], [d]),
                 f"sum_{{{ms}}} {_prob(m, given=[d])} sum_{{{dp}}} {_prob([y], given=m + (dp,))} P({dp})")]


# ------------------------------------------------------ the front-door criterion
def _directed_reach(g: DAG, start: str, removed) -> set[str]:
    removed, out, stack = set(removed), {start}, [start]
    while stack:
        for c in g.children(stack.pop()):
            if c not in out and c not in removed:
                out.add(c)
                stack.append(c)
    return out


def satisfies_frontdoor(g: DAG, d: str, y: str, m) -> bool:
    """Pearl's front-door criterion, by d-separation in mutilated graphs."""
    m = set(m)
    if not m or m & g.latent or d in m or y in m:
        return False
    if y in _directed_reach(g, d, m):                                    # (i) a directed path avoids M
        return False
    if not d_separated(mutilate(g, out_of=[d]), {d}, m, set()):          # (ii) open back-door path D ... M
        return False
    return d_separated(mutilate(g, out_of=m), m, {y}, {d})              # (iii) back-door M ... Y not blocked by D


def satisfies_frontdoor_by_paths(g: DAG, d: str, y: str, m) -> bool:
    """The same criterion, path by path (used to cross-check). With several
    mediators, a path from one of them counts only if no other one lies on
    it: a longer path is covered by its last segment from M, and this is the
    d-separation of the sets that rules 2 and 3 need."""
    m = set(m)
    if not m or m & g.latent or d in m or y in m:
        return False
    for p in paths(g, d, y):
        directed = all((a, b) in g.edges for a, b in zip(p, p[1:]))
        if directed and not set(p[1:-1]) & m:
            return False
    for v in m:
        for p in paths(g, d, v):
            if not set(p[1:-1]) & m and (p[1], d) in g.edges and path_blocker(g, p, set()) is None:
                return False
        for p in paths(g, v, y):
            if not set(p[1:-1]) & m and (p[1], v) in g.edges and path_blocker(g, p, {d}) is None:
                return False
    return True


def frontdoor_sets(g: DAG, d: str, y: str) -> list[frozenset]:
    """Every set of observed nodes meeting the front-door criterion, smallest first."""
    _check(g, d, y)
    candidates = [v for v in g.observed if v not in (d, y)]
    if len(candidates) > MAX_CANDIDATES:
        raise LocalizedError("err.dag_too_large", n=len(candidates), limit=MAX_CANDIDATES)
    return [frozenset(c) for k in range(1, len(candidates) + 1)
            for c in itertools.combinations(candidates, k) if satisfies_frontdoor(g, d, y, c)]


# -------------------------------------------------------- linear estimates
def population_frontdoor(g: DAG, s: np.ndarray, d: str, y: str, m) -> float:
    """sum_j a_j b_j from the population covariance s."""
    i, iy = g.nodes.index(d), g.nodes.index(y)
    im = [g.nodes.index(v) for v in m]
    a = s[i, im] / s[i, i]
    rx = im + [i]
    b = np.linalg.solve(s[np.ix_(rx, rx)], s[rx, iy])[:len(im)]
    return float(a @ b)


def _frontdoor_sample(dv: np.ndarray, mv: np.ndarray, yv: np.ndarray) -> float:
    dc = dv - dv.mean()
    a = dc @ (mv - mv.mean(axis=0)) / (dc @ dc)
    x = np.column_stack([np.ones(len(dv)), mv, dv])
    b = np.linalg.lstsq(x, yv, rcond=None)[0][1:1 + mv.shape[1]]
    return float(a @ b)


def sample_frontdoor(df: pd.DataFrame, d: str, y: str, m, seed: int = 0) -> tuple[float, float]:
    """The front-door estimate on a sample and its bootstrap standard error."""
    dv, mv, yv = df[d].to_numpy(), df[list(m)].to_numpy(), df[y].to_numpy()
    est = _frontdoor_sample(dv, mv, yv)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(BOOTSTRAP):
        idx = rng.integers(0, len(dv), len(dv))
        draws.append(_frontdoor_sample(dv[idx], mv[idx], yv[idx]))
    return est, float(np.std(draws, ddof=1))


# ---------------------------------------------------------------- the report
@dataclass(frozen=True)
class DoReport:
    adjustment: list         # minimal valid adjustment sets
    frontdoor: list          # minimal front-door sets
    derivation: str          # "backdoor", "frontdoor" or "none"
    steps: list
    comparison: pd.DataFrame
    truth: float


def analyse(g: DAG, d: str, y: str, m=(), strength: float = 0.7, n: int = 1000, seed: int = 42) -> DoReport:
    """Derivation and linear estimates. m: a candidate front-door set to show even when it fails."""
    _check(g, d, y)
    adjust = sorted(minimal_sets(adjustment_sets(g, d, y)), key=lambda s: (len(s), sorted(s)))
    front = sorted(minimal_sets(frontdoor_sets(g, d, y)), key=lambda s: (len(s), sorted(s)))
    if adjust:
        backdoor = [z for z in adjust if satisfies_backdoor(g, d, y, z)]
        derivation, steps = "backdoor", backdoor_derivation(g, d, y, (backdoor or adjust)[0])
    elif front:
        derivation, steps = "frontdoor", frontdoor_derivation(g, d, y, front[0])
    elif m:
        derivation, steps = "none", frontdoor_derivation(g, d, y, m)
    else:
        derivation, steps = "none", []
    b = coefficients(g, strength)
    s = covariance(b)
    truth = total_effect(g, b, d, y)
    df = simulate(g, b, n, seed)
    rows = []

    def add(method, cand, valid, pop, est, se):
        rows.append({"method": method, "set": "{" + ", ".join(sorted(cand)) + "}", "valid": valid,
                     "population": pop, "bias": pop - truth, "estimate": est, "se": se})

    add("naive", (), is_adjustment_set(g, d, y, ()), population_ols(g, s, d, y, ())[0], *sample_ols(df, d, y, []))
    for z in [z for z in adjust if z][:3]:
        z = _names(g, z)
        add("adjustment", z, True, population_ols(g, s, d, y, z)[0], *sample_ols(df, d, y, list(z)))
    shown = [_names(g, f) for f in front[:3]]
    if m and _names(g, m) not in shown:
        shown.append(_names(g, m))
    for f in shown:
        add("frontdoor", f, satisfies_frontdoor(g, d, y, f), population_frontdoor(g, s, d, y, f),
            *sample_frontdoor(df, d, y, f, seed))
    return DoReport(adjust, front, derivation, steps, pd.DataFrame(rows), truth)


# ------------------------------------------------------------ the catalogue
CATALOGUE: dict[str, dict] = {
    "lecture": dict(edges="U -> Y; X -> D; X -> Y; D -> Y", latent="U", mediators=""),
    "front_door": dict(edges="U -> D; U -> Y; D -> M; M -> Y", latent="U", mediators="M"),
    "front_door_confounded": dict(edges="U -> D; U -> Y; U -> M; D -> M; M -> Y", latent="U", mediators="M"),
    "front_door_direct": dict(edges="U -> D; U -> Y; D -> M; M -> Y; D -> Y", latent="U", mediators="M"),
    "front_door_two": dict(edges="U -> D; U -> Y; D -> M1; D -> M2; M1 -> M2; M1 -> Y; M2 -> Y",
                           latent="U", mediators="M1 M2"),
}


def catalogue_dag(key: str) -> tuple[DAG, str, str, tuple]:
    entry = CATALOGUE[key]
    g = parse_dag(entry["edges"], entry["latent"])
    return g, "D", "Y", tuple(entry["mediators"].split())
