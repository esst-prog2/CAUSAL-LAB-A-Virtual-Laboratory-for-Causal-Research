"""
Causal graphs: which covariates to condition on (course lectures 2 and 6).

A DAG is given by its directed edges; some nodes may be latent (never in the
data). For a treatment D and an outcome Y the module answers:

* d-separation. A path is blocked by a set Z when it holds a non-collider in
  Z, or a collider that is neither in Z nor an ancestor of a node of Z
  (Pearl 2009, def. 1.2.3). `d_separated` is computed independently, on the
  moral graph of the ancestors (Lauritzen's criterion); a test checks the two
  agree on random graphs.
* Paths from D to Y, each classed as causal (directed D -> ... -> Y),
  back-door (first edge into D) or other non-causal (leaves D, then meets a
  collider), with whether Z leaves it open and which node blocks it.
* Pearl's back-door criterion: Z holds no descendant of D and blocks every
  back-door path. It is sufficient, not necessary.
* The adjustment criterion, which is necessary and sufficient: with cn the
  nodes other than D on causal paths and forb = descendants(cn) + {D}, Z is a
  valid adjustment set iff Z holds no node of forb and blocks every
  non-causal path from D to Y (Henckel, Perkovic & Maathuis 2022, def. 1).
  So a descendant of D off every causal path (Cinelli, Forney & Pearl 2024,
  Model 14) is allowed although the back-door criterion rejects it.
* All valid adjustment sets among the observed nodes, the minimal ones (no
  valid proper subset) and the optimal one O = pa(cn) - forb, which has the
  smallest asymptotic variance among valid sets in linear models (Henckel,
  Perkovic & Maathuis 2022, theorem 3.10). O is reported only when it is
  observed and valid.

Linear Gaussian structural models check all of this exactly: with edge
coefficients B (B[i, j] the effect of i on j) and independent unit-variance
errors, the covariance is S = A A' with A = (I - B')^-1, the total effect of D
on Y is [(I - B)^-1]_{D,Y} (Wright's path tracing) and the population OLS
coefficient of D in the regression of Y on D and Z follows from S. Because
the variables are jointly normal the regression residual is independent of
the regressors, so the asymptotic standard deviation of the coefficient is
sqrt(Var(Y | D, Z) / (n Var(D | Z))). A valid set gives the total effect
exactly; the tests check that an invalid set does not for random
coefficients, and that the catalogue's verdicts are those of Cinelli,
Forney & Pearl (2024).
"""
from __future__ import annotations

import itertools
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from causal_lab.utils.i18n import LocalizedError

MAX_PATHS = 2000          # paths listed between D and Y
MAX_CANDIDATES = 14       # observed nodes searched for adjustment sets (2^14 subsets)
NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


@dataclass(frozen=True)
class DAG:
    nodes: tuple[str, ...]
    edges: frozenset
    latent: frozenset = frozenset()

    def parents(self, v: str) -> set[str]:
        return {a for a, b in self.edges if b == v}

    def children(self, v: str) -> set[str]:
        return {b for a, b in self.edges if a == v}

    def ancestors(self, vs) -> set[str]:
        """The nodes of vs and all their ancestors."""
        out, stack = set(vs), list(vs)
        while stack:
            for p in self.parents(stack.pop()):
                if p not in out:
                    out.add(p)
                    stack.append(p)
        return out

    def descendants(self, vs) -> set[str]:
        """The nodes of vs and all their descendants."""
        out, stack = set(vs), list(vs)
        while stack:
            for c in self.children(stack.pop()):
                if c not in out:
                    out.add(c)
                    stack.append(c)
        return out

    @property
    def observed(self) -> tuple[str, ...]:
        return tuple(v for v in self.nodes if v not in self.latent)


def make_dag(edges, latent=()) -> DAG:
    edges = [(str(a), str(b)) for a, b in edges]
    if not edges:
        raise LocalizedError("err.dag_empty")
    nodes: list[str] = []
    for a, b in edges:
        for v in (a, b):
            if not NAME.match(v):
                raise LocalizedError("err.dag_name", name=v)
            if v not in nodes:
                nodes.append(v)
        if a == b:
            raise LocalizedError("err.dag_cycle", nodes=a)
    _topological_order(DAG(tuple(nodes), frozenset(edges)))
    latent = frozenset(latent)
    unknown = latent - set(nodes)
    if unknown:
        raise LocalizedError("err.dag_latent_unknown", names=", ".join(sorted(unknown)))
    return DAG(tuple(nodes), frozenset(edges), latent)


def _topological_order(g: DAG) -> list[str]:
    indegree = {v: len(g.parents(v)) for v in g.nodes}
    ready = [v for v in g.nodes if indegree[v] == 0]
    order = []
    while ready:
        v = ready.pop(0)
        order.append(v)
        for c in sorted(g.children(v), key=g.nodes.index):
            indegree[c] -= 1
            if indegree[c] == 0:
                ready.append(c)
    if len(order) < len(g.nodes):
        raise LocalizedError("err.dag_cycle", nodes=", ".join(v for v in g.nodes if v not in order))
    return order


def parse_dag(text: str, latent: str = "") -> DAG:
    """Edges written as 'A -> B', chains 'A -> B -> C' or 'B <- A', separated by
    new lines, ';' or ','. Latent nodes: names separated by spaces or commas."""
    edges = []
    for statement in re.split(r"[;\n,]", text):
        statement = statement.strip()
        if not statement:
            continue
        tokens = re.split(r"\s*(->|<-)\s*", statement)
        if len(tokens) < 3 or len(tokens) % 2 == 0:
            raise LocalizedError("err.dag_syntax", statement=statement)
        for i in range(0, len(tokens) - 2, 2):
            a, arrow, b = tokens[i], tokens[i + 1], tokens[i + 2]
            if not a or not b:
                raise LocalizedError("err.dag_syntax", statement=statement)
            edges.append((a, b) if arrow == "->" else (b, a))
    names = [v for v in re.split(r"[\s,;]+", latent) if v]
    return make_dag(list(dict.fromkeys(edges)), names)


# ----------------------------------------------------------------- d-separation
def _collider(g: DAG, a: str, v: str, b: str) -> bool:
    return (a, v) in g.edges and (b, v) in g.edges


def path_blocker(g: DAG, path, z) -> str | None:
    """The first node blocking the path given z, or None if the path is open."""
    z = set(z)
    an_z = g.ancestors(z)
    for a, v, b in zip(path, path[1:], path[2:]):
        if _collider(g, a, v, b):
            if v not in an_z:
                return v
        elif v in z:
            return v
    return None


def d_separated(g: DAG, x, y, z) -> bool:
    """x and y d-separated by z, by the moral graph of the ancestral set."""
    x, y, z = set(x), set(y), set(z)
    keep = g.ancestors(x | y | z)
    nbrs = {v: set() for v in keep}
    for a, b in g.edges:
        if a in keep and b in keep:
            nbrs[a].add(b)
            nbrs[b].add(a)
    for v in keep:
        ps = [p for p in g.parents(v) if p in keep]
        for p, q in itertools.combinations(ps, 2):
            nbrs[p].add(q)
            nbrs[q].add(p)
    seen, stack = set(x - z), list(x - z)
    while stack:
        for w in nbrs[stack.pop()]:
            if w in z or w in seen:
                continue
            if w in y:
                return False
            seen.add(w)
            stack.append(w)
    return True


def paths(g: DAG, a: str, b: str) -> list[tuple[str, ...]]:
    """Every simple path between a and b in the skeleton."""
    nbrs = {v: g.parents(v) | g.children(v) for v in g.nodes}
    out: list[tuple[str, ...]] = []

    def walk(path):
        if len(out) > MAX_PATHS:
            raise LocalizedError("err.dag_too_many_paths", limit=MAX_PATHS)
        for w in sorted(nbrs[path[-1]], key=g.nodes.index):
            if w == b:
                out.append(tuple(path + [w]))
            elif w not in path:
                walk(path + [w])

    walk([a])
    return out


def path_kind(g: DAG, path) -> str:
    if (path[1], path[0]) in g.edges:
        return "backdoor"
    if all((u, v) in g.edges for u, v in zip(path, path[1:])):
        return "causal"
    return "noncausal"


def path_text(g: DAG, path) -> str:
    out = path[0]
    for u, v in zip(path, path[1:]):
        out += (" → " if (u, v) in g.edges else " ← ") + v
    return out


# ------------------------------------------------------------ adjustment sets
def _check(g: DAG, d: str, y: str) -> None:
    for v in (d, y):
        if v not in g.nodes:
            raise LocalizedError("err.dag_node", name=v)
        if v in g.latent:
            raise LocalizedError("err.dag_latent_role", name=v)
    if d == y:
        raise LocalizedError("err.dag_same", name=d)


def causal_nodes(g: DAG, d: str, y: str) -> set[str]:
    """Nodes other than d on a directed path from d to y."""
    return (g.descendants({d}) & g.ancestors({y})) - {d}


def forbidden(g: DAG, d: str, y: str) -> set[str]:
    return g.descendants(causal_nodes(g, d, y)) | {d}


def is_adjustment_set(g: DAG, d: str, y: str, z) -> bool:
    """Adjustment criterion, through d-separation in the proper back-door graph."""
    z = set(z)
    if z & forbidden(g, d, y) or z & g.latent or y in z:
        return False
    cn = causal_nodes(g, d, y)
    pbd = DAG(g.nodes, frozenset(e for e in g.edges if not (e[0] == d and e[1] in cn)), g.latent)
    return d_separated(pbd, {d}, {y}, z)


def is_adjustment_set_by_paths(g: DAG, d: str, y: str, z) -> bool:
    """The same criterion, from the list of paths (used to cross-check)."""
    z = set(z)
    if z & forbidden(g, d, y) or z & g.latent or y in z:
        return False
    return all(path_blocker(g, p, z) is not None for p in paths(g, d, y) if path_kind(g, p) != "causal")


def satisfies_backdoor(g: DAG, d: str, y: str, z) -> bool:
    """Pearl's back-door criterion."""
    z = set(z)
    if z & g.descendants({d}) or z & g.latent or y in z:
        return False
    return all(path_blocker(g, p, z) is not None for p in paths(g, d, y) if path_kind(g, p) == "backdoor")


def adjustment_sets(g: DAG, d: str, y: str) -> list[frozenset]:
    """Every valid adjustment set made of observed nodes, smallest first."""
    _check(g, d, y)
    candidates = [v for v in g.observed if v not in forbidden(g, d, y) and v != y]
    if len(candidates) > MAX_CANDIDATES:
        raise LocalizedError("err.dag_too_large", n=len(candidates), limit=MAX_CANDIDATES)
    return [frozenset(c) for k in range(len(candidates) + 1)
            for c in itertools.combinations(candidates, k) if is_adjustment_set(g, d, y, c)]


def minimal_sets(valid: list[frozenset]) -> list[frozenset]:
    return [s for s in valid if not any(t < s for t in valid)]


def optimal_set(g: DAG, d: str, y: str) -> frozenset | None:
    """O = pa(cn) - forb when it is observed and valid, else None."""
    cn = causal_nodes(g, d, y)
    if not cn:
        return None
    o = set().union(*(g.parents(v) for v in cn)) - forbidden(g, d, y)
    if o & g.latent or not is_adjustment_set(g, d, y, o):
        return None
    return frozenset(o)


# ----------------------------------------------------------- linear models
def coefficients(g: DAG, strength: float = 0.7, seed: int | None = None) -> np.ndarray:
    """B[i, j] the effect of node i on node j: all equal to strength, or drawn
    uniformly in +-[0.3, 1] when a seed is given."""
    k = len(g.nodes)
    b = np.zeros((k, k))
    rng = np.random.default_rng(seed) if seed is not None else None
    for a, c in sorted(g.edges):
        i, j = g.nodes.index(a), g.nodes.index(c)
        b[i, j] = strength if rng is None else rng.choice([-1, 1]) * rng.uniform(0.3, 1.0)
    return b


def covariance(b: np.ndarray) -> np.ndarray:
    a = np.linalg.inv(np.eye(len(b)) - b.T)
    return a @ a.T


def total_effect(g: DAG, b: np.ndarray, d: str, y: str) -> float:
    return float(np.linalg.inv(np.eye(len(b)) - b)[g.nodes.index(d), g.nodes.index(y)])


def population_ols(g: DAG, s: np.ndarray, d: str, y: str, z) -> tuple[float, float]:
    """Population coefficient of d in the regression of y on d and z, and its
    asymptotic standard deviation times sqrt(n)."""
    rx = [g.nodes.index(d)] + [g.nodes.index(v) for v in z]
    iy = g.nodes.index(y)
    sxx = s[np.ix_(rx, rx)]
    beta = np.linalg.solve(sxx, s[rx, iy])
    resid = s[iy, iy] - s[iy, rx] @ beta
    var_d_given_z = 1.0 / np.linalg.inv(sxx)[0, 0]
    return float(beta[0]), float(np.sqrt(max(resid, 0.0) / var_d_given_z))


def simulate(g: DAG, b: np.ndarray, n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    a = np.linalg.inv(np.eye(len(b)) - b.T)
    data = rng.standard_normal((n, len(b))) @ a.T
    return pd.DataFrame(data, columns=list(g.nodes))


def sample_ols(df: pd.DataFrame, d: str, y: str, z) -> tuple[float, float]:
    """OLS coefficient of d with its HC2 standard error."""
    x = np.column_stack([np.ones(len(df)), df[[d] + list(z)].to_numpy()])
    yv = df[y].to_numpy()
    xtx_inv = np.linalg.inv(x.T @ x)
    beta = xtx_inv @ x.T @ yv
    e = yv - x @ beta
    h = ((x @ xtx_inv) * x).sum(axis=1)
    meat = (x * (e ** 2 / (1 - h))[:, None]).T @ x
    v = xtx_inv @ meat @ xtx_inv
    return float(beta[1]), float(np.sqrt(v[1, 1]))


# ---------------------------------------------------------------- the report
@dataclass(frozen=True)
class DagReport:
    paths: pd.DataFrame          # path, kind, open given z, blocker
    valid: list
    minimal: list
    optimal: frozenset | None
    backdoor: bool               # z meets Pearl's back-door criterion
    adjustment: bool             # z meets the adjustment criterion
    comparison: pd.DataFrame     # one row per candidate set
    truth: float


def _label(z) -> str:
    return "{" + ", ".join(sorted(z)) + "}"


def analyse(g: DAG, d: str, y: str, z=(), strength: float = 0.7, n: int = 1000, seed: int = 42) -> DagReport:
    _check(g, d, y)
    z = tuple(v for v in g.nodes if v in set(z))
    rows = []
    for p in paths(g, d, y):
        blocker = path_blocker(g, p, z)
        rows.append({"path": path_text(g, p), "kind": path_kind(g, p), "open": blocker is None,
                     "blocker": blocker or ""})
    valid = adjustment_sets(g, d, y)
    minimal = minimal_sets(valid)
    opt = optimal_set(g, d, y)
    b = coefficients(g, strength)
    s = covariance(b)
    truth = total_effect(g, b, d, y)
    df = simulate(g, b, n, seed)
    others = [v for v in g.observed if v not in (d, y)]
    candidates = [("none", ()), ("chosen", z)]
    candidates += [("minimal", tuple(sorted(m, key=g.nodes.index))) for m in minimal]
    if opt is not None:
        candidates.append(("optimal", tuple(sorted(opt, key=g.nodes.index))))
    candidates.append(("all_observed", tuple(others)))
    comparison, seen = [], {}
    for role, cand in candidates:
        key = frozenset(cand)
        if key in seen:
            seen[key]["role"] += ", " + role
            continue
        coef, asd = population_ols(g, s, d, y, cand)
        est, se = sample_ols(df, d, y, cand)
        row = {"role": role, "set": _label(cand), "valid": is_adjustment_set(g, d, y, cand),
               "backdoor": satisfies_backdoor(g, d, y, cand), "population": coef, "bias": coef - truth,
               "asymptotic_sd": asd / np.sqrt(n), "estimate": est, "se": se}
        seen[key] = row
        comparison.append(row)
    return DagReport(pd.DataFrame(rows, columns=["path", "kind", "open", "blocker"]), valid, minimal, opt,
                     satisfies_backdoor(g, d, y, z), is_adjustment_set(g, d, y, z),
                     pd.DataFrame(comparison), truth)


def to_dot(g: DAG, d: str, y: str, z=()) -> str:
    """Graphviz source: treatment and outcome coloured, latent nodes dashed,
    conditioned nodes boxed."""
    lines = ["digraph {", "rankdir=LR;", 'node [shape=ellipse, fontname="Helvetica"];']
    for v in g.nodes:
        attrs = []
        if v == d:
            attrs += ['style=filled', 'fillcolor="#cfe3f7"']
        elif v == y:
            attrs += ['style=filled', 'fillcolor="#f7dccf"']
        if v in g.latent:
            attrs += ['style=dashed']
        if v in set(z):
            attrs += ['shape=box', 'penwidth=2']
        lines.append(f'"{v}" [{", ".join(attrs)}];' if attrs else f'"{v}";')
    for a, b in sorted(g.edges, key=lambda e: (g.nodes.index(e[0]), g.nodes.index(e[1]))):
        lines.append(f'"{a}" -> "{b}";')
    lines.append("}")
    return "\n".join(lines)


# ------------------------------------------------------------ the catalogue
# Cinelli, Forney & Pearl (2024): treatment X, outcome Y, the control in
# question Z. Edges read from the covariances of their appendix. The verdict is
# theirs; "precision" says whether Z lowers (+) or raises (-) the variance.
CATALOGUE: dict[str, dict] = {
    "model_1": dict(edges="Z -> X; Z -> Y; X -> Y", latent="", verdict="good"),
    "model_2": dict(edges="U -> Z; Z -> X; U -> Y; X -> Y", latent="U", verdict="good"),
    "model_3": dict(edges="U -> X; U -> Z; Z -> Y; X -> Y", latent="U", verdict="good"),
    "model_4": dict(edges="Z -> X; Z -> M; X -> M; M -> Y", latent="", verdict="good"),
    "model_5": dict(edges="U -> Z; Z -> X; U -> M; X -> M; M -> Y", latent="U", verdict="good"),
    "model_6": dict(edges="U -> X; U -> Z; Z -> M; X -> M; M -> Y", latent="U", verdict="good"),
    "model_7": dict(edges="U1 -> X; U1 -> Z; U2 -> Z; U2 -> Y; X -> Y", latent="U1 U2", verdict="bad"),
    "model_7b": dict(edges="U1 -> X; U1 -> Z; U2 -> Z; U2 -> Y; Z -> Y; X -> Y", latent="U1 U2",
                     verdict="not_identified"),
    "model_8": dict(edges="X -> Y; Z -> Y", latent="", verdict="neutral", precision="+"),
    "model_9": dict(edges="Z -> X; X -> Y", latent="", verdict="neutral", precision="-"),
    "model_10": dict(edges="Z -> X; U -> X; U -> Y; X -> Y", latent="U", verdict="bad"),
    "model_11": dict(edges="X -> Z; Z -> Y", latent="", verdict="bad"),
    "model_11b": dict(edges="X -> Z; Z -> Y; U -> Z; U -> Y", latent="U", verdict="bad"),
    "model_12": dict(edges="X -> M; M -> Y; M -> Z", latent="", verdict="bad"),
    "model_13": dict(edges="X -> M; M -> Y; Z -> M", latent="", verdict="neutral", precision="+"),
    "model_14": dict(edges="X -> Y; X -> Z", latent="", verdict="neutral", precision="-"),
    "model_16": dict(edges="X -> Y; X -> Z; U -> Z; U -> Y", latent="U", verdict="bad"),
    "model_17": dict(edges="X -> Y; X -> Z; Y -> Z", latent="", verdict="bad"),
    "model_18": dict(edges="X -> Y; Y -> Z", latent="", verdict="bad"),
}


def catalogue_dag(key: str) -> tuple[DAG, str, str, str]:
    """The DAG, treatment, outcome and control of a catalogue entry."""
    entry = CATALOGUE[key]
    g = parse_dag(entry["edges"], entry["latent"])
    return g, entry.get("treatment", "X"), "Y", entry.get("control", "Z")
