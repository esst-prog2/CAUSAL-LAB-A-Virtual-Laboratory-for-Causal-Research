"""
Three refinements of matched designs (course lectures 18-19).

1. Threshold blocking (Higgins, Savje & Sekhon 2016). Instead of blocks of
   exactly two, require blocks of at least t = 2 units and let the algorithm
   form larger blocks when units come in clusters. Their approximation
   algorithm: (i) the (t - 1)-nearest-neighbour graph; (ii) a maximal set of
   seeds no two of which are within two steps of each other in that graph;
   (iii) each seed and its neighbours form a block; (iv) every other unit
   joins the block of an adjacent unit. It bounds the largest within-block
   distance by four times the optimum. Within a block of size s, floor(s/2)
   or ceil(s/2) units are treated (each with probability 1/2), so each unit
   is treated with probability 1/2. Estimate: block differences in means
   weighted by block size. SE: the spread of the block differences,
   sqrt(sum_b w_b^2 (tau_b - tau)^2 * B / (B - 1)), the paired SE's analogue
   with unequal weights (an approximation chosen here, checked by simulation).
   Matched pairs are formed by greedy nearest-neighbour pairing.

2. Matched tuples (Bai, Liu & Tabord-Meehan 2024) for a 2 x 2 factorial:
   tuples of K = 4 similar units, one assigned to each cell. For a contrast
   c (main effects, interaction), theta_j = sum_a c_a Y_j(a) per tuple and
   theta = mean_j theta_j. Variances:
     naive tuple-level  s^2(theta_j) / J  (valid for the population effect,
                        conservative given the covariates);
     pairs of tuples    v^2 = (1/J) sum theta_j^2 - (1 - 1/K) (2/J) sum_l theta_{2l-1} theta_{2l} - (1/K) theta^2,
                        SE = v / sqrt(J): adjacent tuples have nearly the same covariates, so their product
                        estimates E[theta(X)^2]; v^2 then estimates E[Var(theta | X)] + Var(theta(X)) / K,
                        the variance of the estimator for the population effect. For K = 2 it is exactly
                        Bai, Romano & Shaikh's pairs-of-pairs formula. This K-unit form is derived here
                        (to be compared with Bai, Liu & Tabord-Meehan's estimator).
   Complete randomization with the same n (Neyman variances per cell) is the benchmark.

3. Matched pairs with imperfect compliance (Bai, Guo, Shaikh & Tabord-Meehan
   2025): an encouragement Z randomized within pairs, take-up D, outcome Y.
   ITT_Y and ITT_D are means of the pair differences z_k = (dY_k, dD_k);
   LATE = ITT_Y / ITT_D. Their covariance by the matrix version of the
   pairs-of-pairs construction,
     V = (1/M) sum z_k z_k' - (1/2) [ (1/M) sum_l (z_{2l-1} z_{2l}' + z_{2l} z_{2l-1}') + zbar zbar' ],
   and the delta method; compared with the naive paired covariance (sample
   covariance of z_k) and with ignoring the pairs (unpaired Wald estimator
   with the robust 2SLS variance).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from causal_lab.utils.i18n import LocalizedError

Z = float(stats.norm.ppf(0.975))


# ------------------------------------------------------------------ 1. threshold blocking
def _dist(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float).reshape(len(x), -1)
    return np.sqrt(((x[:, None, :] - x[None, :, :]) ** 2).sum(axis=-1))


def threshold_blocks(x, t: int = 2) -> np.ndarray:
    """Block labels from the Higgins-Savje-Sekhon approximation algorithm (blocks of size >= t)."""
    dist = _dist(x)
    n = len(dist)
    if n < 2 * t or t < 2:
        raise LocalizedError("err.dx_inputs")
    np.fill_diagonal(dist, np.inf)
    nn = np.argsort(dist, axis=1)[:, :t - 1]
    adj = np.zeros((n, n), bool)
    adj[np.repeat(np.arange(n), t - 1), nn.ravel()] = True
    adj = adj | adj.T                                         # undirected (t - 1)-NN graph
    two = adj | ((adj.astype(int) @ adj.astype(int)) > 0)     # second power
    np.fill_diagonal(two, False)
    label = np.full(n, -1)
    covered = np.zeros(n, bool)
    seeds = []
    for i in range(n):                                        # maximal independent set in the second power
        if not covered[i]:
            seeds.append(i)
            covered[i] = True
            covered[two[i]] = True
    for b, s in enumerate(seeds):
        label[s] = b
        label[adj[s] & (label == -1)] = b
    for i in np.flatnonzero(label == -1):                     # join the block of an adjacent labelled unit
        nb = np.flatnonzero(adj[i] & (label >= 0))
        label[i] = label[nb[np.argmin(dist[i, nb])]] if len(nb) else label[np.argmin(np.where(label >= 0, dist[i], np.inf))]
    return label


def greedy_pairs(x) -> np.ndarray:
    """Greedy nearest-neighbour pairing (the closest remaining pair first); n must be even."""
    dist = _dist(x)
    n = len(dist)
    if n % 2:
        raise LocalizedError("err.dx_inputs")
    iu = np.triu_indices(n, 1)
    order = np.argsort(dist[iu], kind="stable")
    label, used, k = np.full(n, -1), np.zeros(n, bool), 0
    for e in order:
        i, j = iu[0][e], iu[1][e]
        if not used[i] and not used[j]:
            used[i] = used[j] = True
            label[i] = label[j] = k
            k += 1
            if k == n // 2:
                break
    return label


def assign_within(blocks: np.ndarray, rng) -> np.ndarray:
    d = np.zeros(len(blocks))
    for b in np.unique(blocks):
        m = rng.permutation(np.flatnonzero(blocks == b))
        k = len(m) // 2 + (rng.random() < 0.5 if len(m) % 2 else 0)
        d[m[:k]] = 1
    return d


def block_estimate(y, d, blocks) -> tuple[float, float]:
    """Size-weighted block differences in means and the spread-of-block-differences SE."""
    taus, w = [], []
    for b in np.unique(blocks):
        m = blocks == b
        if d[m].min() == d[m].max():
            raise LocalizedError("err.dx_inputs")
        taus.append(y[m & (d == 1)].mean() - y[m & (d == 0)].mean())
        w.append(m.sum())
    taus, w = np.array(taus), np.array(w, float) / len(y)
    est = float(w @ taus)
    B = len(taus)
    return est, float(np.sqrt(B / (B - 1) * np.sum(w ** 2 * (taus - est) ** 2)))


def max_within_distance(x, blocks) -> tuple[float, float]:
    """Largest and mean within-block pairwise distance."""
    dist = _dist(x)
    mx, means = 0.0, []
    for b in np.unique(blocks):
        idx = np.flatnonzero(blocks == b)
        sub = dist[np.ix_(idx, idx)][np.triu_indices(len(idx), 1)]
        mx = max(mx, float(sub.max()))
        means.append(float(sub.mean()))
    return mx, float(np.mean(means))


def clustered_covariates(n: int, dim: int, rng, cluster: int = 3, spread: float = 0.15) -> np.ndarray:
    """Units arriving in tight clusters of `cluster` (the case where fixed pairs must split a cluster)."""
    centres = rng.normal(size=(int(np.ceil(n / cluster)), dim))
    return (np.repeat(centres, cluster, axis=0)[:n] + spread * rng.normal(size=(n, dim)))


def blocking_study(n: int = 120, dim: int = 2, reps: int = 300, tau: float = 0.5, gamma: float = 1.5,
                   clustered: bool = True, seed: int = 0) -> pd.DataFrame:
    """Complete randomization, greedy matched pairs and threshold blocks on the same samples."""
    if n % 2 or n < 12 or dim < 1 or reps < 10:
        raise LocalizedError("err.dx_inputs")
    rng = np.random.default_rng(seed)
    rec = []
    for _ in range(reps):
        x = clustered_covariates(n, dim, rng) if clustered else rng.normal(size=(n, dim))
        s = x.sum(axis=1) / np.sqrt(dim)
        y0 = s + rng.normal(size=n)
        y1 = y0 + tau + gamma * s
        sate = float((y1 - y0).mean())
        for name, blocks in (("complete", np.zeros(n, int)), ("pairs", greedy_pairs(x)), ("threshold", threshold_blocks(x))):
            d = assign_within(blocks, rng) if name != "complete" else rng.permutation(np.arange(n) < n // 2).astype(float)
            y = np.where(d == 1, y1, y0)
            if name == "complete":
                e = y[d == 1].mean() - y[d == 0].mean()
                se = np.sqrt(y[d == 1].var(ddof=1) / (d == 1).sum() + y[d == 0].var(ddof=1) / (d == 0).sum())
                mx = mean_d = np.nan
            else:
                e, se = block_estimate(y, d, blocks)
                mx, mean_d = max_within_distance(x, blocks)
            rec.append((name, e, se, sate, mx, mean_d, len(np.unique(blocks))))
    raw = pd.DataFrame(rec, columns=["design", "estimate", "se", "sate", "max_dist", "mean_dist", "blocks"])
    raw["covers"] = (raw["estimate"] - Z * raw["se"] <= raw["sate"]) & (raw["sate"] <= raw["estimate"] + Z * raw["se"])
    raw["err"] = raw["estimate"] - raw["sate"]
    return (raw.groupby("design", sort=False)
            .agg(blocks=("blocks", "mean"), max_dist=("max_dist", "mean"), mean_dist=("mean_dist", "mean"),
                 sd=("err", "std"), mean_se=("se", "mean"), coverage=("covers", "mean")).reset_index())


# ------------------------------------------------------------------ 2. matched tuples
CELLS = ((0, 0), (1, 0), (0, 1), (1, 1))
CONTRASTS = {"main_a": np.array([-0.5, 0.5, -0.5, 0.5]), "main_b": np.array([-0.5, -0.5, 0.5, 0.5]),
             "interaction": np.array([1.0, -1.0, -1.0, 1.0])}


def tuple_se(theta: np.ndarray, k: int) -> tuple[float, float]:
    """Naive tuple-level SE and the pairs-of-tuples SE (K-unit generalization of Bai-Romano-Shaikh)."""
    J = len(theta)
    naive = float(theta.std(ddof=1) / np.sqrt(J))
    m = J - J % 2
    cross = 2 / m * np.sum(theta[0:m:2] * theta[1:m:2])
    v2 = np.mean(theta ** 2) - (1 - 1 / k) * cross - theta.mean() ** 2 / k
    return naive, float(np.sqrt(max(v2, 0) / J))


def _factorial_outcomes(x, rng, effects):
    a_eff, b_eff, ab_eff, het = effects
    y00 = x + rng.normal(size=len(x))
    return {(0, 0): y00, (1, 0): y00 + a_eff + het * x, (0, 1): y00 + b_eff + het * x,
            (1, 1): y00 + a_eff + b_eff + ab_eff + 2 * het * x}


def tuple_study(n: int = 400, reps: int = 400, main: float = 0.3, interaction: float = 0.2, het: float = 0.5,
                seed: int = 0) -> pd.DataFrame:
    """2 x 2 factorial: complete randomization (n/4 per cell) versus matched tuples of 4 on X."""
    if n % 8 or n < 32 or reps < 10:
        raise LocalizedError("err.dx_tuples")
    rng = np.random.default_rng(seed)
    truth = {"main_a": main + 0.5 * interaction, "main_b": main + 0.5 * interaction,
             "interaction": interaction}
    rec = []
    for _ in range(reps):
        x = rng.normal(size=n)
        po = _factorial_outcomes(x, rng, (main, main, interaction, het))
        # complete randomization: Neyman per cell
        cell = rng.permutation(np.arange(n) % 4)
        means = np.array([po[CELLS[c]][cell == c].mean() for c in range(4)])
        vars_ = np.array([po[CELLS[c]][cell == c].var(ddof=1) / (cell == c).sum() for c in range(4)])
        for name, c in CONTRASTS.items():
            rec.append(("complete", "neyman", name, float(c @ means), float(np.sqrt(c ** 2 @ vars_)), truth[name]))
        # matched tuples on X
        order = np.argsort(x)
        tuples = order.reshape(-1, 4)
        perm = np.array([rng.permutation(4) for _ in range(len(tuples))])
        y_t = np.empty((len(tuples), 4))
        for j, (tup, p) in enumerate(zip(tuples, perm)):
            for slot, c in enumerate(p):
                y_t[j, c] = po[CELLS[c]][tup[slot]]
        for name, c in CONTRASTS.items():
            theta = y_t @ c
            naive, brs = tuple_se(theta, 4)
            est = float(theta.mean())
            rec.append(("tuples", "naive", name, est, naive, truth[name]))
            rec.append(("tuples", "pairs_of_tuples", name, est, brs, truth[name]))
    raw = pd.DataFrame(rec, columns=["design", "se_type", "contrast", "estimate", "se", "truth"])
    raw["covers"] = (raw["estimate"] - Z * raw["se"] <= raw["truth"]) & (raw["truth"] <= raw["estimate"] + Z * raw["se"])
    raw["err"] = raw["estimate"] - raw["truth"]
    return (raw.groupby(["contrast", "design", "se_type"], sort=False)
            .agg(bias=("err", "mean"), sd=("estimate", "std"), mean_se=("se", "mean"), coverage=("covers", "mean"))
            .reset_index())


# ------------------------------------------------------------------ 3. matched pairs with imperfect compliance
def pair_late(y, d, z, pair) -> pd.DataFrame:
    """ITT_Y, ITT_D and LATE in a matched-pair encouragement design, with three standard errors."""
    y, d, z, pair = (np.asarray(a) for a in (y, d, z, pair))
    order = np.argsort(pair, kind="stable")
    y, d, z, pair = y[order], d[order], z[order], pair[order]
    _, counts = np.unique(pair, return_counts=True)
    if (counts != 2).any():
        raise LocalizedError("err.dx_pairs")
    yy, dd, zz = y.reshape(-1, 2), d.reshape(-1, 2), z.reshape(-1, 2)
    if not (zz.sum(axis=1) == 1).all():
        raise LocalizedError("err.dx_pairs")
    t = zz[:, 1] == 1
    zk = np.column_stack([np.where(t, yy[:, 1] - yy[:, 0], yy[:, 0] - yy[:, 1]),
                          np.where(t, dd[:, 1] - dd[:, 0], dd[:, 0] - dd[:, 1])]).astype(float)
    M = len(zk)
    zbar = zk.mean(axis=0)
    if abs(zbar[1]) < 1e-9:
        raise LocalizedError("err.dx_weak")
    late = zbar[0] / zbar[1]
    g = np.array([1 / zbar[1], -zbar[0] / zbar[1] ** 2])
    v_naive = np.cov(zk, rowvar=False)
    m = M - M % 2
    a, b = zk[0:m:2], zk[1:m:2]
    cross = (a.T @ b + b.T @ a) / m
    v_pairs = zk.T @ zk / M - 0.5 * (cross + np.outer(zbar, zbar))
    # ignoring the pairs: Wald estimator with the robust (HC0-type) 2SLS variance on the units
    zu, du, yu = z.astype(float), d.astype(float), y.astype(float)
    e = (yu - yu[zu == 0].mean() - late * (du - du[zu == 0].mean()))
    e = e - np.where(zu == 1, e[zu == 1].mean(), e[zu == 0].mean())
    v_unp = (e[zu == 1].var(ddof=1) / (zu == 1).sum() + e[zu == 0].var(ddof=1) / (zu == 0).sum()) / zbar[1] ** 2
    rows = [("itt_y", zbar[0], np.sqrt(v_naive[0, 0] / M), np.sqrt(max(v_pairs[0, 0], 0) / M)),
            ("itt_d", zbar[1], np.sqrt(v_naive[1, 1] / M), np.sqrt(max(v_pairs[1, 1], 0) / M)),
            ("late", late, np.sqrt(max(g @ v_naive @ g, 0) / M), np.sqrt(max(g @ v_pairs @ g, 0) / M))]
    out = pd.DataFrame(rows, columns=["quantity", "estimate", "se_paired", "se_pairs_of_pairs"])
    out["se_unpaired"] = [np.nan, np.nan, float(np.sqrt(v_unp))]
    return out


def compliance_study(n_pairs: int = 200, reps: int = 400, late: float = 1.0, complier_share: float = 0.6,
                     gamma: float = 1.5, seed: int = 0) -> pd.DataFrame:
    """Matched pairs on X with one-sided noncompliance and a complier effect late + gamma X; coverage of the
    population LATE (= late, compliers being independent of X)."""
    if n_pairs < 10 or not 0.05 <= complier_share <= 1 or reps < 10:
        raise LocalizedError("err.dx_inputs")
    rng = np.random.default_rng(seed)
    rec = []
    true_late = late
    for _ in range(reps):
        n = 2 * n_pairs
        x = rng.normal(size=n)
        complier = rng.random(n) < complier_share
        y0 = x + 0.5 * (~complier) + rng.normal(size=n)
        order = np.argsort(x)
        pair = np.empty(n, int)
        pair[order] = np.arange(n) // 2
        z = np.zeros(n)
        for k in range(n_pairs):
            m = np.flatnonzero(pair == k)
            z[m[rng.integers(2)]] = 1
        d = (z == 1) & complier
        y = y0 + d * (late + gamma * x)          # complier effect varies with X; E[X | complier] = 0
        r = pair_late(y, d.astype(float), z, pair).set_index("quantity").loc["late"]
        for se_type in ("se_paired", "se_pairs_of_pairs", "se_unpaired"):
            se = r[se_type]
            rec.append((se_type, r["estimate"], se, abs(r["estimate"] - true_late) <= Z * se))
    raw = pd.DataFrame(rec, columns=["se_type", "estimate", "se", "covers"])
    return (raw.groupby("se_type", sort=False)
            .agg(bias=("estimate", lambda s: s.mean() - true_late), sd=("estimate", "std"), mean_se=("se", "mean"),
                 coverage=("covers", "mean")).reset_index())
