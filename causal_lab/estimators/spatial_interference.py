"""
Spatial interference: the average marginalized effect AME(d) (course lecture
21; Wang, Samii, Chang & Aronow 2025).

N intervention points x_i in a square region; each is treated independently
with probability p (a Bernoulli design, under which the Horvitz-Thompson and
Hajek estimators differ; under complete randomization they coincide). The outcome is a field over space, Y(w; Z), and
effects bleed out from every treated point, so outcomes anywhere depend on
the whole assignment (interference of unknown form). For a distance d let
mu_i(d; Z) be the average outcome on the circle of radius d around x_i. The
AME is
    tau(d) = (1/N) sum_i E[ mu_i(d; Z_i = 1, Z_-i) - mu_i(d; Z_i = 0, Z_-i) ],
the effect of switching point i on, at distance d, averaged over the design
for the other points ("marginalized" over them). Estimators:
    Horvitz-Thompson  (1/N) sum_i [Z_i / p - (1 - Z_i) / (1 - p)] mu_i(d; Z),
    Hajek             the treated mean of mu_i(d) minus the control mean.
Inference: a spatial HAC variance (Conley 1999) over the intervention points
(Bartlett kernel in distance with a cutoff), against the i.i.d. variance that
ignores the overlap of nearby circles; and the band of the estimator under
the sharp null of no effect anywhere (the observed field held fixed, Z
redrawn from the design), as in the lecture's figure.

Simulated world: Y(w; Z) = baseline(w) + beta sum_j Z_j exp(-||w - x_j|| / lambda)
+ noise, with a smooth spatially correlated baseline. The effects add up, so
switching i changes only its own term and tau(d) = beta exp(-d / lambda)
exactly.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from causal_lab.estimators.common import Z_95
from causal_lab.utils.i18n import LocalizedError

CIRCLE_POINTS = 36
NULL_DRAWS = 500
DISTANCES = tuple(np.round(np.arange(0, 3.01, 0.25), 2))


@dataclass(frozen=True)
class SpatialWorldConfig:
    points: int = 100
    side: float = 10.0              # the region is [0, side]^2
    treated_share: float = 0.5
    effect: float = 1.0             # beta: effect at distance 0
    decay: float = 1.0              # lambda: distance over which the effect falls by a factor e
    baseline_sd: float = 1.0        # SD of the smooth baseline field
    baseline_range: float = 2.0     # its correlation length
    noise: float = 0.5              # SD of the outcome noise at each measurement location
    seed: int = 42


def _check(cfg: SpatialWorldConfig) -> int:
    n1 = int(round(cfg.points * cfg.treated_share))
    if cfg.points < 10 or n1 < 2 or cfg.points - n1 < 2 or not 0 < cfg.treated_share < 1 or cfg.side <= 0 or cfg.decay <= 0 \
            or cfg.baseline_range <= 0 or cfg.baseline_sd < 0 or cfg.noise < 0:
        raise LocalizedError("err.spat_design")
    return n1


class SpatialWorld:
    """Intervention points, a fixed baseline field and the outcome field for any assignment."""

    def __init__(self, cfg: SpatialWorldConfig):
        self.cfg = cfg
        self.n1 = _check(cfg)
        rng = np.random.default_rng(cfg.seed)
        self.x = rng.uniform(0, cfg.side, (cfg.points, 2))
        k = 200
        self._omega = rng.standard_normal((k, 2)) / cfg.baseline_range
        self._phase = rng.uniform(0, 2 * np.pi, k)
        self._amp = cfg.baseline_sd * np.sqrt(2 / k)
        self._rng = rng

    def baseline(self, w: np.ndarray) -> np.ndarray:
        return self._amp * np.cos(w @ self._omega.T + self._phase).sum(axis=-1)

    def field(self, w: np.ndarray, z: np.ndarray, noise: np.ndarray | None = None) -> np.ndarray:
        # The distances from every location to every point, in blocks of
        # locations: each location is computed on its own, so the result is the
        # one of a single pass, without its (locations x points x 2) array (about
        # 1 GB with 1,000 points).
        flat = w.reshape(-1, w.shape[-1])
        spill = np.empty(len(flat))
        block = max(1, int(1e6 // max(1, len(self.x))))
        for start in range(0, len(flat), block):
            part = flat[start:start + block]
            dist = np.sqrt(((part[:, None, :] - self.x) ** 2).sum(axis=-1))
            spill[start:start + block] = np.exp(-dist / self.cfg.decay) @ z
        y = self.baseline(w) + self.cfg.effect * spill.reshape(w.shape[:-1])
        return y if noise is None else y + noise

    def assign(self, rng) -> np.ndarray:
        while True:                                   # Bernoulli(p), redrawn in the rare case of < 2 per arm
            z = (rng.random(self.cfg.points) < self.cfg.treated_share).astype(float)
            if 2 <= z.sum() <= self.cfg.points - 2:
                return z

    def truth(self, distances) -> np.ndarray:
        return self.cfg.effect * np.exp(-np.asarray(distances, float) / self.cfg.decay)


def circle_means(field_fn, centres: np.ndarray, distances) -> np.ndarray:
    """mu_i(d): mean of the field over CIRCLE_POINTS points on the circle of radius d around each centre."""
    ang = np.linspace(0, 2 * np.pi, CIRCLE_POINTS, endpoint=False)
    unit = np.c_[np.cos(ang), np.sin(ang)]
    out = np.empty((len(centres), len(distances)))
    for k, d in enumerate(distances):
        w = centres[:, None, :] + d * unit[None, :, :]
        out[:, k] = field_fn(w).mean(axis=1)
    return out


def _hajek(mu: np.ndarray, z: np.ndarray) -> np.ndarray:
    return mu[z == 1].mean(axis=0) - mu[z == 0].mean(axis=0)


def ame_estimates(mu: np.ndarray, z: np.ndarray, coords: np.ndarray, cutoff: float, distances, p: float,
                  null_draws: int = NULL_DRAWS, seed: int = 0) -> pd.DataFrame:
    """HT and Hajek AME(d) with i.i.d. and spatial HAC SEs, and the sharp-null band of the Hajek estimator."""
    mu, z = np.asarray(mu, float), np.asarray(z, float)
    n = len(z)
    n1 = int(z.sum())
    if mu.shape != (n, len(distances)) or n1 < 2 or n - n1 < 2 or not 0 < p < 1:
        raise LocalizedError("err.spat_inputs")
    if cutoff <= 0:
        raise LocalizedError("err.spat_cutoff")
    wts = z / p - (1 - z) / (1 - p)
    ht = (wts[:, None] * mu).mean(axis=0)
    hj = _hajek(mu, z)
    m1, m0 = mu[z == 1].mean(axis=0), mu[z == 0].mean(axis=0)
    q1, q0 = z.mean(), 1 - z.mean()                  # Hajek: the realized shares
    psi_hj = z[:, None] * (mu - m1) / q1 - (1 - z)[:, None] * (mu - m0) / q0
    psi_ht = wts[:, None] * mu - ht
    dist = np.sqrt(((coords[:, None, :] - coords[None, :, :]) ** 2).sum(axis=2))
    kern = np.clip(1 - dist / cutoff, 0, None)

    def se(psi, kernel):
        return np.sqrt(np.maximum(np.einsum("ik,ij,jk->k", psi, kernel, psi), 0)) / n

    rng = np.random.default_rng(seed)
    null = np.empty((null_draws, len(distances)))
    for b in range(null_draws):
        zb = (rng.random(n) < p).astype(float)
        while not 2 <= zb.sum() <= n - 2:
            zb = (rng.random(n) < p).astype(float)
        null[b] = _hajek(mu, zb)
    lo, hi = np.quantile(null, [0.025, 0.975], axis=0)
    eye = np.eye(n)
    out = pd.DataFrame({"distance": list(distances), "ht": ht, "hajek": hj,
                        "se_iid": se(psi_hj, eye), "se_hac": se(psi_hj, kern), "se_ht_hac": se(psi_ht, kern),
                        "null_low": lo, "null_high": hi})
    out["ci_low"], out["ci_high"] = out["hajek"] - Z_95 * out["se_hac"], out["hajek"] + Z_95 * out["se_hac"]
    out["p_sharp_null"] = [(np.abs(null[:, k]) >= abs(hj[k])).mean() for k in range(len(distances))]
    return out


def spatial_experiment(cfg: SpatialWorldConfig, cutoff: float = 2.0, distances=DISTANCES,
                       null_draws: int = NULL_DRAWS) -> tuple[pd.DataFrame, SpatialWorld, np.ndarray]:
    world = SpatialWorld(cfg)
    rng = np.random.default_rng(cfg.seed + 1)
    z = world.assign(rng)

    def field_fn(w):
        return world.field(w, z, cfg.noise * rng.standard_normal(w.shape[:-1]))

    mu = circle_means(field_fn, world.x, distances)
    table = ame_estimates(mu, z, world.x, cutoff, distances, cfg.treated_share, null_draws, seed=cfg.seed)
    table["truth"] = world.truth(distances)
    return table, world, z
