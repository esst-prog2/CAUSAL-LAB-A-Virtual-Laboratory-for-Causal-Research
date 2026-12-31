"""Boundary (geographic) discontinuity designs (course lecture 17): estimators/boundary_rd.py."""
import json
from pathlib import Path

import numpy as np
import pytest
import statsmodels.api as sm

from causal_lab.estimators import boundary_rd as B
from causal_lab.utils.i18n import LocalizedError
from causal_lab.utils.references import METHOD_REFERENCES, REFERENCES

LOCALES = Path(__file__).resolve().parents[1] / "locales"


def _world(**kw):
    cfg = B.BoundaryWorldConfig(**kw)
    x, y = B.boundary_world(cfg)
    return cfg, x, y


def test_geometry_straight_boundary():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, (500, 2))
    g = B.geometry(x, 0.0)
    assert np.array_equal(g["treated"], x[:, 1] > 0.5)
    assert np.allclose(g["signed"], x[:, 1] - 0.5, atol=1e-3)
    pts = B.boundary_points(0.0, 5)
    assert np.allclose(pts[:, 0], np.linspace(0.2, 0.8, 5), atol=1e-3)


def test_location_estimate_matches_wls():
    cfg, x, y = _world(n=2000, seed=1)
    g = B.geometry(x, cfg.amplitude)
    b = B.boundary_points(cfg.amplitude, 3)[1]
    rows, _ = B.location_estimates(x, y, g["treated"], b[None, :], 0.15)
    r = np.sqrt(((x - b) ** 2).sum(axis=1))
    m = r < 0.15
    t = g["treated"][m].astype(float)
    dx = x[m] - b
    fit = sm.WLS(y[m], np.c_[np.ones(m.sum()), t, dx, t[:, None] * dx], weights=1 - r[m] / 0.15).fit(cov_type="HC1")
    assert rows[0][0] == pytest.approx(fit.params[1], abs=1e-10)
    assert rows[0][1] == pytest.approx(fit.bse[1], rel=1e-8)


def test_pooled_matches_wls_and_conley_limit():
    cfg, x, y = _world(n=2000, seed=2)
    g = B.geometry(x, cfg.amplitude)
    seg = np.zeros(len(y), int)
    out = B.pooled_estimate(y, g["treated"], g["signed"], seg, x, 0.15, fixed_effects=False, cutoff=1e-9)
    m = np.abs(g["signed"]) < 0.15
    d, t = g["signed"][m], g["treated"][m].astype(float)
    fit = sm.WLS(y[m], np.c_[np.ones(m.sum()), t, d, t * d], weights=1 - np.abs(d) / 0.15).fit(cov_type="HC1")
    assert out["estimate"] == pytest.approx(fit.params[1], abs=1e-10)
    assert out["se"] == pytest.approx(fit.bse[1], rel=1e-8)
    assert out["se_conley"] == pytest.approx(out["se"], rel=1e-10)      # a zero cutoff keeps only each point itself


def test_result_tables_and_truth():
    cfg, x, y = _world(n=20000, seed=3)
    r = B.boundary_rd(x, y, cfg.amplitude, truth_fn=B.effect_at(cfg))
    assert r.truth == pytest.approx(1.0, abs=0.01)
    p = r.points
    w = p["density"] / p["density"].sum()
    pooled = r.pooled.set_index("estimator")
    assert pooled.loc["location_average", "estimate"] == pytest.approx(float(w @ p["estimate"]))
    assert np.allclose(p["truth"], cfg.effect + cfg.effect_slope * (p["x1"] - 0.5))
    assert p["density"].between(0.7, 1.3).all()                        # uniform locations: density 1
    for est in ("location_average", "pooled_fe", "pooled_no_fe"):
        assert abs(pooled.loc[est, "estimate"] - r.truth) < 4 * pooled.loc[est, "se"]
    assert list(r.donut["donut"]) == [0.0, 0.01, 0.02, 0.05]


def test_spillover_shows_in_the_donut():
    est = []
    for s in range(20):
        cfg, x, y = _world(seed=s, spillover=2.0)
        est.append(B.boundary_rd(x, y, cfg.amplitude, truth_fn=B.effect_at(cfg)).donut["estimate"].to_numpy())
    mean = np.mean(est, axis=0)
    assert mean[0] < 0.6 and mean[-1] > 0.8                             # biased at the boundary, less beyond the spillover


def test_errors():
    cfg, x, y = _world()
    with pytest.raises(LocalizedError) as exc:
        B.boundary_rd(x, y, cfg.amplitude, h=0.5)
    assert exc.value.msg.key == "err.brd_inputs"
    with pytest.raises(LocalizedError) as exc:
        B.boundary_rd(x[:300], y[:300], cfg.amplitude, h=0.03)
    assert exc.value.msg.key == "err.brd_sparse"
    with pytest.raises(LocalizedError):
        B.boundary_world(B.BoundaryWorldConfig(amplitude=0.5))


def test_locale_keys_and_references():
    en, fr = (json.loads((LOCALES / f"{lang}.json").read_text(encoding="utf-8")) for lang in ("en", "fr"))
    keys = [k for k in en if k.startswith(("brd.", "err.brd"))]
    assert len(keys) > 35 and all(k in fr for k in keys)
    assert all(item.split(":")[0] in REFERENCES for item in METHOD_REFERENCES["boundary_rd"])


def test_section_on_the_rd_page():
    from test_methods_page_tools import _app_with_result
    at = _app_with_result("rdd")
    assert not at.exception, [e.message for e in at.exception]
    assert any("Boundary" in e.label for e in at.expander)
    assert any("Keele" in c.value for c in at.caption)
