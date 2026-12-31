"""Shift-share instruments (course lecture 10): estimators/shift_share.py."""
import json
from pathlib import Path

import numpy as np
import pytest
import statsmodels.api as sm

from causal_lab.estimators import shift_share as S
from causal_lab.utils.i18n import LocalizedError
from causal_lab.utils.references import METHOD_REFERENCES, REFERENCES

LOCALES = Path(__file__).resolve().parents[1] / "locales"


def _world(**kw):
    df, shares, shocks, truth = S.shift_share_world(S.ShiftShareWorldConfig(**kw))
    return df, shares, shocks, truth


def test_tsls_matches_statsmodels_iv_and_ols():
    df, shares, shocks, _ = _world()
    r = S.shift_share_iv(df["y"], df["x"], shares, shocks)
    z, x, y = df["z"].to_numpy(), df["x"].to_numpy(), df["y"].to_numpy()
    zt, xt, yt = z - z.mean(), x - x.mean(), y - y.mean()
    est = r.estimates.set_index("estimator")
    assert est.loc["tsls_robust", "estimate"] == pytest.approx(zt @ yt / (zt @ xt), abs=1e-12)
    ols = sm.OLS(y, sm.add_constant(x)).fit()
    assert est.loc["ols", "estimate"] == pytest.approx(ols.params[1], abs=1e-12)
    assert est.loc["tsls_akm", "estimate"] == est.loc["tsls_robust", "estimate"]


def test_shock_level_regression_equals_tsls():
    for seed in (0, 1, 2):
        df, shares, shocks, _ = _world(seed=seed)
        r = S.shift_share_iv(df["y"], df["x"], shares, shocks)
        assert S.shock_level_estimate(df["y"], df["x"], shares, shocks) == pytest.approx(
            r.estimates["estimate"].iloc[1], abs=1e-10)


def test_akm_formula():
    df, shares, shocks, _ = _world(seed=3)
    r = S.shift_share_iv(df["y"], df["x"], shares, shocks)
    y, x, z = (df[c].to_numpy() for c in ("y", "x", "z"))
    b = r.estimates["estimate"].iloc[1]
    e = (y - y.mean()) - b * (x - x.mean())
    gt = shocks - np.average(shocks, weights=shares.sum(axis=0))
    se = np.sqrt(np.sum((gt * (shares.T @ e)) ** 2)) / abs((z - z.mean()) @ (x - x.mean()))
    assert r.estimates["se"].iloc[2] == pytest.approx(se, rel=1e-12)


def test_rotemberg_decomposition():
    df, shares, shocks, _ = _world(industries=12)
    r = S.shift_share_iv(df["y"], df["x"], shares, shocks, top=12)
    rot = r.rotemberg
    assert rot["weight"].sum() == pytest.approx(1, abs=1e-10)
    assert (rot["weight"] * rot["beta_j"]).sum() == pytest.approx(r.estimates["estimate"].iloc[1], abs=1e-10)
    assert len(S.shift_share_iv(df["y"], df["x"], shares, shocks).rotemberg) == 5


def test_world_holds_design_fixed_and_iv_beats_ols():
    a, sa, ga, _ = _world(seed=1)
    b, sb, gb, _ = _world(seed=2)
    assert np.array_equal(sa, sb) and not np.array_equal(ga, gb)
    est = S.shift_share_iv(a["y"], a["x"], sa, ga).estimates.set_index("estimator")["estimate"]
    assert est["ols"] > -0.2 and est["tsls_robust"] == pytest.approx(-1, abs=1.0)


def test_errors():
    df, shares, shocks, _ = _world()
    with pytest.raises(LocalizedError) as exc:
        S.shift_share_iv(df["y"], df["x"], shares, shocks[:-1])
    assert exc.value.msg.key == "err.ssiv_shapes"
    bad = shares.copy()
    bad[0, 0] += 0.5
    with pytest.raises(LocalizedError) as exc:
        S.shift_share_iv(df["y"], df["x"], bad, shocks)
    assert exc.value.msg.key == "err.ssiv_shares"
    with pytest.raises(LocalizedError) as exc:
        S.shift_share_iv(df["y"], df["x"], shares, np.ones(len(shocks)))
    assert exc.value.msg.key == "err.ssiv_weak"
    with pytest.raises(LocalizedError):
        S.shift_share_world(S.ShiftShareWorldConfig(industries=2))


def test_locale_keys_and_references():
    en, fr = (json.loads((LOCALES / f"{lang}.json").read_text(encoding="utf-8")) for lang in ("en", "fr"))
    keys = [k for k in en if k.startswith(("ssiv.", "err.ssiv"))]
    assert len(keys) > 30 and all(k in fr for k in keys)
    assert all(item.split(":")[0] in REFERENCES for item in METHOD_REFERENCES["shift_share"])


def test_section_on_the_iv_page():
    from test_methods_page_tools import _app_with_result
    at = _app_with_result("iv")
    assert any("Shift-share" in e.label for e in at.expander)
    assert any("Adão" in c.value for c in at.caption)
