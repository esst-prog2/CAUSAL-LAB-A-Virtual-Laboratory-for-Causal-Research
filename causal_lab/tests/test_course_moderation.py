"""Moderation: linear interaction, binning and kernel estimators (course lecture 20): estimators/moderation.py."""
import json
from pathlib import Path

import numpy as np
import pytest

from causal_lab.estimators import moderation as M
from causal_lab.utils.i18n import LocalizedError
from causal_lab.utils.references import METHOD_REFERENCES, REFERENCES

LOCALES = Path(__file__).resolve().parents[1] / "locales"


def test_linear_model_matches_least_squares_and_delta_method():
    df = M.moderation_world(M.ModerationConfig(n=600, seed=3))
    coef, me = M.linear_interaction(df.y, df.d, df.w, grid=[0.0, 1.0])
    X = np.column_stack([np.ones(len(df)), df.d, df.w, df.d * df.w])
    b = np.linalg.lstsq(X, df.y, rcond=None)[0]
    c = coef.set_index("term")["estimate"]
    assert c["D"] == pytest.approx(b[1]) and c["DxW"] == pytest.approx(b[3])
    assert me["estimate"].tolist() == pytest.approx([b[1], b[1] + b[3]])
    assert me.loc[0, "se"] == pytest.approx(coef.set_index("term").loc["D", "se"])


def test_kernel_with_full_interactions_equals_separate_local_regressions():
    df = M.moderation_world(M.ModerationConfig(n=400, shape="inverted_u", seed=5))
    k, h, _ = M.kernel_estimator(df.y, df.d, df.w, grid=[0.3], bandwidth=0.5, boot=0)
    w0 = 0.3
    fits = []
    for arm in (1, 0):
        s = df[df.d == arm]
        kw = np.exp(-0.5 * ((s.w - w0) / 0.5) ** 2)
        X = np.column_stack([np.ones(len(s)), s.w - w0])
        fits.append(np.linalg.solve(X.T @ (X * kw.to_numpy()[:, None]), X.T @ (kw * s.y))[0])
    assert k.loc[0, "estimate"] == pytest.approx(fits[0] - fits[1])


def test_binning_and_wald_reveal_the_inverted_u():
    cfg = M.ModerationConfig(n=3000, shape="inverted_u", seed=7)
    df = M.moderation_world(cfg)
    coef = M.linear_interaction(df.y, df.d, df.w)[0].set_index("term")
    assert coef.loc["DxW", "p_value"] > 0.01                 # the linear term misses it
    tab, wald = M.binning(df.y, df.d, df.w, bins=3)
    assert wald["df"] == 8 and wald["p_value"] < 1e-4
    mid, ends = tab.loc[1, "estimate"], tab.loc[[0, 2], "estimate"]
    assert (mid > ends + 0.3).all()
    assert tab["n"].sum() == cfg.n and (tab["n_treated"] + tab["n_control"] == tab["n"]).all()


def test_wald_does_not_reject_a_linear_world():
    df = M.moderation_world(M.ModerationConfig(n=2000, seed=11))
    assert M.binning(df.y, df.d, df.w, bins=4)[1]["p_value"] > 0.01


def test_confounded_moderator_and_simonsohn_curve():
    cfg = M.ModerationConfig(n=4000, shape="confounded", seed=2)
    df = M.moderation_world(cfg)
    d1 = M.linear_interaction(df.y, df.d, df.w)[0].set_index("term").loc["DxW"]
    assert abs(d1["estimate"] - cfg.slope * cfg.rho) < 4 * d1["se"]
    d2 = M.linear_interaction(df.y, df.d, df.w, df[["z"]], interact_controls=True)[0].set_index("term").loc["DxW"]
    assert abs(d2["estimate"]) < 4 * d2["se"]
    assert M.structural_interaction(cfg) == 0

    cfg = M.ModerationConfig(n=4000, shape="simonsohn", seed=2)
    df = M.moderation_world(cfg)
    s1 = M.linear_interaction(df.y, df.d, df.w)[0].set_index("term").loc["DxW"]
    assert abs(s1["estimate"] - 2 * cfg.rho / (1 + cfg.rho ** 2)) < 4 * s1["se"]   # population projection
    s2 = M.linear_interaction(df.y, df.d, df.w, d_squared=True)[0].set_index("term").loc["DxW"]
    assert abs(s2["estimate"]) < 4 * s2["se"]
    k = M.kernel_estimator(df.y, df.d, df.w, grid=[-1.0, 0.0, 1.0], boot=0)[0]
    assert np.allclose(k["estimate"], M.cme_truth(cfg, k["w"]), atol=0.25)


def test_common_support_and_errors():
    df = M.moderation_world(M.ModerationConfig(n=300, skewed=True, seed=4))
    k = M.kernel_estimator(df.y, df.d, df.w, grid=[0.0, 8.0], bandwidth=0.1, boot=0)[0]
    assert np.isfinite(k.loc[0, "estimate"]) and np.isnan(k.loc[1, "estimate"])   # nobody near w = 8
    with pytest.raises(LocalizedError) as exc:
        M.moderation_world(M.ModerationConfig(shape="nope"))
    assert exc.value.msg.key == "err.mod_design"
    with pytest.raises(LocalizedError) as exc:
        M.binning(df.y[:40], df.d[:40], df.w[:40], bins=6)
    assert exc.value.msg.key == "err.mod_support"
    with pytest.raises(LocalizedError) as exc:
        M.linear_interaction(df.y, df.d, np.ones(len(df)))
    assert exc.value.msg.key == "err.mod_inputs"


def test_analysis_bootstrap_band_brackets_the_estimate():
    df = M.moderation_world(M.ModerationConfig(n=500, seed=9))
    r = M.moderation_analysis(df.y, df.d, df.w, bins=3, grid_size=8, boot=60, seed=1)
    k = r["kernel"]
    assert len(k) == 8 and r["bandwidth"] > 0 and r["binary"]
    assert ((k["ci_low"] <= k["estimate"]) & (k["estimate"] <= k["ci_high"])).all()
    assert set(r["cv"]["multiple"]) == set(M.BANDWIDTH_GRID)


def test_locale_keys_and_references():
    en, fr = (json.loads((LOCALES / f"{lang}.json").read_text(encoding="utf-8")) for lang in ("en", "fr"))
    keys = [k for k in en if k.startswith(("mod.", "err.mod"))]
    assert len(keys) > 60 and all(k in fr for k in keys)
    assert "PENDING" not in en["mod.validation"] + fr["mod.validation"]
    assert all(item.split(":")[0] in REFERENCES for item in METHOD_REFERENCES["moderation"])


def test_section_on_the_rct_page():
    from test_methods_page_tools import _app_with_result
    at = _app_with_result("rct")
    assert not at.exception, [e.message for e in at.exception]
    assert any("Moderation" in e.label for e in at.expander)
    assert any("Hainmueller" in c.value for c in at.caption)


def test_a_large_dataset_waits_for_a_toggle():
    """Regression (UI stress test, 2026-12-20): the kernel estimator's
    cross-validation is quadratic in n and ran on every page load; above
    MOD_AUTO_N units it now runs only when asked."""
    from tests.test_methods_page_tools import _app_with_result
    from causal_lab.ui.methods_page import MOD_AUTO_N
    at = _app_with_result("rct", n=MOD_AUTO_N + 500)
    toggle = at.toggle(key="mod_large")
    assert not toggle.value
    assert not at.exception, [e.value for e in at.exception]
