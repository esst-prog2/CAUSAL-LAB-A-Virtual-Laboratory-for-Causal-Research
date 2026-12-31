"""Contagion in a placebo-controlled experiment (course lecture 21): estimators/contagion.py."""
import json
from pathlib import Path

import numpy as np
import pytest

from causal_lab.estimators import contagion as C
from causal_lab.utils.i18n import LocalizedError
from causal_lab.utils.references import METHOD_REFERENCES, REFERENCES

LOCALES = Path(__file__).resolve().parents[1] / "locales"


def test_estimates_are_the_differences_in_means():
    df = C.contagion_data(C.ContagionConfig(households=800, seed=1))
    est, sens = C.contagion_estimates(df)
    e = est.set_index("quantity")["estimate"]
    g = df[(df.arm == "gotv") & (df.answered == 1)]
    r = df[(df.arm == "placebo") & (df.answered == 1)]
    assert e["T"] == pytest.approx(g.y1.mean() - r.y1.mean())
    assert e["S"] == pytest.approx(g.y2.mean() - r.y2.mean())
    assert e["ratio"] == pytest.approx(e["S"] / e["T"])
    assert e["no_placebo"] == pytest.approx(g.y1.mean() - df[df.arm == "control"].y1.mean())
    assert np.allclose(sens["delta"], e["S"] - sens["zeta"])
    assert df.loc[df.arm == "control", "answered"].isna().all()       # nobody knocks in the no-contact arm


def test_truth_decomposition():
    tr = C.contagion_truth(C.ContagionConfig(other_path=0.03))
    assert tr["S"] == pytest.approx(tr["delta"] + tr["zeta"], abs=1e-12)
    assert tr["zeta"] > 0
    tr0 = C.contagion_truth(C.ContagionConfig(contagion=0.0))
    assert tr0["S"] == pytest.approx(0, abs=1e-12) and tr0["delta"] == 0


def test_placebo_removes_selection_bias():
    cfg = C.ContagionConfig(households=20000)
    tr = C.contagion_truth(cfg)
    e = C.contagion_estimates(C.contagion_data(cfg))[0].set_index("quantity")
    assert abs(e.loc["T", "estimate"] - tr["T"]) < 4 * e.loc["T", "se"]
    assert e.loc["no_placebo", "estimate"] - tr["T"] > 0.05
    assert e.loc["naive_regression", "estimate"] > cfg.contagion


def test_errors():
    with pytest.raises(LocalizedError) as exc:
        C.contagion_data(C.ContagionConfig(answer_rate=0.01))
    assert exc.value.msg.key == "err.cont_design"
    df = C.contagion_data(C.ContagionConfig(households=200))
    with pytest.raises(LocalizedError) as exc:
        C.contagion_estimates(df[df.arm != "placebo"])
    assert exc.value.msg.key == "err.cont_inputs"


def test_locale_keys_and_references():
    en, fr = (json.loads((LOCALES / f"{lang}.json").read_text(encoding="utf-8")) for lang in ("en", "fr"))
    keys = [k for k in en if k.startswith(("cont.", "err.cont"))]
    assert len(keys) > 30 and all(k in fr for k in keys)
    assert all(item.split(":")[0] in REFERENCES for item in METHOD_REFERENCES["contagion"])


def test_section_on_the_rct_page():
    from test_methods_page_tools import _app_with_result
    at = _app_with_result("rct")
    assert not at.exception, [e.message for e in at.exception]
    assert any("Contagion" in e.label for e in at.expander)
    assert any("Nickerson" in c.value for c in at.caption)
