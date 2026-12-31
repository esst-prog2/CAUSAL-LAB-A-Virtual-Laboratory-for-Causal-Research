"""Degenerate data must be refused with a message, never crash with a raw
error (regressions from a data stress test, 2026-12-20): an infinite value,
a constant or duplicated covariate in matching, a constant outcome in the RD,
a covariate missing everywhere."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd
import pytest

from causal_lab.estimators.registry import WORLDS, run_method, virtual_options
from causal_lab.estimators.common import redundant_columns
from causal_lab.utils.column_mapping import prepare_mapped_frame
from causal_lab.utils.i18n import LocalizedError
from causal_lab.utils.validation import drop_incomplete_rows


def _world(method):
    w = WORLDS[method]
    df, truth = w.generate(w.config_cls(**({"n": 300} if method == "dml" else {})))
    return df, dict(truth["roles"]), virtual_options(method, truth)


@pytest.mark.parametrize("method", list(WORLDS))
def test_an_infinite_outcome_counts_as_missing(method):
    df, m, opts = _world(method)
    df.loc[df.index[0], m["outcome"]] = np.inf
    try:
        r = run_method(method, df, m, opts)
    except LocalizedError:
        return
    assert np.isfinite(r.estimate)


def test_the_upload_path_drops_infinite_rows():
    df = pd.DataFrame({"Y": [1.0, np.inf, 3.0, -np.inf], "D": [0, 1, 0, 1], "X": [1.0, 2.0, 3.0, 4.0]})
    clean, dropped = prepare_mapped_frame(df, "rct", {"outcome": "Y", "treatment": "D", "covariates": ["X"]})
    assert dropped == 2 and np.isfinite(clean["Y"]).all()
    panel = pd.DataFrame({"unit": [1, 1, 2, 2], "period": [0, 1, 0, 1], "Y": [1.0, np.inf, 2.0, 3.0]})
    clean, dropped = drop_incomplete_rows(panel)
    assert dropped == 1 and np.isfinite(clean["Y"]).all()


def test_redundant_columns_finds_constant_and_collinear_covariates():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=50), rng.normal(size=50)
    x = np.column_stack([a, np.ones(50), b, 2 * a - b + 1])
    assert redundant_columns(x, ["a", "const", "b", "combo"]) == ["const", "combo"]
    assert redundant_columns(x[:, [0, 2]], ["a", "b"]) == []


@pytest.mark.parametrize("change", ["duplicate", "constant"])
def test_matching_refuses_a_redundant_covariate(change):
    df, m, opts = _world("matching")
    first = m["covariates"][0]
    if change == "duplicate":
        df["copy"] = df[first]
        m["covariates"] = list(m["covariates"]) + ["copy"]
    else:
        df[first] = 1.0
    with pytest.raises(LocalizedError) as info:
        run_method("matching", df, m, opts)
    assert info.value.msg.key == "err.redundant_covariates"


def test_rdd_refuses_a_constant_outcome():
    df, m, opts = _world("rdd")
    df[m["outcome"]] = 3.0
    with pytest.raises(LocalizedError) as info:
        run_method("rdd", df, m, opts)
    assert info.value.msg.key == "err.rdd_constant_outcome"


@pytest.mark.parametrize("method", ["rct", "matching"])
def test_a_covariate_missing_everywhere_is_refused(method):
    df, m, opts = _world(method)
    df[m["covariates"][0]] = np.nan
    with pytest.raises(LocalizedError) as info:
        run_method(method, df, m, opts)
    assert info.value.msg.key == "err.rct_complete_arms"
