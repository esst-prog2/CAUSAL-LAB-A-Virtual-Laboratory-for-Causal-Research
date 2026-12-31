"""The ITS interval: Newey-West SE with a bootstrap-t critical value.

Expected values come from the design of the data, not from the program's
output: the vectorised Newey-West variance must equal statsmodels' HAC;
REML must give back the AR(1) coefficient drawn into a long series; on series
drawn with a known effect the 95% interval must cover it close to 95% of the
time, where the Student t interval is known to fall short (81% on the default
world, measured 2026-12-14); the generated Python script must print the
interval the app reports.
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pytest

from causal_lab.code_generator.methods import code_options, generate_method_code
from causal_lab.estimators.its import ar1_reml, estimate_its, newey_west_variance, segmented_fit
from causal_lab.estimators.registry import run_method, virtual_options
from causal_lab.simulation_engine.method_worlds import ITSWorldConfig, its_world


def test_vectorised_newey_west_equals_statsmodels():
    df, _ = its_world(ITSWorldConfig(seed=3))
    time, y = df["period"].to_numpy(float), df["Y"].to_numpy(float)
    fit, X = segmented_fit(time, y, 24, lags=3)
    g = np.array([0.0, 0.0, 1.0, 5.5])
    mine = newey_west_variance(X, (y - X @ np.asarray(fit.params))[:, None], g, 3)[0]
    assert mine == pytest.approx(g @ np.asarray(fit.cov_params()) @ g, rel=1e-10)


def test_reml_gives_back_the_autocorrelation_of_a_long_series():
    df, _ = its_world(ITSWorldConfig(n_pre=1500, n_post=500, autocorrelation=0.5, seed=1))
    time, y = df["period"].to_numpy(float), df["Y"].to_numpy(float)
    _, X = segmented_fit(time, y, 1500)
    _, _, rho, s2 = ar1_reml(y, X)
    assert rho == pytest.approx(0.5, abs=0.05)
    assert s2 == pytest.approx(1 - 0.5 ** 2, rel=0.1)       # innovation variance of the world


def test_bootstrap_interval_covers_close_to_95_percent_where_student_t_falls_short():
    boot, student = [], []
    for seed in range(200):
        df, truth = its_world(ITSWorldConfig(seed=20_000 + seed))
        r = estimate_its(df, "Y", "period", 24)
        boot.append(r.ci_low <= truth["true_effect"] <= r.ci_high)
        ti = r.details["t_interval"]
        student.append(ti["ci_low"] <= truth["true_effect"] <= ti["ci_high"])
    # 200 series: one binomial SD at 0.93 is 0.018; the bar is about 3 SD below.
    assert np.mean(boot) >= 0.88, np.mean(boot)
    assert np.mean(boot) > np.mean(student)


def test_the_interval_is_the_newey_west_se_times_the_bootstrap_critical_value():
    df, truth = its_world(ITSWorldConfig(seed=8))
    r = estimate_its(df, "Y", "period", 24)
    q = r.details["bootstrap"]["critical_value"]
    assert (r.ci_low, r.ci_high) == pytest.approx((r.estimate - q * r.se, r.estimate + q * r.se))
    assert q > r.details["t_interval"]["critical_value"]
    assert 0 < r.p_value <= 1
    assert estimate_its(df, "Y", "period", 24).ci_low == r.ci_low              # seeded: same data, same interval


def test_generated_python_script_prints_the_app_interval():
    df, truth = its_world(ITSWorldConfig(seed=5))
    mapping, options = dict(truth["roles"]), virtual_options("its", truth)
    result = run_method("its", df, mapping, options)
    code = generate_method_code("its", mapping, code_options("its", df, mapping, options, result))
    assert repr(result.details["bootstrap"]["critical_value"]) in code["r"]
    assert repr(result.details["bootstrap"]["critical_value"]) in code["stata"]
    with tempfile.TemporaryDirectory() as folder:
        data = Path(folder) / "data.csv"
        df.to_csv(data, index=False)
        script = Path(folder) / "script.py"
        script.write_text(code["python"].replace('"data.csv"', f'"{data.as_posix()}"'), encoding="utf-8")
        run = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stderr[-2000:]
    low, high = map(float, re.search(r"95% CI: \[(-?[\d.]+), (-?[\d.]+)\]", run.stdout).groups())
    # Equal to the printed 10 decimals up to the REML optimizer's stopping point (about 1e-9 apart,
    # depending on the SciPy version), and the CSV round trip.
    assert low == pytest.approx(result.ci_low, abs=1e-7) and high == pytest.approx(result.ci_high, abs=1e-7)
