"""Does the paper's placebo donor pool explain the Prop 99 differences? (Replications page, 2026-12-31)

Abadie, Diamond & Hainmueller (2010, p. 501) fit each placebo state with
California moved into its donor pool; the app's synthetic control leaves the
treated unit out of the placebo pools. This script refits every one of the
38 donor states as if treated, with all other 38 states (California included)
as donors, and prints the median pre-1989 MSPE, New Hampshire's, and the
permutation p-value. About 3 minutes.

Result on 2026-12-31, after the outcome-only weights moved from SLSQP to the
exact simplex solver (SLSQP had stopped far from the optimum on many placebo
states): median 4.89, New Hampshire 3436.60, p = 3/39 = 0.077 (Missouri and
Virginia above California), the same as without California in the pools. So the pool is not the reason the app's figures differ from the
paper's "about 6" and 1/39; the fit is (predictors and V in the paper, all
pre-1989 outcomes in the app).

Run from the repository root: python spike/prop99_placebo_pool_check.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from causal_lab.estimators.synthetic_control import estimate_synthetic_control  # noqa: E402
from causal_lab.utils.real_data import load_prop99  # noqa: E402
from causal_lab.utils.replications import PROP99_YEAR, TREATED_STATE  # noqa: E402

df = load_prop99()
main = estimate_synthetic_control(df, "state", "year", "cigsale", TREATED_STATE, PROP99_YEAR, factor_models=False)
mspe, ratio = {}, {}
for state in sorted(set(df["state"]) - {TREATED_STATE}):
    fit = estimate_synthetic_control(df, "state", "year", "cigsale", state, PROP99_YEAR, factor_models=False)
    gap = fit.details["paths"].set_index("period")["gap"]
    mspe[state] = float((gap[gap.index < PROP99_YEAR] ** 2).mean())
    ratio[state] = fit.details["rmspe_ratio"]
above = sorted(s for s, r in ratio.items() if r >= main.details["rmspe_ratio"])
values = sorted(mspe.values())
median = (values[18] + values[19]) / 2
print(f"median pre-1989 MSPE {median:.2f}; New Hampshire {mspe['New Hampshire']:.2f}; "
      f"p = {1 + len(above)}/39 = {(1 + len(above)) / 39:.3f}; above California: {above}")
