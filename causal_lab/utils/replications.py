"""
Published results recomputed with the app's own estimators (Replications page).

Two studies besides Card & Krueger (1994), which the Guided Demo already
replicates cell by cell (simulation_engine/demo_study.py):

- Dehejia & Wahba (1999), Table 3: the NSW experiment and the PSID-1
  comparison group (LaLonde 1986);
- Abadie, Diamond & Hainmueller (2010): California's Proposition 99.

Every published value below was read on the printed page (see SOURCE.md in
data/lalonde_nsw and data/prop99) and is stored with its place in the paper.
Nothing here is tuned to agree: each row says whether the app agrees to the
printed digits, agrees only with the paper's own specification, differs, or
cannot be compared exactly because the paper gives a round figure in words.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm

from causal_lab.estimators.matching import estimate_matching
from causal_lab.estimators.rct import estimate_rct
from causal_lab.estimators.synthetic_control import estimate_synthetic_control
from causal_lab.utils.real_data import load_nsw, load_nsw_psid, load_prop99

# Status of a row (locale keys rep.status.<status>).
AGREE = "agree"                       # same to the printed digits
AGREE_PAPER_SPEC = "agree_paper_spec"  # the app's default differs; the paper's specification agrees
DIFFERS = "differs"
VERBAL = "verbal"                     # the paper gives a round figure in words
OTHER_ESTIMATOR = "other_estimator"   # the app has no copy of the paper's estimator

NSW_COVARIATES = ["age", "education", "black", "hispanic", "married", "nodegree", "re74", "re75"]
# Dehejia & Wahba (1999), Table 3, note a: the regression behind column (2).
DW_NOTE_A = ["age", "age2", "education", "nodegree", "black", "hispanic", "re74", "re75"]

TREATED_STATE, PROP99_YEAR = "California", 1989


@dataclass(frozen=True)
class Published:
    value: float | None        # None when the paper states the figure in words
    digits: int = 0            # decimals printed
    where: str = ""            # table / page
    quote: str | None = None   # the words of the paper, when it gives no exact figure


@dataclass
class Row:
    key: str                   # locale key rep.row.<key>
    published: Published
    ours: float                # the app's own estimator, default settings
    paper_spec: float | None = None   # recomputed with the paper's specification, when the app's default differs
    status: str = ""
    note: str | None = None    # locale key rep.note.<note>
    extra: dict = field(default_factory=dict)


def printed(x: float, digits: int) -> str:
    return f"{x:.{digits}f}"


def _status(row: Row) -> str:
    pub = row.published
    if pub.value is None:
        return VERBAL
    if printed(row.ours, pub.digits) == printed(pub.value, pub.digits):
        return AGREE
    if row.paper_spec is not None and printed(row.paper_spec, pub.digits) == printed(pub.value, pub.digits):
        return AGREE_PAPER_SPEC
    return DIFFERS


def _finish(rows: list[Row]) -> list[Row]:
    for row in rows:
        if not row.status:
            row.status = _status(row)
    return rows


def _classical_ols(df: pd.DataFrame, y: str, d: str, covariates: list[str]) -> tuple[float, float]:
    """Plain least squares with the textbook (homoskedastic) standard error, as in the paper."""
    fit = sm.OLS(df[y].astype(float), sm.add_constant(df[[d] + covariates].astype(float))).fit()
    return float(fit.params[d]), float(fit.bse[d])


# --------------------------------------------------------------------------
# Dehejia & Wahba (1999), Table 3, p. 1059
# --------------------------------------------------------------------------
def replicate_lalonde() -> dict:
    nsw = load_nsw()
    nsw["age2"] = nsw["age"] ** 2
    where1, where2 = "Table 3, col. (1), p. 1059", "Table 3, col. (2), p. 1059"

    raw = estimate_rct(nsw, outcome_col="re78", treatment_col="treat")
    raw_cl = _classical_ols(nsw, "re78", "treat", [])
    adj = estimate_rct(nsw, outcome_col="re78", treatment_col="treat", covariate_cols=DW_NOTE_A)
    adj_cl = _classical_ols(nsw, "re78", "treat", DW_NOTE_A)

    obs = load_nsw_psid()
    obs_raw = estimate_rct(obs, outcome_col="re78", treatment_col="treat")
    obs_cl = _classical_ols(obs, "re78", "treat", [])
    match = estimate_matching(obs, outcome_col="re78", treatment_col="treat",
                              covariate_cols=NSW_COVARIATES, n_bootstrap=0)
    entropy = match.details["entropy"]["estimate"]
    ipw = match.details["ipw_att"]

    pub_match = Published(1691, 0, "Table 3, col. (7), p. 1059")
    rows = [
        Row("nsw_raw", Published(1794, 0, where1), raw.estimate),
        Row("nsw_raw_se", Published(633, 0, where1), raw.se, paper_spec=raw_cl[1], note="se_hc2"),
        Row("nsw_adj", Published(1672, 0, where2), adj.estimate, paper_spec=adj_cl[0], note="lin"),
        Row("nsw_adj_se", Published(638, 0, where2), adj.se, paper_spec=adj_cl[1], note="se_hc2"),
        Row("psid_raw", Published(-15205, 0, where1), obs_raw.estimate),
        Row("psid_raw_se", Published(1154, 0, where1), obs_raw.se, paper_spec=obs_cl[1], note="psid_se"),
        Row("psid_nn", pub_match, match.estimate, status=OTHER_ESTIMATOR, note="pscore_spec"),
        Row("psid_ipw", pub_match, ipw, status=OTHER_ESTIMATOR, note="pscore_spec"),
        Row("psid_entropy", pub_match, entropy, status=OTHER_ESTIMATOR, note="pscore_spec"),
    ]
    return {"rows": _finish(rows), "benchmark": raw.estimate,
            "n_treated": int(nsw["treat"].sum()), "n_control": int((nsw["treat"] == 0).sum()),
            "n_psid": int((obs["treat"] == 0).sum())}


# --------------------------------------------------------------------------
# Abadie, Diamond & Hainmueller (2010)
# --------------------------------------------------------------------------
ADH_WEIGHTS = {"Utah": 0.334, "Nevada": 0.234, "Montana": 0.199, "Colorado": 0.164, "Connecticut": 0.069}
ADH_TABLE1 = {   # Table 1, p. 499, column "Real California"
    "lnincome": 10.08, "age15to24": 17.40, "retprice": 89.42, "beer": 24.28,
    "cig1988": 90.10, "cig1980": 120.20, "cig1975": 127.10,
}


def _table1_california(df: pd.DataFrame) -> dict[str, float]:
    """Table 1's real-California column from the file: 1980-1988 means (beer 1984-1988)."""
    ca = df[df["state"] == TREATED_STATE].set_index("year")
    pre = ca.loc[1980:1988]
    return {"lnincome": float(pre["lnincome"].mean()), "age15to24": float(100 * pre["age15to24"].mean()),
            "retprice": float(pre["retprice"].mean()), "beer": float(ca.loc[1984:1988, "beer"].mean()),
            "cig1988": float(ca.loc[1988, "cigsale"]), "cig1980": float(ca.loc[1980, "cigsale"]),
            "cig1975": float(ca.loc[1975, "cigsale"])}


def replicate_prop99() -> dict:
    df = load_prop99()
    t1 = _table1_california(df)
    rows = [Row(f"t1_{k}", Published(v, 2, "Table 1, p. 499"), t1[k],
                note="age_window" if k == "age15to24" else None) for k, v in ADH_TABLE1.items()]

    sc = estimate_synthetic_control(df, unit_col="state", period_col="year", outcome_col="cigsale",
                                    treated_unit=TREATED_STATE, treatment_period=PROP99_YEAR,
                                    factor_models=False)
    gap = sc.details["paths"].set_index("period")["gap"]
    placebo = sc.details["placebo_gaps"]
    pre_years = placebo.index < PROP99_YEAR
    placebo_mspe = (placebo[pre_years] ** 2).mean()
    rmspe = lambda g: np.sqrt((g ** 2).mean())                                     # noqa: E731
    placebo_ratio = rmspe(placebo[~pre_years]) / rmspe(placebo[pre_years])
    above = sorted(placebo_ratio.index[placebo_ratio >= sc.details["rmspe_ratio"]])
    n_units = len(placebo.columns) + 1
    rows += [
        Row("sc_mean", Published(None, 0, "p. 500", "an average of almost 20 packs per capita"), sc.estimate),
        Row("sc_1997", Published(None, 0, "p. 501", "to 24 packs per year"), float(gap.loc[1997]), note="gap_1997"),
        Row("sc_2000", Published(None, 0, "p. 493–494", "about 26 packs lower"), float(gap.loc[2000])),
        Row("mspe_ca", Published(None, 0, "p. 501", "about 3"), float((gap[gap.index < PROP99_YEAR] ** 2).mean())),
        Row("mspe_median", Published(None, 0, "p. 501", "about 6"), float(placebo_mspe.median()), note="placebo_fit"),
        Row("mspe_nh", Published(3437, 0, "p. 502"), float(placebo_mspe["New Hampshire"])),
        Row("p_value", Published(1 / 39, 3, "p. 503"), sc.p_value, note="placebo_fit",
            extra={"rank": int(round(sc.p_value * n_units)), "units": n_units, "above_california": above}),
    ]
    ours_w = sc.details["weights"].set_index("donor")["weight"]
    weights = pd.DataFrame({"published": pd.Series(ADH_WEIGHTS), "ours": ours_w}).fillna(0.0)
    weights = weights[(weights["published"] > 0) | (weights["ours"] >= 0.001)]
    weights = weights.sort_values(["published", "ours"], ascending=False)
    return {"rows": _finish(rows), "weights": weights, "paths": sc.details["paths"],
            "n_donors": len(placebo.columns), "pre_years": int(pre_years.sum()),
            "post_years": int((~pre_years).sum())}


def agreement(rows: list[Row]) -> dict[str, int]:
    counts = {s: 0 for s in (AGREE, AGREE_PAPER_SPEC, DIFFERS, VERBAL, OTHER_ESTIMATOR)}
    for row in rows:
        counts[row.status] += 1
    return counts
