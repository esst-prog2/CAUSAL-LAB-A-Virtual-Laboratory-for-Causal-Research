"""
Causal Methods page (CAUSAL LAB spec: causal-methods-lab).

Hosts the seven additional identification strategies — RCT, Matching,
IV, RDD, Synthetic Control, DML, Interrupted Time Series. For the selected method the
researcher either generates its virtual world (known true effect) or
uploads a CSV and maps its columns to the method's roles, then runs
the estimator and sees the estimate, its diagnostics and a
method-specific plot.

Per-method state lives in `st.session_state.method_data[method]`, so
switching methods does not discard work done on another one. Every
string goes through the i18n layer (keys methods.*, mparam.*, and the
engines' own message keys).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Callable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from causal_lab.estimators.common import Z_95, MethodResult
from causal_lab.code_generator.methods import code_options, generate_method_code
from causal_lab.estimators import power
from causal_lab.estimators.rct import fisher_message
from causal_lab.estimators.blocked import design_study
from causal_lab.estimators import dag as dagmod
from causal_lab.estimators import do_calculus as dcmod
from causal_lab.estimators import conformal as cf
from causal_lab.estimators import sc_inference as scpi
from causal_lab.estimators import sc_refinements as scr
from causal_lab.estimators import cluster_small_sample as css
from causal_lab.estimators import intensive_margin as imarg
from causal_lab.estimators import matching_inference as minf
from causal_lab.estimators import mechanism_tests as mech
from causal_lab.estimators import intermediate_outcome as iot
from causal_lab.estimators import double_sampling as dsamp
from causal_lab.estimators import dml_biases as dmlb
from causal_lab.estimators import iv_exclusion as ivx
from causal_lab.estimators import mediation_designs as mdes
from causal_lab.estimators import selection_model as heck
from causal_lab.estimators import sampling_design as samp
from causal_lab.estimators import stable_balancing as sbw
from causal_lab.estimators import omnibus as omni
from causal_lab.estimators import iv_bounds as ivb
from causal_lab.estimators import match_options as mopt
from causal_lab.estimators import iv_compliers as ivc
from causal_lab.estimators import judge_iv as jiv
from causal_lab.estimators import sate_pate as sp
from causal_lab.estimators import shift_share as ssiv
from causal_lab.estimators import late_tests as lt
from causal_lab.estimators import boundary_rd as brd
from causal_lab.estimators import contagion as ctg
from causal_lab.estimators import factorial as fct
from causal_lab.estimators import missing_data as mdat
from causal_lab.estimators import design_extensions as dx
from causal_lab.estimators import attrition as attr
from causal_lab.estimators import admin_records as adm
from causal_lab.estimators import moderation as mod
from causal_lab.estimators import spatial_interference as spat
from causal_lab.estimators import rd_discrete as rdd_d
from causal_lab.estimators.interference import network_experiment, two_stage
from causal_lab.estimators.mediation import mediation
from causal_lab.estimators.rd_kink import estimate_kink
from causal_lab.estimators.rdd import APP_INFERENCE, INFERENCES
from causal_lab.estimators.registry import run_method, virtual_options
from causal_lab.robustness_engine.method_stress import run_method_stress_test
from causal_lab.simulation_engine.method_monte_carlo import run_method_monte_carlo
from causal_lab.simulation_engine import method_worlds as mw
from causal_lab.utils.column_mapping import METHOD_ROLES, prepare_mapped_frame, validate_mapping
from causal_lab.ui import style
from causal_lab.ui.page_text import F, R, error_text, references_caption
from causal_lab.utils.i18n import LocalizedError, Msg


@dataclass(frozen=True)
class Param:
    field: str
    min_value: float
    max_value: float
    step: float


@dataclass(frozen=True)
class MethodSpec:
    config_cls: type
    world: Callable
    params: tuple[Param, ...]


METHODS: dict[str, MethodSpec] = {
    "rct": MethodSpec(mw.RCTWorldConfig, mw.rct_world,
                      (Param("n", 50, 20000, 50), Param("ate", -5.0, 5.0, 0.1),
                       Param("effect_heterogeneity", 0.0, 3.0, 0.1), Param("covariate_strength", 0.0, 3.0, 0.1),
                       Param("share_treated", 0.1, 0.9, 0.05), Param("attrition", 0.0, 0.8, 0.05),
                       Param("other_outcomes", 0, 10, 1))),
    "matching": MethodSpec(mw.MatchingWorldConfig, mw.matching_world,
                           (Param("n", 100, 20000, 100), Param("att", -5.0, 5.0, 0.1),
                            Param("confounding_strength", 0.0, 3.0, 0.1),
                            Param("effect_heterogeneity", 0.0, 3.0, 0.1))),
    "iv": MethodSpec(mw.IVWorldConfig, mw.iv_world,
                     (Param("n", 100, 20000, 100), Param("effect", -5.0, 5.0, 0.1),
                      Param("instrument_strength", 0.0, 3.0, 0.05), Param("endogeneity", 0.0, 3.0, 0.1))),
    "rdd": MethodSpec(mw.RDDWorldConfig, mw.rdd_world,
                      (Param("n", 200, 50000, 100), Param("effect", -5.0, 5.0, 0.1), Param("cutoff", -5.0, 5.0, 0.1),
                       Param("curvature", 0.0, 5.0, 0.1), Param("noise_sd", 0.05, 5.0, 0.05),
                       Param("compliance", 0.05, 1.0, 0.05))),
    "synthetic_control": MethodSpec(mw.SyntheticControlWorldConfig, mw.synthetic_control_world,
                                    (Param("n_donors", 3, 80, 1), Param("n_periods", 6, 100, 1),
                                     Param("treatment_period", 2, 99, 1), Param("effect", -10.0, 10.0, 0.1),
                                     Param("noise_sd", 0.0, 3.0, 0.05), Param("n_covariates", 0, 10, 1))),
    "dml": MethodSpec(mw.DMLWorldConfig, mw.dml_world,
                      (Param("n", 200, 10000, 100), Param("theta", -5.0, 5.0, 0.1),
                       Param("n_covariates", 3, 50, 1), Param("nonlinearity", 0.0, 3.0, 0.1),
                       Param("binary_treatment", 0, 1, 1), Param("heterogeneity", 0.0, 2.0, 0.1))),
    "its": MethodSpec(mw.ITSWorldConfig, mw.its_world,
                      (Param("n_pre", 3, 300, 1), Param("n_post", 2, 300, 1), Param("level_change", -10.0, 10.0, 0.1),
                       Param("slope_change", -2.0, 2.0, 0.05), Param("pre_trend", -2.0, 2.0, 0.05),
                       Param("autocorrelation", 0.0, 0.95, 0.05), Param("curvature", 0.0, 10.0, 0.5),
                       Param("noise_sd", 0.05, 5.0, 0.05))),
}

NO_COLUMN = "—"


def _state(method: str) -> dict:
    store = st.session_state.setdefault("method_data", {})
    return store.setdefault(method, {"df": None, "truth": None, "mapping": None, "options": {},
                                     "source": None, "result": None, "error": None, "dropped": 0,
                                     "file_id": None})


# --------------------------------------------------------------------------
# Data input
# --------------------------------------------------------------------------
def _virtual_world_inputs(method: str, spec: MethodSpec, state: dict, L) -> None:
    defaults = spec.config_cls()
    values = {}
    cols = st.columns(3)
    for i, p in enumerate(spec.params):
        default = getattr(defaults, p.field)
        is_int = isinstance(default, int) and isinstance(p.step, int)
        widget_args = dict(min_value=int(p.min_value) if is_int else float(p.min_value),
                           max_value=int(p.max_value) if is_int else float(p.max_value),
                           value=default, step=p.step, key=f"mw_{method}_{p.field}")
        values[p.field] = cols[i % 3].number_input(L(f"mparam.{method}.{p.field}"), **widget_args)
    values["seed"] = int(st.number_input(L("common.seed"), min_value=0, value=42, step=1, key=f"mw_{method}_seed"))

    if st.button(L("methods.generate"), icon=":material/science:", type="primary", key=f"mw_{method}_generate"):
        valid_fields = {f.name for f in fields(spec.config_cls)}
        config = spec.config_cls(**{k: v for k, v in values.items() if k in valid_fields})
        try:
            df, truth = spec.world(config)
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        options = virtual_options(method, truth)
        if method == "rdd":
            options["inference"] = st.session_state.get("mw_rdd_inference", APP_INFERENCE)
        state.update(df=df, truth=truth, mapping=dict(truth["roles"]), options=options,
                     source="virtual", result=None, error=None, dropped=0, config=asdict(config),
                     stress=None, mc=None)
        st.success(F("methods.generated", rows=len(df), estimand=truth["estimand"], value=truth["true_effect"]))


def _upload_inputs(method: str, state: dict, L) -> None:
    uploaded = st.file_uploader(L("methods.csv_file"), type=["csv"], key=f"mw_{method}_upload")
    if uploaded is not None and uploaded.file_id != state["file_id"]:
        try:
            raw = pd.read_csv(uploaded)
        except Exception as exc:
            st.error(F("common.read_error", error=exc))
            return
        state.update(raw=raw, file_id=uploaded.file_id, result=None, error=None)
    raw = state.get("raw")
    if raw is None or state["file_id"] is None:
        return

    st.markdown(f"**{L('methods.mapping')}**")
    columns = list(raw.columns)
    mapping: dict = {}
    cols = st.columns(2)
    for i, role in enumerate(METHOD_ROLES[method]):
        target = cols[i % 2]
        label = R(role.label) + ("" if role.required else f" ({L('methods.optional')})")
        if role.multi:
            mapping[role.key] = target.multiselect(label, columns, key=f"mw_{method}_map_{role.key}")
        else:
            choice = target.selectbox(label, [NO_COLUMN] + columns, key=f"mw_{method}_map_{role.key}")
            mapping[role.key] = None if choice == NO_COLUMN else choice

    options: dict = {}
    if method == "rdd" and mapping.get("running") in raw.columns \
            and pd.api.types.is_numeric_dtype(raw[mapping["running"]]):
        running = raw[mapping["running"]].dropna()
        options["cutoff"] = st.number_input(L("methods.cutoff"), value=float(running.median()),
                                            key=f"mw_{method}_cutoff")
        bw = st.number_input(L("methods.bandwidth"), min_value=0.0, value=0.0, key=f"mw_{method}_bw")
        options["bandwidth"] = bw or None
        options["inference"] = st.session_state.get("mw_rdd_inference", APP_INFERENCE)
    if method == "synthetic_control" and mapping.get("unit") in raw.columns and mapping.get("period") in raw.columns:
        units = sorted(raw[mapping["unit"]].dropna().unique().tolist(), key=str)
        periods = sorted(raw[mapping["period"]].dropna().unique().tolist())
        c1, c2 = st.columns(2)
        options["treated_unit"] = c1.selectbox(L("methods.treated_unit"), units, key=f"mw_{method}_treated")
        options["treatment_period"] = c2.selectbox(L("methods.first_treated_period"), periods,
                                                   index=len(periods) // 2, key=f"mw_{method}_tperiod")
    if method == "its" and mapping.get("period") in raw.columns             and pd.api.types.is_numeric_dtype(raw[mapping["period"]]):
        periods = sorted(raw[mapping["period"]].dropna().unique().tolist())
        options["treatment_period"] = st.selectbox(L("methods.first_treated_period"), periods,
                                                   index=len(periods) // 2, key=f"mw_{method}_tperiod")

    problems = [R(p) for p in validate_mapping(raw, method, mapping)]
    if method == "rdd" and "cutoff" not in options:
        problems.append(L("methods.need_running"))
    if method == "synthetic_control" and "treated_unit" not in options:
        problems.append(L("methods.need_unit_period"))
    if method == "its" and "treatment_period" not in options:
        problems.append(L("methods.need_period"))
    if problems:
        for p in problems:
            st.error(p)
        state.update(df=None, source=None)
        return

    if (mapping, options) != (state["mapping"], state["options"]) or state["source"] != "upload":
        state.update(result=None, error=None)      # results belong to the previous mapping
    df, dropped = prepare_mapped_frame(raw, method, mapping)
    state.update(df=df, truth=None, mapping=mapping, options=options, source="upload", dropped=dropped)
    if dropped:
        st.info(F("methods.dropped", n=dropped))


# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------
def estimates_frame(rows: list[dict], L) -> pd.DataFrame:
    """The full estimation table, translated, numbers rounded for display."""
    def num(v, digits=4):
        return "" if v is None or not np.isfinite(v) else f"{v:.{digits}f}"
    out = []
    for r in rows:
        ci = "" if r["ci_low"] is None else f"[{num(r['ci_low'], 3)}, {num(r['ci_high'], 3)}]"
        out.append({L("tbl.col.estimand"): L(f"tbl.estimand.{r['estimand']}"), L("tbl.col.estimator"): R(r["estimator"]),
                    L("tbl.col.estimate"): num(r["estimate"]), L("tbl.col.se"): num(r["se"]), L("common.ci95"): ci,
                    L("tbl.col.p"): num(r["p_value"]), "N": "" if r["n"] is None else str(r["n"])})
    return pd.DataFrame(out)


def _estimates_table(result: MethodResult, L) -> None:
    rows = result.details.get("estimates")
    if not rows:
        return
    st.markdown(f"**{L('tbl.title')}**")
    st.dataframe(estimates_frame(rows, L), width="stretch", hide_index=True)
    st.caption(L("tbl.caption"))


def _bounds_section(result: MethodResult, truth: dict | None, L) -> None:
    """Partial identification: Manski bounds (matching) or Lee bounds (RCT with
    missing outcomes), each with its Imbens-Manski 95% interval."""
    d = result.details
    if d.get("manski"):
        m = d["manski"]
        st.markdown(f"**{L('bounds.manski_title')}**")
        rows = []
        for a, b in m["bounds"].items():
            rows.append({L("bounds.col.assumption"): L(f"bounds.assumption.{a}"),
                         L("bounds.col.lower"): "" if b["empty"] else f"{b['low']:.4f}",
                         L("bounds.col.upper"): "" if b["empty"] else f"{b['high']:.4f}",
                         L("bounds.col.ci"): L("bounds.empty") if b["empty"] else f"[{b['ci_low']:.3f}, {b['ci_high']:.3f}]"})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        st.caption(F("bounds.manski_caption", low=m["y_min"], high=m["y_max"]))
    if d.get("lee"):
        lee = d["lee"]
        st.markdown(f"**{L('bounds.lee_title')}**")
        c1, c2 = st.columns(2)
        c1.metric(L("bounds.lee_bounds"), f"[{lee['low']:.4f}, {lee['high']:.4f}]")
        c2.metric(L("bounds.col.ci"), f"[{lee['ci_low']:.3f}, {lee['ci_high']:.3f}]")
        st.caption(F("bounds.lee_caption", missing=lee["n_missing"], p1=lee["p1"], p0=lee["p0"], q=lee["q"],
                     trimmed=L(f"bounds.trimmed.{lee['trimmed']}")))
        if truth and "true_effect_always_observed" in truth:
            st.caption(F("bounds.lee_truth", value=truth["true_effect_always_observed"]))
        references_caption("bounds")


MT_COLUMNS = ("p_raw", "p_bonferroni", "p_holm", "p_romano_wolf", "p_bh", "p_by")


def family_frame(family: list[dict], L) -> pd.DataFrame:
    """The multiple-outcome table, translated."""
    return pd.DataFrame([{L("mt.col.outcome"): r["outcome"], L("tbl.col.estimate"): f"{r['estimate']:.4f}",
                          L("tbl.col.se"): f"{r['se']:.4f}", **{L(f"mt.col.{c}"): f"{r[c]:.4f}" for c in MT_COLUMNS}}
                         for r in family])


def _power_section(result: MethodResult, L) -> None:
    """Design calculator (course lectures 18-19): MDE of this sample and the
    units needed for a chosen effect, under the design levers."""
    d = result.details
    if result.key != "rct" or "sd_treated" not in d:
        return
    with st.expander(L("power.title"), icon=":material/straighten:"):
        n, p_obs = d["n_treated"] + d["n_control"], d["n_treated"] / (d["n_treated"] + d["n_control"])
        c1, c2, c3 = st.columns(3)
        sd1 = c1.number_input(L("power.sd1"), min_value=0.0, value=round(d["sd_treated"], 4), key="pw_sd1")
        sd0 = c2.number_input(L("power.sd0"), min_value=0.0, value=round(d["sd_control"], 4), key="pw_sd0")
        p = c3.number_input(L("power.p"), min_value=0.01, max_value=0.99, value=min(0.99, max(0.01, round(p_obs, 2))), key="pw_p")
        c1, c2, c3, c4 = st.columns(4)
        r2 = c1.number_input(L("power.r2"), min_value=0.0, max_value=0.99, value=0.0, step=0.05, key="pw_r2")
        m = c2.number_input(L("power.cluster"), min_value=1, value=1, key="pw_m")
        icc = c3.number_input(L("power.icc"), min_value=0.0, max_value=1.0, value=0.0, step=0.01, key="pw_icc")
        comp = c4.number_input(L("power.compliance"), min_value=0.01, max_value=1.0, value=1.0, step=0.05, key="pw_c")
        target = st.number_input(L("power.target"), min_value=0.0001, value=max(0.0001, round(0.2 * sd0, 4)), key="pw_t")
        try:
            levers = dict(r2=r2, cluster_size=m, icc=icc, compliance=comp)
            this_mde = power.mde(n, sd1, sd0, p, **levers)
            needed = power.sample_size(target, sd1, sd0, p, **levers)
            needed_neyman = power.sample_size(target, sd1, sd0, power.neyman_allocation(sd1, sd0), **levers)
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        c1, c2, c3 = st.columns(3)
        c1.metric(F("power.mde_label", n=n), f"{this_mde:.4f}")
        c2.metric(F("power.needed_label", effect=target), f"{needed:,}")
        c3.metric(F("power.neyman_label", p=power.neyman_allocation(sd1, sd0)), f"{needed_neyman:,}")
        st.caption(L("power.caption"))


def _family_section(result: MethodResult, L) -> None:
    family = result.details.get("multiple_testing")
    if not family:
        return
    st.markdown(f"**{L('mt.title')}**")
    st.dataframe(family_frame(family, L), width="stretch", hide_index=True)
    st.caption(F("mt.caption", m=len(family)))
    references_caption("multiple_testing")
    index = result.details.get("summary_indices")
    if index is not None:
        st.markdown(f"**{L('idx.title')}**")
        table = index.table.assign(method=[L(f"idx.method.{m}") for m in index.table["method"]])
        st.dataframe(table.rename(columns={c: L(f"idx.col.{c}") for c in table.columns}).round(4),
                     width="stretch", hide_index=True)
        weights = index.weights.rename(columns={c: L(f"idx.method.{c}") if c != "outcome" else L("idx.col.outcome")
                                                for c in index.weights.columns})
        st.markdown(f"**{L('idx.weights_title')}**")
        st.dataframe(weights.round(3), width="stretch", hide_index=True)
        st.caption(F("idx.caption", draws=index.draws))
        references_caption("summary_index")


def _metrics(result: MethodResult, truth: dict | None, L) -> None:
    c1, c2, c3 = st.columns(3)
    c1.metric(F("methods.estimate_of", estimand=R(result.estimand)), f"{result.estimate:.4f}")
    if result.se is not None:
        c2.metric(L("methods.std_error"), f"{result.se:.4f}")
        c3.metric(L("common.ci95"), f"[{result.ci_low:.3f}, {result.ci_high:.3f}]")
    else:
        c2.metric(L("methods.std_error"), "—")
        c3.metric(L("methods.placebo_p"), f"{result.p_value:.3f}")
    if truth is not None:
        st.markdown(f"#### {L('methods.truth')}")
        c1, c2, c3 = st.columns(3)
        c1.metric(L("common.estimate"), f"{result.estimate:.4f}")
        c2.metric(L("methods.true_effect"), f"{truth['true_effect']:.4f}")
        c3.metric(L("common.bias"), f"{result.estimate - truth['true_effect']:+.4f}")
    for w in result.warnings:
        st.warning(R(w))


def _balance_chart(balance: pd.DataFrame, columns: list[tuple[str, str]], L) -> go.Figure:
    fig = go.Figure()
    for col, name in columns:
        fig.add_trace(go.Scatter(x=balance[col], y=balance["covariate"], mode="markers",
                                 marker=dict(size=11), name=name))
    for x in (-0.1, 0.1):
        fig.add_vline(x=x, line_dash="dot", line_color=style.MUTED)
    fig.update_layout(title=L("methods.balance_title"), xaxis_title=L("methods.std_diff"),
                      height=320, margin=dict(t=50, b=30))
    return fig


def _binned(x: pd.Series, y: pd.Series, n_bins: int = 20) -> pd.DataFrame:
    bins = pd.qcut(x, q=min(n_bins, x.nunique()), duplicates="drop")
    return pd.DataFrame({"x": x, "y": y}).groupby(bins, observed=True).mean()


def _comparison_chart(result: MethodResult, name: str, other: float, other_se: float, other_name: str,
                      truth: dict | None, L) -> go.Figure:
    fig = go.Figure(go.Scatter(
        x=[result.estimate, other], y=[name, other_name], mode="markers", marker=dict(size=12),
        error_x=dict(type="data", array=[Z_95 * result.se, Z_95 * other_se], visible=True)))
    if truth is not None:
        fig.add_vline(x=truth["true_effect"], line_dash="dash", line_color=style.TRUTH,
                      annotation_text=L("methods.true_effect"))
    fig.update_layout(title=L("methods.estimate_ci"), xaxis_title=L("methods.effect"), height=260,
                      margin=dict(t=50, b=30))
    return fig


def _translated_table(df: pd.DataFrame, L) -> pd.DataFrame:
    """Rename the engines' technical column names for display."""
    return df.rename(columns=lambda c: L(f"col.{c}"))


@st.cache_data(show_spinner=False, max_entries=8)
def _kink_example(cfg: mw.KinkWorldConfig):
    df, truth = mw.kink_world(cfg)
    fuzzy = cfg.benefit_noise > 0
    result = estimate_kink(df, "Y", "X", truth["cutoff"], treatment_col="B" if fuzzy else None,
                           rule_kink=truth["rule_kink"])
    return df, truth, result


@st.cache_data(show_spinner=False, max_entries=8)
def _mediation_example(cfg: mw.MediationWorldConfig):
    df, truth = mw.mediation_world(cfg)
    return truth, mediation(df, "Y", "T", "M", ["X"], ["Z"] if "Z" in df else None, m_ref=truth["m_ref"])


@st.cache_data(show_spinner=False, max_entries=8)
def _mech_example(cfg: mech.MechanismWorldConfig):
    y, d, m, truth = mech.mechanism_world(cfg)
    return mech.mechanism_test(y, d, m, seed=cfg.seed), mech.baron_kenny_direct(y, d, m), truth


@st.cache_data(show_spinner=False, max_entries=4)
def _mech_study(cfg: mech.MechanismWorldConfig):
    return mech.mechanism_study(cfg, reps=100, draws=100)


def _mech_section(L) -> None:
    """Testing the sharp null of full mediation (Kwon & Roth 2026), course lecture 20."""
    with st.expander(L("mech.title")):
        st.caption(L("mech.intro"))
        c = st.columns(4)
        cfg = mech.MechanismWorldConfig(
            n=int(c[0].number_input(L("mech.n"), 200, 100_000, 2000, 100, key="mech_n")),
            always_share=c[1].number_input(L("mech.always"), 0.05, 0.9, 0.4, 0.05, key="mech_at"),
            never_share=c[2].number_input(L("mech.never"), 0.05, 0.9, 0.45, 0.05, key="mech_nt"),
            m_effect=c[3].number_input(L("mech.m_effect"), 0.0, 0.5, 0.3, 0.05, key="mech_b"),
            direct_never=c[0].number_input(L("mech.direct_never"), 0.0, 1.0, 0.0, 0.05, key="mech_dn"),
            direct_always=c[1].number_input(L("mech.direct_always"), 0.0, 1.0, 0.0, 0.05, key="mech_da"),
            seed=int(c[2].number_input(L("mech.seed"), 0, 10 ** 6, 42, 1, key="mech_seed")))
        try:
            with st.spinner(L("mech.running")):
                r, (bk, bk_se), truth = _mech_example(cfg)
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        m = st.columns(4)
        m[0].metric(L("mech.p_value"), f"{r.kitagawa['p_value']:.4f}")
        m[1].metric(L("mech.nu_never"), f"{r.nu_never:.3f}", help=F("mech.truth", value=truth["nu_never"]))
        m[2].metric(L("mech.nu_always"), f"{r.nu_always:.3f}", help=F("mech.truth", value=truth["nu_always"]))
        m[3].metric(L("mech.baron_kenny"), f"{bk:.4f}", help=F("mech.bk_se", se=bk_se))
        cells = r.cells.assign(m=[L(f"mech.m.{int(v)}") for v in r.cells["m"]])
        st.dataframe(cells.rename(columns={k: L(f"mech.col.{k}") for k in cells.columns}).round(4),
                     width="stretch", hide_index=True)
        st.caption(F("mech.caption", nt=r.shares["never_takers"], c=r.shares["compliers"], at=r.shares["always_takers"],
                     s0=r.sup_delta[0], s1=r.sup_delta[1], tn=truth["nu_never"], ta=truth["nu_always"]))
        if st.toggle(L("mech.run_study"), key="mech_run"):
            with st.spinner(L("mech.running")):
                s = _mech_study(cfg)
            st.caption(F("mech.study_caption", **s))
        st.caption(L("mech.validation"))
        references_caption("mechanism_tests")


@st.cache_data(show_spinner=False, max_entries=8)
def _dmlb_example(cfg: dmlb.DmlWorldConfig):
    y, d, x, tau = dmlb.dml_world(cfg)
    return dmlb.estimates(y, d, x, seed=cfg.seed), tau


def _dmlb_section(L) -> None:
    """Regularization bias of ML plug-ins and overfitting bias without cross-fitting (course lecture 8)."""
    with st.expander(L("dmlb.title")):
        st.caption(L("dmlb.intro"))
        c = st.columns(4)
        cfg = dmlb.DmlWorldConfig(
            n=int(c[0].number_input(L("dmlb.n"), 200, 5000, 1000, 100, key="dmlb_n")),
            covariates=int(c[1].number_input(L("dmlb.covariates"), 2, 20, 5, 1, key="dmlb_p")),
            confounding=c[2].number_input(L("dmlb.confounding"), 0.0, 3.0, 1.0, 0.25, key="dmlb_conf"),
            seed=int(c[3].number_input(L("dmlb.seed"), 0, 10 ** 6, 42, 1, key="dmlb_seed")))
        if not st.toggle(L("dmlb.run"), key="dmlb_run"):
            st.caption(L("dmlb.validation"))
            references_caption("dml_biases")
            return
        try:
            with st.spinner(L("dmlb.running")):
                est, tau = _dmlb_example(cfg)
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        t = pd.DataFrame([{"estimator": L(f"dmlb.est.{k}"), "estimate": v[0], "error": v[0] - tau, "se": v[1]}
                          for k, v in est.items()])
        st.dataframe(t.rename(columns={k: L(f"dmlb.col.{k}") for k in t.columns}).round(4), width="stretch",
                     hide_index=True)
        st.caption(F("dmlb.caption", tau=tau, n=cfg.n))
        st.caption(L("dmlb.validation"))
        references_caption("dml_biases")


def _mediation_section(L) -> None:
    """Mediation analysis on its own simulated experiment (course lecture 20)."""
    with st.expander(L("mediation.title")):
        st.caption(L("mediation.intro"))
        c = st.columns(4)
        cfg = mw.MediationWorldConfig(
            t_on_m=c[0].number_input(L("mediation.t_on_m"), -3.0, 3.0, 1.0, 0.1, key="med_a"),
            m_on_y=c[1].number_input(L("mediation.m_on_y"), -3.0, 3.0, 0.5, 0.1, key="med_b"),
            direct=c[2].number_input(L("mediation.direct"), -3.0, 3.0, 0.5, 0.1, key="med_d"),
            interaction=c[3].number_input(L("mediation.interaction"), -3.0, 3.0, 0.0, 0.1, key="med_tm"),
            binary_mediator=int(c[0].checkbox(L("mediation.binary"), False, key="med_binary")),
            error_correlation=c[1].number_input(L("mediation.error_correlation"), -0.9, 0.9, 0.0, 0.1,
                                                key="med_rho"),
            post_treatment=c[2].number_input(L("mediation.post_treatment"), 0.0, 3.0, 0.0, 0.1, key="med_z"),
            n=int(c[3].number_input(L("mediation.n"), 200, 20000, 1000, 100, key="med_n")),
            seed=int(c[3].number_input(L("mediation.seed"), 0, 10 ** 6, 42, 1, key="med_seed")))
        truth, result = _mediation_example(cfg)
        table = result.table.copy()
        table["truth"] = [truth.get(k) for k in table["estimand"]]
        table["estimand"] = [L(f"mediation.estimand.{k}") for k in table["estimand"]]
        st.dataframe(table.rename(columns={c: L(f"mediation.col.{c}") for c in table.columns}).round(4),
                     width="stretch", hide_index=True)
        st.caption(F("mediation.caption", draws=result.draws, m=truth["m_ref"]))
        if result.sensitivity is not None:
            s = result.sensitivity
            fig = go.Figure([
                go.Scatter(x=s["rho"], y=s["ci_high"], mode="lines", line=dict(width=0), showlegend=False),
                go.Scatter(x=s["rho"], y=s["ci_low"], mode="lines", line=dict(width=0), fill="tonexty",
                           name=L("common.ci95")),
                go.Scatter(x=s["rho"], y=s["acme"], mode="lines", name="ACME(rho)")])
            fig.add_hline(y=0, line_dash="dot", line_color="gray")
            fig.update_layout(title=L("mediation.sensitivity_title"), xaxis_title="rho", yaxis_title="ACME",
                              height=340, margin=dict(t=50, b=30))
            st.plotly_chart(fig, width="stretch")
            st.caption(F("mediation.sensitivity_caption", rho=result.rho_zero, sobel=result.sobel_se))
        st.caption(L("mediation.validation"))
        references_caption("mediation")


@st.cache_data(show_spinner=False, max_entries=8)
def _design_study(n: int, tau: float, gamma: float, reps: int, seed: int) -> pd.DataFrame:
    return design_study(n=n, tau=tau, gamma=gamma, reps=reps, seed=seed)


@st.cache_data(show_spinner=False, max_entries=8)
def _sate_run(cfg: sp.SatePateConfig):
    return sp.simulate(cfg)


def _sate_section(state: dict, L) -> None:
    """Sample versus population average effects and the Neyman variance (course lecture 5)."""
    with st.expander(L("sate.title")):
        st.caption(L("sate.intro"))
        m, df = state["mapping"], state["df"]
        y, d = m.get("outcome"), m.get("treatment")
        xs = [c for c in (m.get("covariates") or []) if c in df and pd.api.types.is_numeric_dtype(df[c])]
        if y in df and d in df:
            st.markdown(f"**{L('sate.data_title')}**")
            sub = df[[y, d] + xs].dropna()
            try:
                t = sp.sample_table(sub[y], sub[d], sub[xs].to_numpy() if xs else None)
                t = t.assign(target=[L(f"sate.target.{v}") for v in t["variance"]],
                             variance=[L(f"sate.variance.{v}") for v in t["variance"]])
                st.dataframe(t.rename(columns={c: L(f"sate.col.{c}") for c in t.columns}).round(4), width="stretch",
                             hide_index=True)
            except LocalizedError as exc:
                st.error(error_text(exc))
        st.markdown(f"**{L('sate.world_title')}**")
        c = st.columns(4)
        cfg = sp.SatePateConfig(
            population=int(c[0].number_input(L("sate.population"), 20, 100000, 10000, 100, key="sate_pop")),
            n=int(c[1].number_input(L("sate.n"), 4, 5000, 200, 10, key="sate_n")),
            treated_share=c[2].number_input(L("sate.share"), 0.05, 0.95, 0.5, 0.05, key="sate_share"),
            effect=c[3].number_input(L("sate.effect"), -5.0, 5.0, 1.0, 0.1, key="sate_effect"),
            heterogeneity=c[0].number_input(L("sate.heterogeneity"), 0.0, 5.0, 1.0, 0.1, key="sate_het"),
            correlation=c[1].number_input(L("sate.correlation"), -1.0, 1.0, 0.0, 0.1, key="sate_rho",
                                          help=L("sate.correlation_help")),
            draws=int(c[2].number_input(L("sate.draws"), 100, 10000, 1000, 100, key="sate_draws")),
            seed=int(c[3].number_input(L("sate.seed"), 0, 10 ** 6, 42, 1, key="sate_seed")),
            skewed=c[0].checkbox(L("sate.skewed"), False, key="sate_skewed"))
        try:
            with st.spinner(L("sate.running")):
                r = _sate_run(cfg)
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=r.sates, name=L("sate.hist_sate"), opacity=0.6, histnorm="probability density"))
        fig.add_trace(go.Histogram(x=r.estimates, name=L("sate.hist_estimate"), opacity=0.6,
                                   histnorm="probability density"))
        fig.add_vline(x=r.pate, line_dash="dash", line_color=style.MARKER)
        fig.update_layout(barmode="overlay", title=F("sate.plot_title", pate=r.pate), height=320,
                          margin=dict(t=50, b=30))
        st.plotly_chart(fig, width="stretch")
        c1, c2 = st.columns(2)
        v = r.variances.assign(component=[L(f"sate.component.{k}") for k in r.variances["component"]])
        c1.dataframe(v.rename(columns={k: L(f"sate.col.{k}") for k in v.columns}).round(5), width="stretch",
                     hide_index=True)
        cv = r.coverage.assign(estimator=[L(f"sate.variance.{k}") for k in r.coverage["estimator"]])
        c2.dataframe(cv.rename(columns={k: L(f"sate.col.{k}") for k in cv.columns}).round(4), width="stretch",
                     hide_index=True)
        st.caption(F("sate.caption", draws=r.draws))
        st.caption(L("sate.validation"))
        references_caption("sate_pate")


def _design_section(L) -> None:
    """Blocked and matched-pair designs (course lectures 18-19)."""
    with st.expander(L("design.title")):
        st.caption(L("design.intro"))
        c = st.columns(5)
        n = int(c[0].number_input(L("design.n"), 40, 2000, 200, 4, key="design_n"))
        tau = c[1].number_input(L("design.tau"), -3.0, 3.0, 0.5, 0.1, key="design_tau")
        gamma = c[2].number_input(L("design.gamma"), -3.0, 3.0, 1.5, 0.1, key="design_gamma")
        reps = int(c[3].number_input(L("design.reps"), 50, 2000, 300, 50, key="design_reps"))
        seed = int(c[4].number_input(L("design.seed"), 0, 10 ** 6, 0, 1, key="design_seed"))
        try:
            table = _design_study(n - n % 4, tau, gamma, reps, seed)
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        table = table.assign(design=[L(f"design.design.{v}") for v in table["design"]],
                             se_type=[L(f"design.se.{v}") for v in table["se_type"]])
        st.dataframe(table.rename(columns={col: L(f"design.col.{col}") for col in table.columns}).round(3),
                     width="stretch", hide_index=True)
        st.caption(L("design.caption"))
        references_caption("blocked_designs")


@st.cache_data(show_spinner=False, max_entries=8)
def _factorial_example(cfg: fct.FactorialConfig, reps: int):
    df = fct.factorial_data(cfg)
    return (fct.factorial_estimates(df, cfg.status_quo_b), fct.design_mdes(cfg),
            fct.factorial_simulation(cfg, reps))


def _factorial_section(L) -> None:
    """2 x 2 factorial designs and the policy critique of Muralidharan et al. (course lecture 19)."""
    with st.expander(L("fact.title")):
        st.caption(L("fact.intro"))
        c = st.columns(4)
        cfg = fct.FactorialConfig(
            n=int(c[0].number_input(L("fact.n"), 24, 24000, 960, 12, key="fact_n")) // 12 * 12,
            effect_a=c[1].number_input(L("fact.effect_a"), -3.0, 3.0, 0.2, 0.05, key="fact_a"),
            effect_b=c[2].number_input(L("fact.effect_b"), -3.0, 3.0, 0.2, 0.05, key="fact_b"),
            interaction=c[3].number_input(L("fact.interaction"), -3.0, 3.0, -0.2, 0.05, key="fact_g"),
            sd=c[0].number_input(L("fact.sd"), 0.05, 10.0, 1.0, 0.05, key="fact_sd"),
            status_quo_b=c[1].number_input(L("fact.status_quo"), 0.0, 1.0, 0.0, 0.1, key="fact_q",
                                           help=L("fact.status_quo_help")),
            seed=int(c[2].number_input(L("fact.seed"), 0, 10 ** 6, 42, 1, key="fact_seed")))
        reps = int(c[3].number_input(L("fact.reps"), 50, 5000, 500, 50, key="fact_reps"))
        try:
            with st.spinner(L("fact.running")):
                est, mdes, sim = _factorial_example(cfg, reps)
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        truth = fct.factorial_truth(cfg)
        est = est.assign(truth=[truth[e] for e in est["estimand"]],
                         estimand=[L(f"fact.estimand.{e}") for e in est["estimand"]])
        st.dataframe(est.rename(columns={k: L(f"fact.col.{k}") for k in est.columns}).round(4), width="stretch",
                     hide_index=True)
        st.caption(L("fact.estimates_caption"))
        m = mdes.assign(contrast=[L(f"fact.contrast.{v}") for v in mdes["contrast"]])
        st.markdown(f"**{L('fact.mde_title')}**")
        st.dataframe(m.rename(columns={k: L(f"fact.col.{k}") for k in m.columns}).round(4), width="stretch",
                     hide_index=True)
        st.markdown(f"**{F('fact.sim_title', reps=reps, q=cfg.status_quo_b)}**")
        s = sim.assign(estimator=[L(f"fact.estimator.{v}") for v in sim["estimator"]])
        st.dataframe(s.rename(columns={k: L(f"fact.col.{k}") for k in s.columns}).round(4), width="stretch",
                     hide_index=True)
        st.caption(L("fact.sim_caption"))
        st.caption(L("fact.validation"))
        references_caption("factorial")


@st.cache_data(show_spinner=False, max_entries=8)
def _cluster_pairs_example(cfg: fct.ClusterPairsConfig, reps: int):
    return fct.cluster_truth(cfg), fct.cluster_pairs_simulation(cfg, reps)


def _cluster_pairs_section(L) -> None:
    """Cluster-randomized matched pairs (course lecture 19)."""
    with st.expander(L("cpair.title")):
        st.caption(L("cpair.intro"))
        c = st.columns(4)
        cfg = fct.ClusterPairsConfig(
            clusters=int(c[0].number_input(L("cpair.clusters"), 8, 2000, 40, 4, key="cpair_j")) // 4 * 4,
            mean_size=c[1].number_input(L("cpair.mean_size"), 2.0, 1000.0, 30.0, 1.0, key="cpair_size"),
            size_dispersion=c[2].number_input(L("cpair.dispersion"), 0.0, 2.0, 0.8, 0.1, key="cpair_disp"),
            icc=c[3].number_input(L("cpair.icc"), 0.0, 0.95, 0.1, 0.05, key="cpair_icc"),
            size_effect=c[0].number_input(L("cpair.size_effect"), -3.0, 3.0, 0.5, 0.1, key="cpair_se"),
            effect=c[1].number_input(L("cpair.effect"), -3.0, 3.0, 0.3, 0.1, key="cpair_effect"),
            effect_size_slope=c[2].number_input(L("cpair.effect_slope"), -3.0, 3.0, 0.2, 0.1, key="cpair_slope",
                                                help=L("cpair.effect_slope_help")),
            seed=int(c[3].number_input(L("cpair.seed"), 0, 10 ** 6, 42, 1, key="cpair_seed")))
        reps = int(c[0].number_input(L("cpair.reps"), 50, 5000, 500, 50, key="cpair_reps"))
        try:
            with st.spinner(L("cpair.running")):
                truth, sim = _cluster_pairs_example(cfg, reps)
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        s = sim.assign(design=[L(f"cpair.design.{v}") for v in sim["design"]])
        st.dataframe(s.rename(columns={k: L(f"cpair.col.{k}") for k in s.columns}).round(4), width="stretch",
                     hide_index=True)
        st.caption(F("cpair.caption", reps=reps, truth=truth, clusters=cfg.clusters))
        st.caption(L("cpair.validation"))
        references_caption("cluster_pairs")


@st.cache_data(show_spinner=False, max_entries=8)
def _css_example(cfg: css.ClusterWorldConfig):
    y, x, codes, tau = css.cluster_world(cfg)
    fit = css.cluster_fit(y, x, codes, null=0.0, bootstrap=999, seed=cfg.seed)
    sizes = np.bincount(codes)
    return fit, sizes, tau


@st.cache_data(show_spinner=False, max_entries=4)
def _css_study(cfg: css.ClusterWorldConfig):
    return css.coverage_study(cfg, cluster_counts=(6, 10, 20), reps=150, bootstrap=199)


def _css_section(L) -> None:
    """Few clusters: Moulton factor, CR1, CR2 with Bell-McCaffrey degrees of freedom, wild cluster bootstrap (course lecture 4)."""
    with st.expander(L("css.title")):
        st.caption(L("css.intro"))
        c = st.columns(4)
        cfg = css.ClusterWorldConfig(
            clusters=int(c[0].number_input(L("css.clusters"), 4, 200, 10, 1, key="css_g")),
            mean_size=int(c[1].number_input(L("css.mean_size"), 2, 500, 30, 1, key="css_size")),
            icc=c[2].number_input(L("css.icc"), 0.0, 0.9, 0.2, 0.05, key="css_icc"),
            treated_share=c[3].number_input(L("css.treated_share"), 0.05, 0.95, 0.5, 0.05, key="css_share"),
            unequal=c[0].checkbox(L("css.unequal"), key="css_unequal"),
            treated_noise=c[1].number_input(L("css.treated_noise"), 0.2, 5.0, 1.0, 0.1, key="css_noise"),
            effect=c[2].number_input(L("css.effect"), -3.0, 3.0, 0.0, 0.1, key="css_effect"),
            seed=int(c[3].number_input(L("css.seed"), 0, 10 ** 6, 42, 1, key="css_seed")))
        try:
            with st.spinner(L("css.running")):
                fit, sizes, tau = _css_example(cfg)
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        rows = [{"method": L(f"css.method.{m}"), "se": fit.se.get(se_key, np.nan), "df": df, "p": fit.p[m]}
                for m, se_key, df in (("iid", "iid", fit.n - 2), ("cr1_normal", "cr1", np.inf),
                                      ("cr1_t", "cr1", fit.df["cr1"]), ("cr2_bm", "cr2", fit.df["cr2_bm"]),
                                      ("wcr_rademacher", "", np.nan), ("wcr_webb", "", np.nan))]
        table = pd.DataFrame(rows)
        st.dataframe(table.rename(columns={k: L(f"css.col.{k}") for k in table.columns}).round(4), width="stretch",
                     hide_index=True)
        moulton = css.moulton_factor(sizes, 1.0, cfg.icc)
        st.caption(F("css.caption", est=fit.estimate, tau=tau, n=fit.n, g=fit.clusters, df=fit.df["cr2_bm"],
                     moulton=moulton, ratio=float(fit.se["cr2"] / fit.se["iid"]) ** 2))
        if st.toggle(L("css.run_study"), key="css_run"):
            with st.spinner(L("css.running")):
                sim = _css_study(cfg)
            sim = sim.rename(columns={k: L(f"css.method.{k}") if k in css.METHODS else L(f"css.col.{k}")
                                      for k in sim.columns})
            st.dataframe(sim.round(3), width="stretch", hide_index=True)
            st.caption(L("css.study_caption"))
        st.caption(L("css.validation"))
        references_caption("cluster_small_sample")


@st.cache_data(show_spinner=False, max_entries=8)
def _spatial_example(cfg: spat.SpatialWorldConfig, cutoff: float):
    table, world, z = spat.spatial_experiment(cfg, cutoff)
    return table, world.x, z


def _spatial_section(L) -> None:
    """Spatial interference and the average marginalized effect (course lecture 21)."""
    with st.expander(L("spat.title")):
        st.caption(L("spat.intro"))
        c = st.columns(4)
        cfg = spat.SpatialWorldConfig(
            points=int(c[0].number_input(L("spat.points"), 10, 1000, 100, 10, key="spat_n")),
            treated_share=c[1].number_input(L("spat.share"), 0.1, 0.9, 0.5, 0.05, key="spat_p"),
            effect=c[2].number_input(L("spat.effect"), -5.0, 5.0, 1.0, 0.1, key="spat_effect"),
            decay=c[3].number_input(L("spat.decay"), 0.1, 5.0, 1.0, 0.1, key="spat_decay"),
            baseline_sd=c[0].number_input(L("spat.baseline_sd"), 0.0, 5.0, 1.0, 0.1, key="spat_bsd"),
            baseline_range=c[1].number_input(L("spat.baseline_range"), 0.2, 10.0, 2.0, 0.1, key="spat_brange"),
            noise=c[2].number_input(L("spat.noise"), 0.0, 5.0, 0.5, 0.1, key="spat_noise"),
            seed=int(c[3].number_input(L("spat.seed"), 0, 10 ** 6, 42, 1, key="spat_seed")))
        cutoff = c[0].number_input(L("spat.cutoff"), 0.1, 10.0, 2.0, 0.1, key="spat_cutoff",
                                   help=L("spat.cutoff_help"))
        try:
            with st.spinner(L("spat.running")):
                t, xy, z = _spatial_example(cfg, cutoff)
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        fig = go.Figure([
            go.Scatter(x=list(t["distance"]) + list(t["distance"][::-1]),
                       y=list(t["null_high"]) + list(t["null_low"][::-1]), fill="toself", line=dict(width=0),
                       opacity=0.25, name=L("spat.null_band")),
            go.Scatter(x=t["distance"], y=t["hajek"], mode="lines+markers", name=L("spat.hajek"),
                       error_y=dict(type="data", symmetric=False, array=t["ci_high"] - t["hajek"],
                                    arrayminus=t["hajek"] - t["ci_low"])),
            go.Scatter(x=t["distance"], y=t["truth"], mode="lines", line=dict(dash="dash"), name=L("spat.truth"))])
        fig.add_hline(y=0, line_dash="dot", line_color="gray")
        fig.update_layout(title=L("spat.plot_title"), xaxis_title=L("spat.distance"), height=360,
                          margin=dict(t=50, b=30))
        st.plotly_chart(fig, width="stretch")
        st.dataframe(t.rename(columns={k: L(f"spat.col.{k}") for k in t.columns}).round(4), width="stretch",
                     hide_index=True)
        st.caption(F("spat.caption", n=len(z), treated=int(z.sum()), cutoff=cutoff, draws=spat.NULL_DRAWS,
                     circle=spat.CIRCLE_POINTS))
        st.caption(L("spat.validation"))
        references_caption("spatial_interference")


MOD_AUTO_N = 3000         # page data: above this the kernel analysis waits for a toggle
MOD_WORLD_MAX_N = 5000    # simulated world: about a minute at the maximum (1000 bootstrap draws)


@st.cache_data(show_spinner=False, max_entries=8)
def _moderation_run(y, d, w, controls, bins: int, boot: int, seed: int):
    return mod.moderation_analysis(y, d, w, controls, bins=bins, boot=boot, seed=seed)


@st.cache_data(show_spinner=False, max_entries=8)
def _moderation_world_run(cfg: mod.ModerationConfig, bins: int, boot: int):
    df = mod.moderation_world(cfg)
    res = mod.moderation_analysis(df["y"].to_numpy(), df["d"].to_numpy(), df["w"].to_numpy(), None, bins=bins,
                                  boot=boot, seed=cfg.seed)
    fix = None
    if cfg.shape == "confounded":
        fix = mod.linear_interaction(df["y"], df["d"], df["w"], df[["z"]], interact_controls=True)[0]
    elif cfg.shape == "simonsohn":
        fix = mod.linear_interaction(df["y"], df["d"], df["w"], d_squared=True)[0]
    return res, fix, df["w"].to_numpy()


def _moderation_chart(res: dict, w: np.ndarray, L, truth=None) -> go.Figure:
    k, lin, b = res["kernel"], res["linear"], res["bins"]
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=w, name=L("mod.chart.support"), yaxis="y2", opacity=0.25, marker_color="#9aa5b1",
                               nbinsx=40))
    fig.add_trace(go.Scatter(x=list(k["w"]) + list(k["w"])[::-1], y=list(k["ci_high"]) + list(k["ci_low"])[::-1],
                             fill="toself", line=dict(width=0), fillcolor="rgba(31,119,180,0.18)",
                             name=L("mod.chart.kernel_band"), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=k["w"], y=k["estimate"], mode="lines", name=L("mod.chart.kernel"),
                             line=dict(color="#1f77b4", width=2)))
    fig.add_trace(go.Scatter(x=lin["w"], y=lin["estimate"], mode="lines", name=L("mod.chart.linear"),
                             line=dict(color="#7f7f7f", dash="dash")))
    fig.add_trace(go.Scatter(x=b["w_median"], y=b["estimate"], mode="markers", name=L("mod.chart.bins"),
                             marker=dict(color="#d62728", size=9),
                             error_y=dict(type="data", symmetric=False, array=b["ci_high"] - b["estimate"],
                                          arrayminus=b["estimate"] - b["ci_low"])))
    if truth is not None:
        fig.add_trace(go.Scatter(x=k["w"], y=truth, mode="lines", name=L("mod.chart.truth"),
                                 line=dict(color="#2ca02c", dash="dot", width=2)))
    fig.update_layout(xaxis_title=L("mod.chart.x"), yaxis_title=L("mod.chart.y"), height=420,
                      yaxis2=dict(overlaying="y", side="right", showgrid=False, showticklabels=False),
                      legend=dict(orientation="h", y=-0.2), margin=dict(t=20))
    return fig


def _moderation_tables(res: dict, L) -> None:
    coef = res["coef"].assign(term=[L(f"mod.term.{t}") if not t.startswith(("X", "DxX")) else t
                                    for t in res["coef"]["term"]])
    st.markdown(f"**{L('mod.linear_title')}**")
    st.dataframe(coef.rename(columns={c: L(f"mod.col.{c}") for c in coef.columns}).round(4), width="stretch",
                 hide_index=True)
    st.markdown(f"**{L('mod.bins_title')}**")
    b = res["bins"] if res["binary"] else res["bins"].drop(columns=["n_treated", "n_control"])
    st.dataframe(b.rename(columns={c: L(f"mod.col.{c}") for c in b.columns}).round(4), width="stretch",
                 hide_index=True)
    wd = res["wald"]
    st.caption(F("mod.wald", stat=wd["statistic"], df=wd["df"], p=wd["p_value"]))
    st.markdown(f"**{L('mod.kernel_title')}**")
    k = res["kernel"] if res["binary"] else res["kernel"].drop(columns=["eff_n_control"])
    st.dataframe(k.rename(columns={c: L(f"mod.col.{c}") for c in k.columns}).round(4), width="stretch",
                 hide_index=True)
    st.caption(F("mod.bandwidth", h=res["bandwidth"]))


def _moderation_section(state: dict, L) -> None:
    """Effect modification: linear interaction, binning and kernel estimators (course lecture 20)."""
    with st.expander(L("mod.title")):
        st.caption(L("mod.intro"))
        c = st.columns(3)
        bins = int(c[0].number_input(L("mod.bins"), 2, 6, 3, 1, key="mod_bins"))
        boot = int(c[1].number_input(L("mod.boot"), 0, 1000, 200, 50, key="mod_boot", help=L("mod.boot_help")))
        m, df = state["mapping"], state["df"]
        y, d = m.get("outcome"), m.get("treatment")
        xs = [x for x in (m.get("covariates") or []) if x in df and pd.api.types.is_numeric_dtype(df[x])
              and df[x].nunique() > 2]
        if y in df and d in df and xs:
            st.markdown(f"**{L('mod.data_title')}**")
            c = st.columns(2)
            w_col = c[0].selectbox(L("mod.moderator"), xs, key="mod_w")
            use_ctrl = c[1].checkbox(L("mod.controls"), False, key="mod_ctrl", help=L("mod.controls_help"))
            others = [x for x in (m.get("covariates") or []) if x != w_col and x in df
                      and pd.api.types.is_numeric_dtype(df[x])] if use_ctrl else []
            sub = df[[y, d, w_col] + others].dropna()
            # The kernel estimator's cross-validation is quadratic in n: above MOD_AUTO_N units
            # (about 15 s) it runs only on request, so a large upload does not block the page.
            if len(sub) <= MOD_AUTO_N or st.toggle(F("mod.run_large", n=len(sub)), key="mod_large"):
                try:
                    with st.spinner(L("mod.running")):
                        res = _moderation_run(sub[y].to_numpy(float), sub[d].to_numpy(float),
                                              sub[w_col].to_numpy(float),
                                              sub[others].to_numpy(float) if others else None, bins, boot, 0)
                    st.plotly_chart(_moderation_chart(res, sub[w_col].to_numpy(float), L), width="stretch")
                    _moderation_tables(res, L)
                except LocalizedError as exc:
                    st.error(error_text(exc))
        st.markdown(f"**{L('mod.world_title')}**")
        c = st.columns(4)
        shape = c[0].selectbox(L("mod.shape"), mod.SHAPES, format_func=lambda s: L(f"mod.shape.{s}"), key="mod_shape")
        cfg = mod.ModerationConfig(
            n=int(c[1].number_input(L("mod.n"), 50, MOD_WORLD_MAX_N, 1000, 50, key="mod_n")),
            shape=shape,
            effect=c[2].number_input(L("mod.effect"), -5.0, 5.0, 1.0, 0.1, key="mod_effect"),
            slope=c[3].number_input(L("mod.slope"), -3.0, 3.0, 0.5, 0.1, key="mod_slope", help=L("mod.slope_help")),
            rho=c[0].number_input(L("mod.rho"), -0.95, 0.95, 0.7, 0.05, key="mod_rho", help=L("mod.rho_help")),
            skewed=c[1].checkbox(L("mod.skewed"), False, key="mod_skewed", help=L("mod.skewed_help")),
            noise=c[2].number_input(L("mod.noise"), 0.1, 10.0, 1.0, 0.1, key="mod_noise"),
            seed=int(c[3].number_input(L("mod.seed"), 0, 10 ** 6, 42, 1, key="mod_seed")))
        st.caption(L(f"mod.shape_note.{shape}"))
        try:
            with st.spinner(L("mod.running")):
                res, fix, w = _moderation_world_run(cfg, bins, boot)
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        st.plotly_chart(_moderation_chart(res, w, L, mod.cme_truth(cfg, res["kernel"]["w"])), width="stretch")
        st.caption(F("mod.truth", structural=mod.structural_interaction(cfg)))
        _moderation_tables(res, L)
        if fix is not None:
            st.markdown(f"**{L(f'mod.fix_title.{shape}')}**")
            fx = fix.assign(term=[L(f"mod.term.{t}") if not t.startswith(("X", "DxX")) else t.replace("X1", "Z")
                                  for t in fix["term"]])
            st.dataframe(fx.rename(columns={c: L(f"mod.col.{c}") for c in fx.columns}).round(4), width="stretch",
                         hide_index=True)
            st.caption(L(f"mod.fix_caption.{shape}"))
        st.caption(L("mod.validation"))
        references_caption("moderation")


@st.cache_data(show_spinner=False, max_entries=8)
def _dx_blocking(n: int, dim: int, reps: int, clustered: bool, seed: int):
    return dx.blocking_study(n=n, dim=dim, reps=reps, clustered=clustered, seed=seed)


@st.cache_data(show_spinner=False, max_entries=8)
def _dx_tuples(n: int, reps: int, main: float, interaction: float, het: float, seed: int):
    return dx.tuple_study(n=n, reps=reps, main=main, interaction=interaction, het=het, seed=seed)


@st.cache_data(show_spinner=False, max_entries=8)
def _dx_compliance(n_pairs: int, reps: int, share: float, gamma: float, seed: int):
    return dx.compliance_study(n_pairs=n_pairs, reps=reps, complier_share=share, gamma=gamma, seed=seed)


def _dx_table(df: pd.DataFrame, L) -> None:
    out = df.copy()
    for col in ("design", "se_type", "contrast"):
        if col in out:
            out[col] = [L(f"dx.{col}.{v}") for v in out[col]]
    st.dataframe(out.rename(columns={c: L(f"dx.col.{c}") for c in out.columns}).round(4), width="stretch",
                 hide_index=True)


def _design_ext_section(L) -> None:
    """Threshold blocking, matched tuples and matched pairs with noncompliance (course lectures 18-19)."""
    with st.expander(L("dx.title")):
        st.caption(L("dx.intro"))
        c = st.columns(3)
        reps = int(c[0].number_input(L("dx.reps"), 20, 5000, 200, 20, key="dx_reps"))
        seed = int(c[1].number_input(L("dx.seed"), 0, 10 ** 6, 0, 1, key="dx_seed"))
        if not c[2].toggle(L("dx.run"), False, key="dx_run"):
            st.caption(L("dx.validation"))
            references_caption("design_extensions")
            return
        try:
            st.markdown(f"**{L('dx.block_title')}**")
            st.caption(L("dx.block_intro"))
            c = st.columns(3)
            n = int(c[0].number_input(L("dx.n"), 12, 600, 120, 6, key="dx_bn"))
            dim = int(c[1].number_input(L("dx.dim"), 1, 5, 2, 1, key="dx_dim"))
            clustered = c[2].checkbox(L("dx.clustered"), True, key="dx_clu", help=L("dx.clustered_help"))
            with st.spinner(L("dx.running")):
                _dx_table(_dx_blocking(n - n % 2, dim, reps, clustered, seed), L)
            st.caption(L("dx.block_caption"))
            st.markdown(f"**{L('dx.tuple_title')}**")
            st.caption(L("dx.tuple_intro"))
            c = st.columns(4)
            nt = int(c[0].number_input(L("dx.n"), 32, 4000, 400, 8, key="dx_tn"))
            main = c[1].number_input(L("dx.main"), -3.0, 3.0, 0.3, 0.1, key="dx_main")
            inter = c[2].number_input(L("dx.interaction"), -3.0, 3.0, 0.2, 0.1, key="dx_inter")
            het = c[3].number_input(L("dx.het"), -3.0, 3.0, 0.5, 0.1, key="dx_het", help=L("dx.het_help"))
            with st.spinner(L("dx.running")):
                _dx_table(_dx_tuples(nt - nt % 8, reps, main, inter, het, seed), L)
            st.caption(L("dx.tuple_caption"))
            st.markdown(f"**{L('dx.comp_title')}**")
            st.caption(L("dx.comp_intro"))
            c = st.columns(3)
            npairs = int(c[0].number_input(L("dx.pairs"), 10, 5000, 200, 10, key="dx_cp"))
            share = c[1].number_input(L("dx.share"), 0.05, 1.0, 0.6, 0.05, key="dx_share")
            gamma = c[2].number_input(L("dx.gamma"), -3.0, 3.0, 1.5, 0.1, key="dx_gamma", help=L("dx.gamma_help"))
            with st.spinner(L("dx.running")):
                _dx_table(_dx_compliance(npairs, reps, share, gamma, seed), L)
            st.caption(L("dx.comp_caption"))
        except LocalizedError as exc:
            st.error(error_text(exc))
        st.caption(L("dx.validation"))
        references_caption("design_extensions")


@st.cache_data(show_spinner=False, max_entries=8)
def _contagion_example(cfg: ctg.ContagionConfig, zeta_max: float):
    zetas = tuple(round(zeta_max * k / 4, 4) for k in range(5))
    return ctg.contagion_truth(cfg), *ctg.contagion_estimates(ctg.contagion_data(cfg), zetas)


def _contagion_section(L) -> None:
    """Contagion in a placebo-controlled experiment (course lecture 21)."""
    with st.expander(L("cont.title")):
        st.caption(L("cont.intro"))
        c = st.columns(4)
        cfg = ctg.ContagionConfig(
            households=int(c[0].number_input(L("cont.households"), 100, 100000, 3000, 100, key="cont_n")),
            answer_rate=c[1].number_input(L("cont.answer_rate"), 0.05, 0.95, 0.3, 0.05, key="cont_ans"),
            answerer_gap=c[2].number_input(L("cont.answerer_gap"), -0.4, 0.4, 0.15, 0.05, key="cont_gap",
                                           help=L("cont.answerer_gap_help")),
            direct=c[3].number_input(L("cont.direct"), -0.5, 0.5, 0.10, 0.01, key="cont_direct"),
            contagion=c[0].number_input(L("cont.contagion"), 0.0, 1.0, 0.6, 0.05, key="cont_c",
                                        help=L("cont.contagion_help")),
            other_path=c[1].number_input(L("cont.other_path"), -0.2, 0.2, 0.0, 0.01, key="cont_zeta",
                                         help=L("cont.other_path_help")),
            household_corr=c[2].number_input(L("cont.corr"), -0.9, 0.9, 0.5, 0.1, key="cont_corr"),
            seed=int(c[3].number_input(L("cont.seed"), 0, 10 ** 6, 42, 1, key="cont_seed")))
        zeta_max = c[0].number_input(L("cont.zeta_max"), 0.0, 0.5, 0.05, 0.01, key="cont_zmax",
                                     help=L("cont.zeta_max_help"))
        try:
            with st.spinner(L("cont.running")):
                truth, est, sens = _contagion_example(cfg, zeta_max)
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        e = est.assign(quantity=[L(f"cont.quantity.{q}") for q in est["quantity"]])
        st.dataframe(e.rename(columns={k: L(f"cont.col.{k}") for k in e.columns}).round(4), width="stretch",
                     hide_index=True)
        st.caption(F("cont.truth", t=truth["T"], s=truth["S"], delta=truth["delta"], zeta=truth["zeta"]))
        st.markdown(f"**{L('cont.sens_title')}**")
        st.dataframe(sens.rename(columns={k: L(f"cont.col.{k}") for k in sens.columns}).round(4), width="stretch",
                     hide_index=True)
        st.caption(L("cont.sens_caption"))
        st.caption(L("cont.validation"))
        references_caption("contagion")


@st.cache_data(show_spinner=False, max_entries=8)
def _attrition_example(cfg: attr.AttritionConfig, permutations: int):
    df = attr.attrition_world(cfg)
    summary, tests = attr.attrition_tests(df["d"], df["y0"], df["r"], permutations=permutations, seed=cfg.seed)
    return attr.attrition_truth(cfg), summary, tests, attr.respondent_estimate(df["d"], df["y1"], df["r"])


@st.cache_data(show_spinner=False, max_entries=8)
def _dsamp_example(cfg: dsamp.DoubleSamplingConfig):
    y, d, r, fol, s, tau = dsamp.double_sampling_world(cfg)
    return dsamp.double_sampling_bounds(y, d, r, fol, s, cfg.followup_share, 0.0, 1.0, seed=cfg.seed), tau


@st.cache_data(show_spinner=False, max_entries=4)
def _dsamp_study(cfg: dsamp.DoubleSamplingConfig):
    return dsamp.double_sampling_study(cfg, reps=100, draws=60)


def _dsamp_section(L) -> None:
    """Double sampling of attriters with worst-case bounds (Coppock et al. 2017), course lecture 23."""
    with st.expander(L("dsamp.title")):
        st.caption(L("dsamp.intro"))
        c = st.columns(4)
        cfg = dsamp.DoubleSamplingConfig(
            n=int(c[0].number_input(L("dsamp.n"), 100, 100_000, 1000, 100, key="dsamp_n")),
            effect=c[1].number_input(L("dsamp.effect"), -0.5, 0.5, 0.1, 0.05, key="dsamp_effect"),
            attrition_if_0=c[2].number_input(L("dsamp.attr0"), 0.0, 0.9, 0.15, 0.05, key="dsamp_a0"),
            attrition_if_1=c[3].number_input(L("dsamp.attr1"), 0.0, 0.9, 0.35, 0.05, key="dsamp_a1"),
            treated_attrition_shift=c[0].number_input(L("dsamp.shift"), -0.5, 0.5, -0.2, 0.05, key="dsamp_shift"),
            followup_share=c[1].number_input(L("dsamp.share"), 0.0, 1.0, 0.3, 0.05, key="dsamp_f"),
            followup_response=c[2].number_input(L("dsamp.response"), 0.0, 1.0, 0.8, 0.05, key="dsamp_s"),
            seed=int(c[3].number_input(L("dsamp.seed"), 0, 10 ** 6, 42, 1, key="dsamp_seed")))
        try:
            with st.spinner(L("dsamp.running")):
                r, tau = _dsamp_example(cfg)
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        t = r.table.assign(design=[L(f"dsamp.design.{v}") for v in r.table["design"]])
        st.dataframe(t.rename(columns={k: L(f"dsamp.col.{k}") for k in t.columns}).round(4), width="stretch",
                     hide_index=True)
        st.caption(F("dsamp.caption", tau=tau, cc=r.complete_case, missing=r.missing_share, unknown=r.unknown_share))
        if st.toggle(L("dsamp.run_study"), key="dsamp_run"):
            with st.spinner(L("dsamp.running")):
                sim = _dsamp_study(cfg)
            s = sim.assign(design=[L(f"dsamp.design.{v}") for v in sim["design"]])
            st.dataframe(s.rename(columns={k: L(f"dsamp.col.{k}") for k in s.columns}).round(4), width="stretch",
                         hide_index=True)
            st.caption(L("dsamp.study_caption"))
        st.caption(L("dsamp.validation"))
        references_caption("double_sampling")


@st.cache_data(show_spinner=False, max_entries=8)
def _ivx_example(cfg: ivx.ExclusionWorldConfig, delta: float):
    y, d, z, g, beta = ivx.exclusion_world(cfg)
    return ivx.exclusion_test(y, d, z, g, delta), beta


@st.cache_data(show_spinner=False, max_entries=4)
def _ivx_study(cfg: ivx.ExclusionWorldConfig, delta: float):
    return ivx.exclusion_study(cfg, reps=200, delta=delta)


def _ivx_section(L) -> None:
    """Placebo test of exclusion where the first stage is zero (van Kippersluis & Rietveld 2018), lecture 10."""
    with st.expander(L("ivx.title")):
        st.caption(L("ivx.intro"))
        c = st.columns(4)
        cfg = ivx.ExclusionWorldConfig(
            n=int(c[0].number_input(L("ivx.n"), 200, 100_000, 2000, 100, key="ivx_n")),
            zero_share=c[1].number_input(L("ivx.zero_share"), 0.05, 0.95, 0.3, 0.05, key="ivx_zs"),
            first_stage=c[2].number_input(L("ivx.first_stage"), 0.1, 2.0, 0.5, 0.1, key="ivx_pi"),
            effect=c[3].number_input(L("ivx.effect"), -3.0, 3.0, 1.0, 0.1, key="ivx_beta"),
            direct=c[0].number_input(L("ivx.direct"), -1.0, 1.0, 0.2, 0.05, key="ivx_gamma"),
            direct_gap=c[1].number_input(L("ivx.direct_gap"), -1.0, 1.0, 0.0, 0.05, key="ivx_gap"),
            zero_group_first_stage=c[2].number_input(L("ivx.zero_fs"), -1.0, 1.0, 0.0, 0.05, key="ivx_leak"),
            seed=int(c[3].number_input(L("ivx.seed"), 0, 10 ** 6, 42, 1, key="ivx_seed")))
        delta = c[0].number_input(L("ivx.delta"), 0.0, 2.0, 0.3, 0.05, key="ivx_delta")
        try:
            with st.spinner(L("ivx.running")):
                r, beta = _ivx_example(cfg, delta)
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        t = r.table.assign(estimator=[L(f"ivx.estimator.{v}") for v in r.table["estimator"]])
        st.dataframe(t.rename(columns={k: L(f"ivx.col.{k}") for k in t.columns}).round(4), width="stretch",
                     hide_index=True)
        st.caption(F("ivx.caption", gamma=r.gamma, gamma_se=r.gamma_se, p=r.gamma_p, fs0=r.fs_zero, p0=r.fs_zero_p,
                     fs=r.fs, f=r.fs_f, n0=r.n_zero, n1=r.n_main, beta=beta))
        if st.toggle(L("ivx.run_study"), key="ivx_run"):
            with st.spinner(L("ivx.running")):
                s = _ivx_study(cfg, delta)
            st.caption(F("ivx.study_caption", **s))
        st.caption(L("ivx.validation"))
        references_caption("iv_exclusion")


@st.cache_data(show_spinner=False, max_entries=8)
def _mdes_example(cfg: mdes.MediationDesignConfig):
    return mdes.run_designs(cfg)


@st.cache_data(show_spinner=False, max_entries=4)
def _mdes_study(cfg: mdes.MediationDesignConfig):
    return mdes.design_study(cfg, reps=200)


def _mdes_labels(t: pd.DataFrame, L) -> pd.DataFrame:
    t = t.assign(design=[L(f"mdes.design.{v}") for v in t["design"]], target=[L(f"mdes.target.{v}") for v in t["target"]])
    return t.rename(columns={k: L(f"mdes.col.{k}") for k in t.columns}).round(4)


def _mdes_section(L) -> None:
    """Parallel and crossover designs for mediation (Imai, Tingley & Yamamoto 2013), course lecture 20."""
    with st.expander(L("mdes.title")):
        st.caption(L("mdes.intro"))
        c = st.columns(4)
        cfg = mdes.MediationDesignConfig(
            n=int(c[0].number_input(L("mdes.n"), 200, 100_000, 2000, 100, key="mdes_n")),
            complier_share=c[1].number_input(L("mdes.compliers"), 0.0, 1.0, 0.4, 0.05, key="mdes_c"),
            always_share=c[2].number_input(L("mdes.always"), 0.0, 1.0, 0.2, 0.05, key="mdes_a"),
            defier_share=c[3].number_input(L("mdes.defiers"), 0.0, 1.0, 0.0, 0.05, key="mdes_d"),
            effect_t=c[0].number_input(L("mdes.effect_t"), -3.0, 3.0, 0.5, 0.1, key="mdes_bt"),
            effect_m=c[1].number_input(L("mdes.effect_m"), -3.0, 3.0, 1.0, 0.1, key="mdes_bm"),
            complier_extra=c[2].number_input(L("mdes.complier_extra"), -3.0, 3.0, 0.0, 0.1, key="mdes_h"),
            interaction=c[3].number_input(L("mdes.interaction"), -3.0, 3.0, 0.0, 0.1, key="mdes_btm"),
            carryover=c[0].number_input(L("mdes.carryover"), -3.0, 3.0, 0.0, 0.1, key="mdes_carry"),
            seed=int(c[1].number_input(L("mdes.seed"), 0, 10 ** 6, 42, 1, key="mdes_seed")))
        try:
            with st.spinner(L("mdes.running")):
                r = _mdes_example(cfg)
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        st.dataframe(_mdes_labels(r.table, L), width="stretch", hide_index=True)
        a1, a0 = mdes.true_acme(cfg)
        st.caption(F("mdes.caption", total=r.total_effect, acme1=a1, acme0=a0))
        if st.toggle(L("mdes.run_study"), key="mdes_run"):
            with st.spinner(L("mdes.running")):
                s = _mdes_study(cfg)
            st.dataframe(_mdes_labels(s, L), width="stretch", hide_index=True)
            st.caption(L("mdes.study_caption"))
        st.caption(L("mdes.validation"))
        references_caption("mediation_designs")


@st.cache_data(show_spinner=False, max_entries=8)
def _iot_example(cfg: iot.MediatorWorldConfig):
    return iot.experiments(cfg), iot.truth(cfg)


@st.cache_data(show_spinner=False, max_entries=4)
def _iot_study(cfg: iot.MediatorWorldConfig):
    return iot.study(cfg, reps=300)


def _iot_section(L) -> None:
    """The intermediate outcome test: gamma-hat = 0 does not rule out a mechanism (course lectures 20, 24)."""
    with st.expander(L("iot.title")):
        st.caption(L("iot.intro"))
        c = st.columns(4)
        cfg = iot.MediatorWorldConfig(
            n=int(c[0].number_input(L("iot.n"), 20, 200_000, 2000, 100, key="iot_n")),
            pi_up=c[1].number_input(L("iot.pi_up"), 0.0, 1.0, 0.3, 0.05, key="iot_up"),
            pi_down=c[2].number_input(L("iot.pi_down"), 0.0, 1.0, 0.3, 0.05, key="iot_down"),
            pi_always=c[3].number_input(L("iot.pi_always"), 0.0, 1.0, 0.2, 0.05, key="iot_always"),
            kappa_up=c[0].number_input(L("iot.kappa_up"), -5.0, 5.0, 1.0, 0.1, key="iot_ku"),
            kappa_down=c[1].number_input(L("iot.kappa_down"), -5.0, 5.0, -1.0, 0.1, key="iot_kd"),
            kappa_other=c[2].number_input(L("iot.kappa_other"), -5.0, 5.0, 0.0, 0.1, key="iot_ko"),
            theta=c[3].number_input(L("iot.theta"), -5.0, 5.0, 0.5, 0.1, key="iot_theta"),
            seed=int(c[0].number_input(L("iot.seed"), 0, 10 ** 6, 42, 1, key="iot_seed")))
        try:
            e, tr = _iot_example(cfg)
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        table = pd.DataFrame({
            L("iot.col.quantity"): [L(f"iot.q.{k}") for k in ("gamma", "beta", "product", "total")],
            L("iot.col.estimate"): [e["gamma"], e["beta"], e["product"], e["total"]],
            L("iot.col.se"): [e["gamma_se"], e["beta_se"], e["product_se"], e["total_se"]],
            L("iot.col.truth"): [tr["gamma"], tr["beta"], tr["product"], cfg.theta + tr["acme"]]})
        st.dataframe(table.round(4), width="stretch", hide_index=True)
        st.caption(F("iot.caption", p=e["gamma_p"], acme=tr["acme"], product=tr["product"]))
        if st.toggle(L("iot.run_study"), key="iot_run"):
            with st.spinner(L("iot.running")):
                s = _iot_study(cfg)
            s = s.assign(scenario=[L(f"iot.scenario.{v}") for v in s["scenario"]])
            st.dataframe(s.rename(columns={k: L(f"iot.col.{k}") for k in s.columns}).round(3), width="stretch",
                         hide_index=True)
            st.caption(L("iot.study_caption"))
        st.caption(L("iot.validation"))
        references_caption("intermediate_outcome")


@st.cache_data(show_spinner=False, max_entries=8)
def _heck_example(cfg: heck.SelectionWorldConfig):
    y, d, x, w, r, b = heck.selection_world(cfg)
    return heck.selection_estimates(y, d, x, w, r, seed=cfg.seed), b


@st.cache_data(show_spinner=False, max_entries=4)
def _heck_study(cfg: heck.SelectionWorldConfig):
    return heck.selection_study(cfg, reps=60, draws=50)


def _heck_section(L) -> None:
    """Selection models for missing outcomes (Heckman 1979; Das, Newey & Vella 2003), course lecture 23."""
    with st.expander(L("heck.title")):
        st.caption(L("heck.intro"))
        c = st.columns(4)
        cfg = heck.SelectionWorldConfig(
            n=int(c[0].number_input(L("heck.n"), 200, 50_000, 2000, 100, key="heck_n")),
            effect=c[1].number_input(L("heck.effect"), -3.0, 3.0, 1.0, 0.1, key="heck_b"),
            rho=c[2].number_input(L("heck.rho"), -0.95, 0.95, 0.6, 0.05, key="heck_rho"),
            exclusion=c[3].number_input(L("heck.exclusion"), 0.0, 3.0, 1.0, 0.1, key="heck_w"),
            response_shift=c[0].number_input(L("heck.shift"), -2.0, 2.0, 0.5, 0.1, key="heck_shift"),
            errors=c[1].selectbox(L("heck.errors"), ("normal", "skewed"), format_func=lambda v: L(f"heck.errors.{v}"),
                                  key="heck_err"),
            seed=int(c[2].number_input(L("heck.seed"), 0, 10 ** 6, 42, 1, key="heck_seed")))
        try:
            with st.spinner(L("heck.running")):
                r, b = _heck_example(cfg)
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        t = r.table.assign(estimator=[L(f"heck.est.{v}") for v in r.table["estimator"]])
        st.dataframe(t.rename(columns={k: L(f"heck.col.{k}") for k in t.columns}).round(4), width="stretch",
                     hide_index=True)
        st.caption(F("heck.caption", b=b, rate=r.response_rate, draws=r.draws_used))
        if st.toggle(L("heck.run_study"), key="heck_run"):
            with st.spinner(L("heck.running")):
                s = _heck_study(cfg)
            s = s.assign(estimator=[L(f"heck.est.{v}") for v in s["estimator"]])
            st.dataframe(s.rename(columns={k: L(f"heck.col.{k}") for k in s.columns}).round(4), width="stretch",
                         hide_index=True)
            st.caption(L("heck.study_caption"))
        st.caption(L("heck.validation") + " " + L("heck.validation_note"))
        references_caption("selection_model")


@st.cache_data(show_spinner=False, max_entries=8)
def _samp_example(cfg: samp.PopulationConfig, h: int):
    y, codes = samp.population(cfg)
    rng = np.random.default_rng(cfg.seed + 7)
    s = rng.choice(cfg.clusters, h, replace=False)
    keep = np.isin(codes, s)
    res = samp.analyse_sample(y[keep], codes[keep], cfg.clusters, len(y), seed=cfg.seed)
    exact = samp.exact_variances(y.reshape(cfg.clusters, cfg.mean_size), h) if not cfg.unequal else None
    return res, float(y.mean()), exact


@st.cache_data(show_spinner=False, max_entries=4)
def _samp_study(cfg: samp.PopulationConfig, h: int):
    return samp.sampling_study(cfg, h, reps=200, draws=199)


def _samp_section(L) -> None:
    """Design-based inference under simple random and cluster sampling, course lectures 3 and 4."""
    with st.expander(L("samp.title")):
        st.caption(L("samp.intro"))
        toy = samp.enumerate_cluster_samples(samp.TOY, 2)
        st.markdown(f"**{L('samp.toy_title')}**")
        st.dataframe(pd.DataFrame({L("samp.col.sample"): ["{1,1} + {3,4}", "{1,1} + {10,20,30}", "{3,4} + {10,20,30}"],
                                   L("samp.col.ratio"): toy["ratio_values"], L("samp.col.ht"): toy["ht_values"]}).round(4),
                     width="stretch", hide_index=True)
        st.caption(F("samp.toy_caption", mu=toy["mu"], ratio=toy["ratio_mean"], ht=toy["ht_mean"],
                     vr=toy["ratio_var"], vh=toy["ht_var"]))
        st.markdown(f"**{L('samp.pop_title')}**")
        c = st.columns(4)
        cfg = samp.PopulationConfig(
            clusters=int(c[0].number_input(L("samp.clusters"), 10, 2000, 200, 10, key="samp_t")),
            mean_size=int(c[1].number_input(L("samp.size"), 2, 200, 20, 1, key="samp_m")),
            rho=c[2].number_input(L("samp.rho"), 0.0, 0.9, 0.2, 0.05, key="samp_rho"),
            unequal=c[3].toggle(L("samp.unequal"), False, key="samp_uneq"),
            size_mean_link=c[0].number_input(L("samp.link"), 0.0, 1.0, 0.0, 0.1, key="samp_link"),
            skewed=c[1].toggle(L("samp.skewed"), True, key="samp_skew"),
            seed=int(c[2].number_input(L("samp.seed"), 0, 10 ** 6, 42, 1, key="samp_seed")))
        h = int(c[3].number_input(L("samp.h"), 3, 1999, 10, 1, key="samp_h"))
        try:
            with st.spinner(L("samp.running")):
                res, mu, exact = _samp_example(cfg, h)
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        t = res.table.assign(method=[L(f"samp.method.{v}") for v in res.table["method"]])
        st.dataframe(t.rename(columns={k: L(f"samp.col.{k}") for k in t.columns}).round(4), width="stretch",
                     hide_index=True)
        st.caption(F("samp.sample_caption", mu=mu, h=res.clusters, ht=res.ht, ht_se=res.ht_se))
        if exact is not None:
            st.caption(F("samp.exact_caption", **{k: exact[k] for k in ("v_srs", "v_srswr", "v_cluster", "ratio", "rho", "deff")}))
        cc = st.columns(2)
        cost_c = cc[0].number_input(L("samp.cost_cluster"), 0.1, 1000.0, 10.0, 1.0, key="samp_cc")
        rho_a = exact["rho"] if exact is not None else cfg.rho
        alloc = samp.allocation_table(max(0.0, min(rho_a, 0.99)), cost_cluster=cost_c)
        cc[1].metric(L("samp.kish"), f"{samp.kish_optimal_size(rho_a, cost_c, 1.0):.1f}")
        st.dataframe(alloc.rename(columns={k: L(f"samp.col.{k}") for k in alloc.columns}).round(5), width="stretch",
                     hide_index=True)
        st.caption(F("samp.alloc_caption", rho=rho_a, cost=cost_c))
        if st.toggle(L("samp.run_study"), key="samp_run"):
            with st.spinner(L("samp.running")):
                s = _samp_study(cfg, h)
            s2 = s.assign(method=[L(f"samp.method.{v}") for v in s["method"]])
            st.dataframe(s2.rename(columns={k: L(f"samp.col.{k}") for k in s2.columns}).round(4), width="stretch",
                         hide_index=True)
            st.caption(F("samp.study_caption", **s.attrs))
        st.caption(L("samp.validation"))
        references_caption("sampling_design")


@st.cache_data(show_spinner=False, max_entries=8)
def _sbw_example(cfg: sbw.BalanceWorldConfig, small: float, large: float):
    y, d, x, tau = sbw.balance_world(cfg)
    return sbw.balancing_estimates(y, d, x, small, large, seed=cfg.seed), tau


@st.cache_data(show_spinner=False, max_entries=4)
def _sbw_study(cfg: sbw.BalanceWorldConfig, small: float, large: float):
    return sbw.balance_study(cfg, reps=40, draws=50, delta_small=small, delta_large=large)


def _sbw_section(L) -> None:
    """Stable balancing weights (Zubizarreta 2015) against IPW and entropy balancing, course lecture 7."""
    with st.expander(L("sbw.title")):
        st.caption(L("sbw.intro"))
        c = st.columns(4)
        cfg = sbw.BalanceWorldConfig(
            n=int(c[0].number_input(L("sbw.n"), 200, 20_000, 1000, 100, key="sbw_n")),
            selection=c[1].number_input(L("sbw.selection"), 0.0, 3.0, 0.6, 0.1, key="sbw_sel"),
            nonlinearity=c[2].number_input(L("sbw.nonlinearity"), 0.0, 2.0, 0.0, 0.1, key="sbw_nl"),
            effect=c[3].number_input(L("sbw.effect"), -3.0, 3.0, 1.0, 0.1, key="sbw_tau"),
            seed=int(c[0].number_input(L("sbw.seed"), 0, 10 ** 6, 42, 1, key="sbw_seed")))
        small = c[1].number_input(L("sbw.delta_small"), 0.0, 0.5, 0.02, 0.01, key="sbw_ds")
        large = c[2].number_input(L("sbw.delta_large"), 0.0, 1.0, 0.1, 0.01, key="sbw_dl")
        try:
            with st.spinner(L("sbw.running")):
                r, tau = _sbw_example(cfg, small, max(small, large))
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        t = r.table.assign(method=[L(f"sbw.method.{v}") for v in r.table["method"]])
        st.dataframe(t.rename(columns={k: L(f"sbw.col.{k}") for k in t.columns}).round(4), width="stretch",
                     hide_index=True)
        st.caption(F("sbw.caption", tau=tau, naive=r.naive, n0=r.n_control))
        if st.toggle(L("sbw.run_study"), key="sbw_run"):
            with st.spinner(L("sbw.running")):
                s = _sbw_study(cfg, small, max(small, large))
            s = s.assign(method=[L(f"sbw.method.{v}") for v in s["method"]])
            st.dataframe(s.rename(columns={k: L(f"sbw.col.{k}") for k in s.columns}).round(4), width="stretch",
                         hide_index=True)
            st.caption(L("sbw.study_caption"))
        st.caption(L("sbw.validation"))
        references_caption("stable_balancing")


@st.cache_data(show_spinner=False, max_entries=8)
def _omni_example(cfg: omni.OmnibusWorldConfig):
    y, d, eff = omni.omnibus_world(cfg)
    return omni.omnibus(y, d), eff


@st.cache_data(show_spinner=False, max_entries=4)
def _omni_study(cfg: omni.OmnibusWorldConfig):
    return omni.omnibus_study(cfg, reps=300)


def _omni_section(L) -> None:
    """The classical omnibus test is non-directional (Hotelling 1931; SUR), course lecture 22."""
    with st.expander(L("omni.title")):
        st.caption(L("omni.intro"))
        c = st.columns(4)
        cfg = omni.OmnibusWorldConfig(
            n=int(c[0].number_input(L("omni.n"), 40, 20_000, 400, 20, key="omni_n")),
            outcomes=int(c[1].number_input(L("omni.outcomes"), 2, 20, 4, 1, key="omni_k")),
            rho=c[2].number_input(L("omni.rho"), 0.0, 0.95, 0.5, 0.05, key="omni_rho"),
            size=c[3].number_input(L("omni.size"), 0.0, 1.0, 0.15, 0.01, key="omni_size"),
            pattern=c[0].selectbox(L("omni.pattern"), ("mixed", "same", "single", "null"),
                                   format_func=lambda v: L(f"omni.pattern.{v}"), key="omni_pat"),
            seed=int(c[1].number_input(L("omni.seed"), 0, 10 ** 6, 42, 1, key="omni_seed")))
        try:
            r, eff = _omni_example(cfg)
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        e = r.effects.assign(true_effect=eff)
        st.dataframe(e.rename(columns={k: L(f"omni.col.{k}") for k in e.columns}).round(4), width="stretch",
                     hide_index=True)
        t = r.tests.assign(test=[L(f"omni.test.{v}") for v in r.tests["test"]])
        st.dataframe(t.rename(columns={k: L(f"omni.col.{k}") for k in t.columns}).round(4), width="stretch",
                     hide_index=True)
        st.caption(F("omni.caption", sum_t2=r.sum_t2, index=r.index_effect))
        if st.toggle(L("omni.run_study"), key="omni_run"):
            with st.spinner(L("omni.running")):
                s = _omni_study(cfg)
            s2 = s.assign(test=[L(f"omni.test.{v}") for v in s["test"]])
            st.dataframe(s2.rename(columns={k: L(f"omni.col.{k}") for k in s2.columns}).round(4), width="stretch",
                         hide_index=True)
            st.caption(F("omni.study_caption", index=s.attrs["index_effect"]))
        st.caption(L("omni.validation"))
        references_caption("omnibus")


def _attrition_section(L) -> None:
    """Testing attrition bias with a baseline outcome (course lecture 23)."""
    with st.expander(L("attr.title")):
        st.caption(L("attr.intro"))
        preset = st.selectbox(L("attr.preset"), list(attr.PRESETS), format_func=lambda s: L(f"attr.preset.{s}"),
                              key="attr_preset")
        p = attr.PRESETS[preset]
        c = st.columns(4)
        cfg = attr.AttritionConfig(
            n=int(c[0].number_input(L("attr.n"), 100, 50000, 2000, 100, key=f"attr_n")),
            rate_control=c[1].number_input(L("attr.rate_control"), 0.05, 0.99, p["rate_control"], 0.05,
                                           key=f"attr_r0_{preset}"),
            rate_treated=c[2].number_input(L("attr.rate_treated"), 0.05, 0.99, p["rate_treated"], 0.05,
                                           key=f"attr_r1_{preset}"),
            sel_control=c[3].number_input(L("attr.sel_control"), -3.0, 3.0, p["sel_control"], 0.1,
                                          key=f"attr_s0_{preset}", help=L("attr.sel_help")),
            sel_treated=c[0].number_input(L("attr.sel_treated"), -3.0, 3.0, p["sel_treated"], 0.1,
                                          key=f"attr_s1_{preset}", help=L("attr.sel_help")),
            effect=c[1].number_input(L("attr.effect"), -3.0, 3.0, 0.3, 0.1, key="attr_effect"),
            heterogeneity=c[2].number_input(L("attr.heterogeneity"), -3.0, 3.0, 0.3, 0.1, key="attr_het",
                                            help=L("attr.heterogeneity_help")),
            seed=int(c[3].number_input(L("attr.seed"), 0, 10 ** 6, 42, 1, key="attr_seed")))
        perms = int(c[0].number_input(L("attr.permutations"), 99, 4999, 499, 100, key="attr_perm"))
        try:
            with st.spinner(L("attr.running")):
                truth, summary, tests, est = _attrition_example(cfg, perms)
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        st.markdown(f"**{L('attr.cells_title')}**")
        st.dataframe(summary.rename(columns={k: L(f"attr.col.{k}") for k in summary.columns}).round(4),
                     width="stretch", hide_index=True)
        st.markdown(f"**{L('attr.tests_title')}**")
        t = tests.assign(test=[L(f"attr.test.{k}") for k in tests["test"]])
        st.dataframe(t.rename(columns={k: L(f"attr.col.{k}") for k in t.columns}).round(4), width="stretch",
                     hide_index=True)
        st.caption(F("attr.estimate", est=est["estimate"], lo=est["ci_low"], hi=est["ci_high"],
                     ate_r=truth["ate_r"], ate=truth["ate"]))
        st.caption(L(f"attr.preset_note.{preset}"))
        st.caption(L("attr.validation"))
        references_caption("attrition")


@st.cache_data(show_spinner=False, max_entries=8)
def _admin_example(cfg: adm.AdminConfig, rho_max: float):
    pop, rec = adm.admin_world(cfg)
    rhos = tuple(round(rho_max * k / 10, 4) for k in range(11))
    naive, table = adm.admin_estimates(rec, rhos)
    return adm.admin_truth(cfg), adm.rho_from_benchmark(pop), naive, table, len(rec)


def _admin_section(L) -> None:
    """Selection into administrative data (course lecture 23)."""
    with st.expander(L("admin.title")):
        st.caption(L("admin.intro"))
        c = st.columns(4)
        cfg = adm.AdminConfig(
            encounters=int(c[0].number_input(L("admin.encounters"), 1000, 1_000_000, 100_000, 10_000,
                                             key="admin_n")),
            minority_share=c[1].number_input(L("admin.minority_share"), 0.05, 0.95, 0.4, 0.05, key="admin_pi"),
            stop_rate=c[2].number_input(L("admin.stop_rate"), 0.01, 0.9, 0.2, 0.01, key="admin_s0"),
            racial_stop_rate=c[3].number_input(L("admin.racial_stop_rate"), 0.0, 0.9, 0.1, 0.01, key="admin_sr",
                                               help=L("admin.racial_stop_rate_help")),
            force_as_white=c[0].number_input(L("admin.force_as_white"), 0.01, 0.99, 0.30, 0.01, key="admin_f0"),
            force_as_minority=c[1].number_input(L("admin.force_as_minority"), 0.01, 0.99, 0.36, 0.01,
                                                key="admin_f1"),
            force_racial=c[2].number_input(L("admin.force_racial"), 0.01, 0.99, 0.12, 0.01, key="admin_fr",
                                           help=L("admin.force_racial_help")),
            seed=int(c[3].number_input(L("admin.seed"), 0, 10 ** 6, 42, 1, key="admin_seed")))
        rho_max = c[0].number_input(L("admin.rho_max"), 0.05, 0.95, 0.5, 0.05, key="admin_rmax")
        try:
            with st.spinner(L("admin.running")):
                truth, rho_b, naive, table, n_rec = _admin_example(cfg, rho_max)
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        st.caption(F("admin.naive", n=n_rec, m1=naive["m1"], m0=naive["m0"], est=naive["estimate"],
                     lo=naive["ci_low"], hi=naive["ci_high"]))
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=list(table["rho"]) + list(table["rho"])[::-1],
                                 y=list(table["ate_high"]) + list(table["ate_low"])[::-1], fill="toself",
                                 line=dict(width=0), fillcolor="rgba(214,39,40,0.15)", name=L("admin.chart.ate")))
        fig.add_trace(go.Scatter(x=table["rho"], y=table["att"], mode="lines+markers", name=L("admin.chart.att"),
                                 line=dict(color="#1f77b4")))
        fig.add_hline(y=naive["estimate"], line_dash="dash", line_color="#7f7f7f",
                      annotation_text=L("admin.chart.naive"))
        fig.add_vline(x=truth["rho"], line_dash="dot", line_color="#2ca02c", annotation_text=L("admin.chart.rho"))
        fig.update_layout(xaxis_title=L("admin.chart.x"), yaxis_title=L("admin.chart.y"), height=380,
                          legend=dict(orientation="h", y=-0.25), margin=dict(t=20))
        st.plotly_chart(fig, width="stretch")
        st.dataframe(table.rename(columns={k: L(f"admin.col.{k}") for k in table.columns}).round(4),
                     width="stretch", hide_index=True)
        st.caption(F("admin.truth", rho=truth["rho"], rho_b=rho_b, att=truth["att"], atc=truth["atc"],
                     ate=truth["ate"]))
        st.caption(L("admin.validation"))
        references_caption("admin_records")


@st.cache_data(show_spinner=False, max_entries=8)
def _imarg_example(cfg: imarg.MarginWorldConfig):
    y, d, x, tau = imarg.margin_world(cfg)
    return imarg.margin_bounds(y, d, x, seed=cfg.seed), tau


@st.cache_data(show_spinner=False, max_entries=4)
def _imarg_study(cfg: imarg.MarginWorldConfig):
    return imarg.margin_study(cfg, reps=100, draws=60)


def _imarg_section(L) -> None:
    """Extensive and intensive margins, Lee bounds with and without covariates (course lecture 11)."""
    with st.expander(L("imarg.title")):
        st.caption(L("imarg.intro"))
        c = st.columns(4)
        cfg = imarg.MarginWorldConfig(
            n=int(c[0].number_input(L("imarg.n"), 200, 50_000, 2000, 100, key="imarg_n")),
            scenario=c[1].selectbox(L("imarg.scenario"), imarg.SCENARIOS, key="imarg_scenario",
                                    format_func=lambda v: L(f"imarg.scenario.{v}")),
            intensive_effect=c[2].number_input(L("imarg.intensive"), -2.0, 2.0, 0.5, 0.1, key="imarg_int"),
            extensive_effect=c[3].number_input(L("imarg.extensive"), 0.0, 0.45, 0.15, 0.05, key="imarg_ext"),
            switcher_shift=c[0].number_input(L("imarg.switcher"), -3.0, 3.0, 1.0, 0.25, key="imarg_sw",
                                             help=L("imarg.switcher_help")),
            seed=int(c[1].number_input(L("imarg.seed"), 0, 10 ** 6, 42, 1, key="imarg_seed")))
        try:
            with st.spinner(L("imarg.running")):
                r, tau = _imarg_example(cfg)
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        m = st.columns(4)
        m[0].metric(L("imarg.p1"), f"{r.p1:.3f}")
        m[1].metric(L("imarg.p0"), f"{r.p0:.3f}")
        m[2].metric(L("imarg.ate"), f"{r.ate:.4f}")
        m[3].metric(L("imarg.naive"), f"{r.naive:.4f}")
        t = r.table.assign(estimand=[L(f"imarg.est.{v}") for v in r.table["estimand"]])
        st.dataframe(t.rename(columns={k: L(f"imarg.col.{k}") for k in t.columns}).round(4), width="stretch",
                     hide_index=True)
        st.caption(F("imarg.caption", tau=tau, ext=r.extensive, q=(r.p1 - r.p0) / max(r.p1, r.p0)))
        if st.toggle(L("imarg.run_study"), key="imarg_run"):
            with st.spinner(L("imarg.running")):
                sim = _imarg_study(cfg)
            s = sim.assign(estimand=[L(f"imarg.est.{v}") for v in sim["estimand"]])
            st.dataframe(s.rename(columns={k: L(f"imarg.col.{k}") for k in s.columns}).round(4), width="stretch",
                         hide_index=True)
            st.caption(L("imarg.study_caption"))
        st.caption(L("imarg.validation"))
        references_caption("intensive_margin")


@st.cache_data(show_spinner=False, max_entries=8)
def _missing_example(cfg: mdat.MissingWorldConfig):
    y, d, x, r, tau = mdat.outcome_world(cfg)
    yc, dc, x1, x2, tau_c = mdat.covariate_world(cfg)
    return (mdat.missing_outcomes(y, d, x, r), float(r.mean()), tau,
            mdat.missing_covariates(yc, dc, x1, x2), float(np.isnan(x2).mean()))


def _missing_section(L) -> None:
    """Missing outcomes under MAR and missing covariates (course lecture 23)."""
    with st.expander(L("miss.title")):
        st.caption(L("miss.intro"))
        c = st.columns(4)
        cfg = mdat.MissingWorldConfig(
            n=int(c[0].number_input(L("miss.n"), 100, 20000, 1000, 100, key="miss_n")),
            effect=c[1].number_input(L("miss.effect"), -5.0, 5.0, 1.0, 0.1, key="miss_effect"),
            heterogeneity=c[2].number_input(L("miss.heterogeneity"), -3.0, 3.0, 1.0, 0.1, key="miss_het"),
            response_rate=c[3].number_input(L("miss.rate"), 0.1, 0.95, 0.7, 0.05, key="miss_rate"),
            selection=c[0].number_input(L("miss.selection"), -3.0, 3.0, 1.0, 0.1, key="miss_sel",
                                        help=L("miss.selection_help")),
            mnar=c[1].number_input(L("miss.mnar"), -3.0, 3.0, 0.0, 0.25, key="miss_mnar", help=L("miss.mnar_help")),
            outcome_nonlinear=c[2].checkbox(L("miss.outcome_nonlinear"), key="miss_onl"),
            response_nonlinear=c[3].checkbox(L("miss.response_nonlinear"), key="miss_rnl"),
            seed=int(c[0].number_input(L("miss.seed"), 0, 10 ** 6, 42, 1, key="miss_seed")))
        try:
            with st.spinner(L("miss.running")):
                out, rate, tau, cov, share_missing = _missing_example(cfg)
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        st.markdown(f"**{L('miss.outcomes_title')}**")
        o = out.assign(estimator=[L(f"miss.outcome.{v}") for v in out["estimator"]])
        st.dataframe(o.rename(columns={k: L(f"miss.col.{k}") for k in o.columns}).round(4), width="stretch",
                     hide_index=True)
        st.caption(F("miss.outcomes_caption", rate=rate, tau=tau, boot=mdat.BOOT))
        st.markdown(f"**{L('miss.covariates_title')}**")
        v = cov.assign(estimator=[L(f"miss.covariate.{k}") for k in cov["estimator"]])
        st.dataframe(v.rename(columns={k: L(f"miss.col.{k}") for k in v.columns}).round(4), width="stretch",
                     hide_index=True)
        st.caption(F("miss.covariates_caption", share=share_missing, tau=tau))
        st.caption(L("miss.validation"))
        references_caption("missing_data")


@st.cache_data(show_spinner=False, max_entries=8)
def _network_example(cfg: mw.NetworkWorldConfig):
    y, z, adjacency, truth = mw.network_world(cfg)
    return truth, network_experiment(y, z, adjacency), float(adjacency.sum(axis=1).mean())


@st.cache_data(show_spinner=False, max_entries=8)
def _two_stage_example(cfg: mw.TwoStageWorldConfig):
    df, truth = mw.two_stage_world(cfg)
    return truth, two_stage(df, "Y", "Z", "group", "saturation")


def _interference_table(table: pd.DataFrame, truth: dict, L) -> pd.DataFrame:
    out = table.assign(truth=[truth.get(e) for e in table["effect"]],
                       effect=[L(f"interf.effect.{e}") for e in table["effect"]])
    if "estimator" in out:
        out["estimator"] = [L(f"interf.estimator.{e}") for e in out["estimator"]]
    return out.rename(columns={c: L(f"interf.col.{c}") for c in out.columns}).round(4)


def _interference_section(L) -> None:
    """Experiments with spillovers between units (course lecture 21)."""
    with st.expander(L("interf.title")):
        st.caption(L("interf.intro"))
        st.markdown(f"**{L('interf.network_title')}**")
        c = st.columns(6)
        cfg = mw.NetworkWorldConfig(
            n=int(c[0].number_input(L("interf.n"), 50, 600, 300, 10, key="interf_n")),
            n_treated=int(c[1].number_input(L("interf.m"), 5, 590, 100, 5, key="interf_m")),
            radius=c[2].number_input(L("interf.radius"), 0.01, 0.3, 0.065, 0.005, format="%.3f", key="interf_r"),
            direct=c[3].number_input(L("interf.direct"), -3.0, 3.0, 1.0, 0.1, key="interf_direct"),
            spillover=c[4].number_input(L("interf.spillover"), -3.0, 3.0, 0.5, 0.1, key="interf_spill"),
            seed=int(c[5].number_input(L("interf.seed"), 0, 10 ** 6, 42, 1, key="interf_seed")))
        try:
            truth, result, degree = _network_example(cfg)
        except LocalizedError as exc:
            st.error(error_text(exc))
        else:
            st.dataframe(_interference_table(result.table, truth, L), width="stretch", hide_index=True)
            counts = result.counts.assign(exposure=[L(f"interf.exposure.{e}") for e in result.counts["exposure"]])
            st.dataframe(counts.rename(columns={col: L(f"interf.col.{col}") for col in counts.columns}),
                         width="stretch", hide_index=True)
            st.caption(F("interf.network_caption", degree=degree, naive=result.naive[0], naive_se=result.naive[1]))
        st.markdown(f"**{L('interf.two_stage_title')}**")
        c = st.columns(7)
        cfg2 = mw.TwoStageWorldConfig(
            n_groups=int(c[0].number_input(L("interf.groups"), 4, 400, 40, 2, key="interf_groups")),
            group_size=int(c[1].number_input(L("interf.group_size"), 2, 200, 20, 1, key="interf_size")),
            low=c[2].number_input(L("interf.low"), 0.05, 0.95, 0.25, 0.05, key="interf_low"),
            high=c[3].number_input(L("interf.high"), 0.05, 0.95, 0.75, 0.05, key="interf_high"),
            direct=c[4].number_input(L("interf.direct"), -3.0, 3.0, 1.0, 0.1, key="interf_direct2"),
            spillover=c[5].number_input(L("interf.spillover_share"), -3.0, 3.0, 1.0, 0.1, key="interf_spill2"),
            seed=int(c[6].number_input(L("interf.seed"), 0, 10 ** 6, 42, 1, key="interf_seed2")))
        try:
            truth2, table2 = _two_stage_example(cfg2)
        except LocalizedError as exc:
            st.error(error_text(exc))
        else:
            st.dataframe(_interference_table(table2, truth2, L), width="stretch", hide_index=True)
            st.caption(F("interf.two_stage_caption", low=table2.attrs["low"], high=table2.attrs["high"],
                         g_low=table2.attrs["groups_low"], g_high=table2.attrs["groups_high"]))
        st.caption(L("interf.validation"))
        references_caption("interference")


DAG_DEFAULT = "U -> D; U -> X; X -> Y; D -> M; M -> Y; W -> D; W -> Y; D -> C; Y -> C"


@st.cache_data(show_spinner=False, max_entries=16)
def _dag_report(edges: str, latent: str, d: str, y: str, z: tuple, strength: float, n: int, seed: int):
    g = dagmod.parse_dag(edges, latent)
    return dagmod.analyse(g, d, y, z, strength=strength, n=n, seed=seed), dagmod.to_dot(g, d, y, z)


def _set_text(s) -> str:
    return "{" + ", ".join(sorted(s)) + "}"


def _dag_section(L) -> None:
    """Which covariates to condition on: DAGs, back-door and adjustment criteria (course lectures 2 and 6)."""
    with st.expander(L("dag.title")):
        st.caption(L("dag.intro"))
        keys = list(dagmod.CATALOGUE) + ["custom"]
        model = st.selectbox(L("dag.model"), keys, format_func=lambda k: L(f"dag.model.{k}"), key="dag_model")
        if model == "custom":
            c = st.columns([3, 1])
            edges = c[0].text_area(L("dag.edges"), DAG_DEFAULT, key="dag_edges", help=L("dag.edges_help"))
            latent = c[1].text_input(L("dag.latent"), "U", key="dag_latent")
            try:
                g = dagmod.parse_dag(edges, latent)
            except LocalizedError as exc:
                st.error(error_text(exc))
                return
            obs = list(g.observed)
            c = st.columns(2)
            d = c[0].selectbox(L("dag.treatment"), obs, index=obs.index("D") if "D" in obs else 0, key="dag_d")
            rest = [v for v in obs if v != d]
            y = c[1].selectbox(L("dag.outcome"), rest, index=rest.index("Y") if "Y" in rest else 0, key="dag_y")
            default: list[str] = []
        else:
            entry = dagmod.CATALOGUE[model]
            edges, latent = entry["edges"], entry["latent"]
            g, d, y, control = dagmod.catalogue_dag(model)
            default = [control]
        options = [v for v in g.observed if v not in (d, y)]
        c = st.columns([3, 1, 1, 1])
        z = c[0].multiselect(L("dag.conditioned"), options, default=[v for v in default if v in options],
                             key=f"dag_z_{model}_{d}_{y}")
        strength = c[1].number_input(L("dag.strength"), -2.0, 2.0, 0.7, 0.1, key="dag_strength")
        n = int(c[2].number_input(L("dag.n"), 100, 100000, 1000, 100, key="dag_n"))
        seed = int(c[3].number_input(L("dag.seed"), 0, 10 ** 6, 42, 1, key="dag_seed"))
        try:
            rep, dot = _dag_report(edges, latent, d, y, tuple(z), strength, n, seed)
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        st.graphviz_chart(dot)
        st.caption(L("dag.legend"))
        if model != "custom":
            st.info(L(f"dag.verdict.{dagmod.CATALOGUE[model]['verdict']}") + " " + L(f"dag.why.{model}"))
        st.markdown(F("dag.status", set=_set_text(z),
                      backdoor=L("dag.yes") if rep.backdoor else L("dag.no"),
                      adjustment=L("dag.yes") if rep.adjustment else L("dag.no")))
        table = rep.paths.assign(kind=[L(f"dag.kind.{k}") for k in rep.paths["kind"]],
                                 open=[L("dag.open") if o else L("dag.blocked") for o in rep.paths["open"]])
        st.dataframe(table.rename(columns={col: L(f"dag.col.{col}") for col in table.columns}),
                     width="stretch", hide_index=True)
        if rep.valid:
            st.caption(F("dag.sets", count=len(rep.valid), minimal="; ".join(_set_text(s) for s in rep.minimal),
                         optimal=_set_text(rep.optimal) if rep.optimal is not None else L("dag.no_optimal")))
        else:
            st.warning(L("dag.not_identified"))
        comp = rep.comparison.assign(
            role=[", ".join(L(f"dag.role.{r}") for r in roles.split(", ")) for roles in rep.comparison["role"]],
            valid=[L("dag.yes") if v else L("dag.no") for v in rep.comparison["valid"]],
            backdoor=[L("dag.yes") if v else L("dag.no") for v in rep.comparison["backdoor"]])
        st.dataframe(comp.rename(columns={col: L(f"dag.ccol.{col}") for col in comp.columns}).round(4),
                     width="stretch", hide_index=True)
        st.caption(F("dag.caption", truth=rep.truth, strength=strength, n=n))
        st.caption(L("dag.validation"))
        references_caption("dag")


DC_DEFAULT = "U -> D; U -> Y; D -> M; M -> Y; W -> D; W -> Y"


@st.cache_data(show_spinner=False, max_entries=16)
def _dc_report(edges: str, latent: str, d: str, y: str, m: tuple, strength: float, n: int, seed: int):
    g = dagmod.parse_dag(edges, latent)
    return dcmod.analyse(g, d, y, m, strength=strength, n=n, seed=seed), dagmod.to_dot(g, d, y, m)


def _dc_graph(check, L) -> str:
    parts = []
    if check.into:
        parts.append(F("dc.graph_into", nodes=", ".join(check.into)))
    if check.out_of:
        parts.append(F("dc.graph_out", nodes=", ".join(check.out_of)))
    return "G " + L("dc.graph_and").join(parts) if parts else "G"


def _dc_condition(check) -> str:
    given = f" | {', '.join(check.given)}" if check.given else ""
    return f"({', '.join(check.y)} \u27c2 {', '.join(check.z)}{given})"


def _dc_section(L) -> None:
    """Pearl's do-calculus and the front-door criterion (course lecture 2)."""
    with st.expander(L("dc.title")):
        st.caption(L("dc.intro"))
        keys = list(dcmod.CATALOGUE) + ["custom"]
        model = st.selectbox(L("dc.model"), keys, format_func=lambda k: L(f"dc.model.{k}"), key="dc_model")
        if model == "custom":
            c = st.columns([3, 1])
            edges = c[0].text_area(L("dag.edges"), DC_DEFAULT, key="dc_edges", help=L("dag.edges_help"))
            latent = c[1].text_input(L("dag.latent"), "U", key="dc_latent")
            try:
                g = dagmod.parse_dag(edges, latent)
            except LocalizedError as exc:
                st.error(error_text(exc))
                return
            obs = list(g.observed)
            c = st.columns(3)
            d = c[0].selectbox(L("dag.treatment"), obs, index=obs.index("D") if "D" in obs else 0, key="dc_d")
            rest = [v for v in obs if v != d]
            y = c[1].selectbox(L("dag.outcome"), rest, index=rest.index("Y") if "Y" in rest else 0, key="dc_y")
            options = [v for v in obs if v not in (d, y)]
            m = tuple(c[2].multiselect(L("dc.mediators"), options, default=[v for v in ["M"] if v in options],
                                       key=f"dc_m_{d}_{y}", help=L("dc.mediators_help")))
        else:
            entry = dcmod.CATALOGUE[model]
            edges, latent = entry["edges"], entry["latent"]
            g, d, y, m = dcmod.catalogue_dag(model)
        c = st.columns(3)
        strength = c[0].number_input(L("dag.strength"), -2.0, 2.0, 0.7, 0.1, key="dc_strength")
        n = int(c[1].number_input(L("dag.n"), 100, 100000, 1000, 100, key="dc_n"))
        seed = int(c[2].number_input(L("dag.seed"), 0, 10 ** 6, 42, 1, key="dc_seed"))
        try:
            rep, dot = _dc_report(edges, latent, d, y, tuple(m), strength, n, seed)
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        st.graphviz_chart(dot)
        st.caption(L("dc.legend"))
        if model != "custom":
            st.info(L(f"dc.why.{model}"))
        sets = "; ".join(_set_text(s) for s in (rep.adjustment if rep.derivation == "backdoor" else rep.frontdoor))
        st.markdown(F(f"dc.strategy.{rep.derivation}", sets=sets, d=d, y=y))
        if rep.steps:
            rows = []
            for i, step in enumerate(rep.steps, 1):
                if step.check is None:
                    rows.append({"step": i, "equality": f"{step.lhs} = {step.rhs}",
                                 "why": L(f"dc.why_step.{step.kind}"), "holds": ""})
                else:
                    ch = step.check
                    rows.append({"step": i, "equality": f"{ch.lhs} = {ch.rhs}",
                                 "why": F("dc.why_rule", rule=ch.rule, condition=_dc_condition(ch),
                                          graph=_dc_graph(ch, L)),
                                 "holds": L("dag.yes") if ch.holds else L("dag.no")})
            table = pd.DataFrame(rows)
            st.dataframe(table.rename(columns={k: L(f"dc.col.{k}") for k in table.columns}), width="stretch",
                         hide_index=True)
        st.markdown(f"**{L('dc.checker_title')}**")
        st.caption(L("dc.checker_intro"))
        nodes = list(g.nodes)
        c = st.columns(5)
        k = int(c[0].selectbox(L("dc.rule"), [1, 2, 3], index=1, key="dc_rule"))
        ry = c[1].multiselect("Y", nodes, default=[y], key=f"dc_ry_{model}")
        rx = c[2].multiselect("X", nodes, default=[], key=f"dc_rx_{model}")
        rz = c[3].multiselect("Z", nodes, default=[d], key=f"dc_rz_{model}")
        rw = c[4].multiselect("W", nodes, default=[], key=f"dc_rw_{model}")
        try:
            ch = dcmod.rule(g, k, ry, rx, rz, rw)
        except LocalizedError as exc:
            st.warning(error_text(exc))
        else:
            text = F("dc.checker_result", lhs=ch.lhs, rhs=ch.rhs, condition=_dc_condition(ch),
                     graph=_dc_graph(ch, L), verdict=L("dc.verdict.holds" if ch.holds else "dc.verdict.fails"))
            (st.success if ch.holds else st.error)(text)
            st.graphviz_chart(dagmod.to_dot(ch.graph, "", "", ()))
        comp = rep.comparison.assign(method=[L(f"dc.method.{v}") for v in rep.comparison["method"]],
                                     valid=[L("dag.yes") if v else L("dag.no") for v in rep.comparison["valid"]])
        st.dataframe(comp.rename(columns={col: L(f"dc.ccol.{col}") for col in comp.columns}).round(4),
                     width="stretch", hide_index=True)
        st.caption(F("dc.caption", truth=rep.truth, strength=strength, n=n, draws=dcmod.BOOTSTRAP))
        st.caption(L("dc.validation"))
        references_caption("do_calculus")


@st.cache_data(show_spinner=False, max_entries=8)
def _conformal(df: pd.DataFrame, unit: str, period: str, outcome: str, treated, start, alpha: float, q: float):
    y1, y0, n_pre, periods = cf.panel_arrays(df, unit, period, outcome, treated, start)
    return cf.conformal(y1, y0, n_pre, periods, alpha=alpha, q=q)


def _bound(v: float) -> str:
    return "-inf" if v == -np.inf else "+inf" if v == np.inf else ("" if not np.isfinite(v) else f"{v:.4f}")


@st.cache_data(show_spinner=False, max_entries=8)
def _scpi(df: pd.DataFrame, unit: str, period: str, outcome: str, treated, start, alpha: float):
    y1, y0, n_pre, periods = cf.panel_arrays(df, unit, period, outcome, treated, start)
    return scpi.sc_inference(y1, y0, n_pre, periods, alpha=alpha)


def _scpi_section(state: dict, d: dict, L) -> None:
    """Prediction intervals (Cattaneo, Feng & Titiunik 2021) and subsampling (Li 2020), course lecture 14."""
    with st.expander(L("scpi.title")):
        st.caption(L("scpi.intro"))
        m = state["mapping"]
        alpha = st.selectbox(L("scpi.alpha"), [0.10, 0.05], key="scpi_alpha")
        try:
            with st.spinner(L("scpi.running")):
                r = _scpi(state["df"], m["unit"], m["period"], m["outcome"], d["treated_unit"],
                          d["treatment_period"], alpha)
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        p = r.per_period
        level = round(100 * (1 - alpha))
        fig = go.Figure([
            go.Scatter(x=p["period"], y=p["gaussian_high"], mode="lines", line=dict(width=0), showlegend=False),
            go.Scatter(x=p["period"], y=p["gaussian_low"], mode="lines", line=dict(width=0), fill="tonexty",
                       name=F("scpi.band", level=level)),
            go.Scatter(x=p["period"], y=p["gap"], mode="lines+markers", name=L("methods.treated_gap"))])
        fig.add_hline(y=0, line_dash="dot", line_color="gray")
        fig.update_layout(title=L("scpi.plot_title"), height=340, margin=dict(t=50, b=30))
        st.plotly_chart(fig, width="stretch")
        st.dataframe(p.rename(columns={k: L(f"scpi.col.{k}") for k in p.columns}).round(4), width="stretch",
                     hide_index=True)
        st.caption(F("scpi.caption", pre=r.n_pre, post=r.n_post, sigma=r.sigma, draws=scpi.DRAWS))
        st.markdown(f"**{F('scpi.average_title', level=level)}**")
        a = r.average.assign(method=[L(f"scpi.method.{v}") for v in r.average["method"]])
        st.dataframe(a.rename(columns={k: L(f"scpi.col.{k}") for k in a.columns}).round(4), width="stretch",
                     hide_index=True)
        st.caption(F("scpi.average_caption", m=r.m, pre=r.n_pre))
        st.caption(L("scpi.validation"))
        references_caption("sc_inference")


@st.cache_data(show_spinner=False, max_entries=8)
def _scr(df: pd.DataFrame, unit: str, period: str, outcome: str, treated, start, lam: float, alpha: float):
    y1, y0, n_pre, _ = cf.panel_arrays(df, unit, period, outcome, treated, start)
    return (scr.estimates(y1, y0, n_pre, lam), scr.lambda_path(y1, y0, n_pre),
            scr.multiple_solutions(y1, y0, n_pre, starts=20), scr.placebo_sensitivity(y1, y0, n_pre, alpha))


@st.cache_data(show_spinner=False, max_entries=4)
def _scr_study():
    level = scr.refine_study(scr.RefineWorldConfig(scenario="level_outside"), reps=100)
    hull = scr.nonunique_study(scr.RefineWorldConfig(scenario="inside_hull", pre_periods=5), reps=40)
    return level, hull


def _scr_section(state: dict, d: dict, L) -> None:
    """Demeaned SC (Ferman & Pinto 2021), penalized SC (Abadie & L'Hour 2021), sensitivity of the
    placebo test (after Firpo & Possebom 2018), course lecture 14."""
    with st.expander(L("scr.title")):
        st.caption(L("scr.intro"))
        m = state["mapping"]
        c = st.columns(2)
        lam = c[0].selectbox(L("scr.lambda"), [0.01, 0.1, 1.0], index=1, key="scr_lambda")
        alpha = c[1].selectbox(L("scr.alpha"), [0.10, 0.05], key="scr_alpha")
        try:
            with st.spinner(L("scr.running")):
                est, path, sols, sens = _scr(state["df"], m["unit"], m["period"], m["outcome"], d["treated_unit"],
                                             d["treatment_period"], lam, alpha)
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        e = est.assign(estimator=[L(f"scr.est.{v}") for v in est["estimator"]])
        st.dataframe(e.rename(columns={k: L(f"scr.col.{k}") for k in e.columns}).round(4), width="stretch",
                     hide_index=True)
        st.caption(L("scr.estimates_caption"))
        st.markdown(f"**{L('scr.path_title')}**")
        pth = path.assign(**{"lambda": ["inf" if np.isinf(v) else f"{v:g}" for v in path["lambda"]]})
        st.dataframe(pth.rename(columns={k: L(f"scr.col.{k}") for k in pth.columns}).round(4), width="stretch",
                     hide_index=True)
        span = float(sols["estimate"].max() - sols["estimate"].min())
        st.caption(F("scr.solutions_caption", n=len(sols), starts=20, low=float(sols["estimate"].min()),
                     high=float(sols["estimate"].max()), span=span))
        st.markdown(f"**{L('scr.sens_title')}**")
        c = st.columns(2)
        c[0].metric(L("scr.p_uniform"), f"{sens.p_uniform:.4f}")
        c[1].metric(L("scr.phi_star"), "-" if not np.isfinite(sens.phi_star) else f"{sens.phi_star:.3f}")
        fig = go.Figure([go.Scatter(x=sens.curve["phi"], y=sens.curve["p_worst"], mode="lines",
                                    name=L("scr.p_worst"))])
        fig.add_hline(y=alpha, line_dash="dot", line_color="gray")
        fig.update_layout(title=L("scr.sens_plot_title"), xaxis_title="phi", height=300, margin=dict(t=50, b=30))
        st.plotly_chart(fig, width="stretch")
        if sens.p_uniform > alpha:
            st.caption(F("scr.sens_no_reject", p=sens.p_uniform, alpha=alpha))
        else:
            st.caption(F("scr.sens_caption", p=sens.p_uniform, alpha=alpha, phi=sens.phi_star,
                         odds=float(np.exp(sens.phi_star)), units=len(sens.ratios)))
        st.caption(L("scr.sens_note"))
        if st.toggle(L("scr.run_study"), key="scr_run"):
            with st.spinner(L("scr.running")):
                level, hull = _scr_study()
            lv = level.assign(estimator=[L(f"scr.est.{v}") for v in level["estimator"]])
            st.dataframe(lv.rename(columns={k: L(f"scr.col.{k}") for k in lv.columns}).round(4), width="stretch",
                         hide_index=True)
            st.caption(L("scr.study_level_caption"))
            st.caption(F("scr.study_hull_caption", span=hull["mean_span"], rmse_sc=hull["rmse_sc"],
                         rmse_pen=hull["rmse_pen"], reps=hull["reps"]))
        st.caption(L("scr.validation"))
        references_caption("sc_refinements")


def _conformal_section(state: dict, d: dict, L) -> None:
    """Conformal inference for the synthetic control (course lecture 14)."""
    with st.expander(L("conformal.title")):
        st.caption(L("conformal.intro"))
        m = state["mapping"]
        c = st.columns(2)
        alpha = c[0].selectbox(L("conformal.alpha"), [0.05, 0.10], key="conf_alpha")
        q = c[1].selectbox(L("conformal.q"), [1.0, 2.0, np.inf], format_func=lambda v: "inf" if np.isinf(v) else f"{v:g}",
                           key="conf_q")
        try:
            r = _conformal(state["df"], m["unit"], m["period"], m["outcome"], d["treated_unit"],
                           d["treatment_period"], alpha, q)
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        p0 = r.p_zero.assign(method=[L(f"conformal.method.{v}") for v in r.p_zero["method"]],
                             scheme=[L(f"conformal.scheme.{v}") for v in r.p_zero["scheme"]],
                             q=["inf" if np.isinf(v) else f"{v:g}" for v in r.p_zero["q"]])
        st.markdown(f"**{L('conformal.p_title')}**")
        st.dataframe(p0.rename(columns={col: L(f"conformal.col.{col}") for col in p0.columns}).round(4),
                     width="stretch", hide_index=True)
        st.markdown(f"**{F('conformal.constant_title', level=round(100 * (1 - alpha)))}**")
        const = r.constant.assign(method=[L(f"conformal.method.{v}") for v in r.constant["method"]],
                                  ci_low=[_bound(v) for v in r.constant["ci_low"]],
                                  ci_high=[_bound(v) for v in r.constant["ci_high"]],
                                  hole=[L("dag.yes") if v else L("dag.no") for v in r.constant["hole"]])
        st.dataframe(const.rename(columns={col: L(f"conformal.col.{col}") for col in const.columns}).round(4),
                     width="stretch", hide_index=True)
        per = r.per_period[r.per_period["method"] == "sc"]
        finite = per[np.isfinite(per["ci_low"]) & np.isfinite(per["ci_high"])]
        fig = go.Figure([
            go.Scatter(x=finite["period"], y=finite["ci_high"], mode="lines", line=dict(width=0), showlegend=False),
            go.Scatter(x=finite["period"], y=finite["ci_low"], mode="lines", line=dict(width=0), fill="tonexty",
                       name=F("conformal.band", level=round(100 * (1 - alpha)))),
            go.Scatter(x=per["period"], y=per["gap"], mode="lines+markers", name=L("methods.treated_gap"))])
        fig.add_hline(y=0, line_dash="dot", line_color="gray")
        fig.update_layout(title=L("conformal.plot_title"), height=340, margin=dict(t=50, b=30))
        st.plotly_chart(fig, width="stretch")
        table = r.per_period.assign(method=[L(f"conformal.method.{v}") for v in r.per_period["method"]],
                                    ci_low=[_bound(v) for v in r.per_period["ci_low"]],
                                    ci_high=[_bound(v) for v in r.per_period["ci_high"]],
                                    hole=[L("dag.yes") if v else L("dag.no") for v in r.per_period["hole"]])
        st.dataframe(table.rename(columns={col: L(f"conformal.col.{col}") for col in table.columns}).round(4),
                     width="stretch", hide_index=True)
        st.caption(F("conformal.caption", pre=r.n_pre, post=r.n_post, total=r.n_pre + r.n_post,
                     min_p=1 / (r.n_pre + 1), shifts=r.n_pre + r.n_post, draws=cf.PERMUTATIONS))
        if 1 / (r.n_pre + 1) > alpha:
            st.warning(F("conformal.unbounded", min_p=1 / (r.n_pre + 1), alpha=alpha))
        st.caption(L("conformal.validation"))
        references_caption("conformal")


@st.cache_data(show_spinner=False, max_entries=8)
def _bp_example(cfg: ivb.BinaryIVWorldConfig):
    df, truth = ivb.binary_iv_world(cfg)
    return truth, ivb.iv_bounds(df["Y"], df["D"], df["Z"])


@st.cache_data(show_spinner=False, max_entries=8)
def _bp_on_data(y: np.ndarray, d: np.ndarray, z: np.ndarray):
    return ivb.iv_bounds(y, d, z)


def _bp_table(r: ivb.IVBoundsResult, L) -> pd.DataFrame:
    t = r.table.assign(assumption=[L(f"bp.assumption.{a}") for a in r.table["assumption"]])
    return t.rename(columns={col: L(f"bp.col.{col}") for col in t.columns}).round(4)


def _bp_report(r: ivb.IVBoundsResult, L) -> None:
    st.dataframe(_bp_table(r, L), width="stretch", hide_index=True)
    st.caption(F("bp.caption", wald=r.wald, first=r.first_stage, ineq=r.inequality, low=r.closed_form[0],
                 high=r.closed_form[1], draws=r.draws))
    if r.inequality > 1 + 1e-12:
        st.warning(F("bp.refuted", ineq=r.inequality))


def _bp_section(state: dict, L) -> None:
    """Sharp bounds on the ATE with a binary instrument (course lecture 11)."""
    with st.expander(L("bp.title")):
        st.caption(L("bp.intro"))
        m, df = state["mapping"], state["df"]
        cols = [m.get("outcome"), m.get("treatment")] + list(m.get("instruments") or [])[:1]
        if len(m.get("instruments") or []) == 1 and all(c in df for c in cols):
            sub = df[cols].dropna()
            if all(set(np.unique(sub[c])) <= {0, 1} for c in cols) and sub[cols[2]].nunique() == 2:
                st.markdown(f"**{L('bp.data_title')}**")
                try:
                    _bp_report(_bp_on_data(*(sub[c].to_numpy(int) for c in cols)), L)
                except LocalizedError as exc:
                    st.error(error_text(exc))
            else:
                st.caption(L("bp.data_not_binary"))
        st.markdown(f"**{L('bp.world_title')}**")
        c = st.columns(7)
        cfg = ivb.BinaryIVWorldConfig(
            n=int(c[0].number_input(L("bp.n"), 100, 50000, 2000, 100, key="bp_n")),
            compliers=c[1].number_input(L("bp.compliers"), 0.0, 1.0, 0.4, 0.05, key="bp_c"),
            always_takers=c[2].number_input(L("bp.always"), 0.0, 1.0, 0.2, 0.05, key="bp_a"),
            defiers=c[3].number_input(L("bp.defiers"), 0.0, 1.0, 0.0, 0.05, key="bp_d"),
            effect=c[4].number_input(L("bp.effect"), -1.0, 1.0, 0.3, 0.05, key="bp_effect"),
            confounding=c[5].number_input(L("bp.confounding"), 0.0, 0.5, 0.25, 0.05, key="bp_conf"),
            seed=int(c[6].number_input(L("bp.seed"), 0, 10 ** 6, 42, 1, key="bp_seed")))
        try:
            truth, r = _bp_example(cfg)
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        _bp_report(r, L)
        st.caption(F("bp.truth", ate=truth["ate"], late=truth["late"], sample=truth["sample_ate"]))
        st.caption(L("bp.validation"))
        references_caption("iv_bounds")


@st.cache_data(show_spinner=False, max_entries=8)
def _rdd_d_example(cfg: rdd_d.DiscreteRDWorldConfig, h: float, m: float | None, k: int):
    df, truth = rdd_d.discrete_rd_world(cfg)
    return truth, rdd_d.discrete_rd(df["X"], df["Y"], truth["cutoff"], h, m, k)


@st.cache_data(show_spinner=False, max_entries=8)
def _rdd_d_on_data(x: np.ndarray, y: np.ndarray, cutoff: float, h: float):
    return rdd_d.discrete_rd(x, y, cutoff, h)


def _rdd_d_report(r: rdd_d.DiscreteRDResult, L) -> None:
    t = r.table.assign(inference=[L(f"rdd_d.inference.{i}") for i in r.table["inference"]])
    st.dataframe(t.rename(columns={c: L(f"rdd_d.col.{c}") for c in t.columns}).round(4), width="stretch",
                 hide_index=True)
    lr = r.randomization
    st.caption(F("rdd_d.caption", h=r.h, left=r.points_left, right=r.points_right, n_left=r.n_left,
                 n_right=r.n_right, m=r.m, rule=L(f"rdd_d.m_rule.{r.m_rule}"), k=lr["k"], lo=lr["window"][0],
                 hi=lr["window"][1], perms=lr["permutations"]))


def _rdd_d_section(d: dict | None, L) -> None:
    """Discrete running variable: clustered, honest and local randomization inference (course lecture 17)."""
    with st.expander(L("rdd_d.title")):
        st.caption(L("rdd_d.intro"))
        if d is not None:
            plot = d["plot_data"]
            distinct = int(plot["x"].nunique())
            if d["design"] != "sharp":
                st.caption(L("rdd_d.data_fuzzy"))
            elif distinct > rdd_d.MAX_DATA_POINTS:
                st.caption(F("rdd_d.data_continuous", points=distinct, limit=rdd_d.MAX_DATA_POINTS))
            else:
                st.markdown(f"**{F('rdd_d.data_title', points=distinct)}**")
                try:
                    _rdd_d_report(_rdd_d_on_data(plot["x"].to_numpy(), plot["y"].to_numpy(), float(d["cutoff"]),
                                                 float(d["bandwidth"])), L)
                except LocalizedError as exc:
                    st.error(error_text(exc))
        st.markdown(f"**{L('rdd_d.world_title')}**")
        c = st.columns(5)
        cfg = rdd_d.DiscreteRDWorldConfig(
            points=int(c[0].number_input(L("rdd_d.points"), 2, 200, 10, 1, key="rdd_d_points")),
            effect=c[1].number_input(L("rdd_d.effect"), -5.0, 5.0, 0.5, 0.1, key="rdd_d_effect"),
            slope=c[2].number_input(L("rdd_d.slope"), -5.0, 5.0, 0.5, 0.1, key="rdd_d_slope"),
            curvature=c[3].number_input(L("rdd_d.curvature"), -10.0, 10.0, 1.0, 0.5, key="rdd_d_curv"),
            noise=c[4].number_input(L("rdd_d.noise"), 0.1, 5.0, 1.0, 0.1, key="rdd_d_noise"),
            n=int(c[0].number_input(L("rdd_d.n"), 200, 50000, 2000, 100, key="rdd_d_n")),
            seed=int(c[4].number_input(L("rdd_d.seed"), 0, 10 ** 6, 42, 1, key="rdd_d_seed")))
        h = c[1].number_input(L("rdd_d.bandwidth"), 0.05, 2.0, 0.6, 0.05, key="rdd_d_h")
        m = c[2].number_input(L("rdd_d.m"), 0.0, 100.0, 0.0, 0.5, key="rdd_d_m", help=L("rdd_d.m_help"))
        k = int(c[3].number_input(L("rdd_d.k"), 1, 20, 1, 1, key="rdd_d_k"))
        try:
            truth, r = _rdd_d_example(cfg, h, m or None, k)
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        _rdd_d_report(r, L)
        st.caption(F("rdd_d.truth", effect=truth["effect"], m=truth["m"], bias=truth["window_bias"]))
        st.caption(L("rdd_d.validation"))
        references_caption("rd_discrete")


@st.cache_data(show_spinner=False, max_entries=8)
def _cmp_example(cfg: ivc.ComplierWorldConfig):
    df, truth = ivc.complier_world(cfg)
    return truth, ivc.complier_profile(df, "Y", "D", "Z", ["X", "W"]), \
        ivc.control_function(df, "Y", "D", ["Z"], ["X", "W"])


@st.cache_data(show_spinner=False, max_entries=8)
def _cmp_profile(df: pd.DataFrame, y: str, d: str, z: str, xs: tuple):
    return ivc.complier_profile(df, y, d, z, list(xs))


@st.cache_data(show_spinner=False, max_entries=8)
def _cmp_cf(df: pd.DataFrame, y: str, d: str, zs: tuple, xs: tuple):
    return ivc.control_function(df, y, d, list(zs), list(xs))


def _cmp_tables(profile: ivc.ComplierProfile | None, cf: ivc.ControlFunctionResult | None, L) -> None:
    if profile is not None:
        if len(profile.covariates):
            st.dataframe(profile.covariates.rename(columns={c: L(f"cmp.col.{c}") for c in profile.covariates.columns})
                         .round(4), width="stretch", hide_index=True)
        c1, c2 = st.columns(2)
        sh = profile.shares.assign(type=[L(f"cmp.type.{t}") for t in profile.shares["type"]])
        c1.dataframe(sh.rename(columns={c: L(f"cmp.col.{c}") for c in sh.columns}).round(4), width="stretch",
                     hide_index=True)
        if len(profile.outcomes):
            oc = profile.outcomes.assign(quantity=[L(f"cmp.quantity.{q}") for q in profile.outcomes["quantity"]])
            c2.dataframe(oc.rename(columns={c: L(f"cmp.col.{c}") for c in oc.columns}).round(4), width="stretch",
                         hide_index=True)
        st.caption(F("cmp.profile_caption", draws=profile.draws))
    if cf is not None:
        t = cf.table.assign(estimator=[L(f"cmp.estimator.{e}") for e in cf.table["estimator"]])
        st.dataframe(t.rename(columns={c: L(f"cmp.col.{c}") for c in t.columns}).round(4), width="stretch",
                     hide_index=True)
        st.caption(F("cmp.cf_caption", draws=cf.draws))


def _cmp_section(state: dict, L) -> None:
    """Complier characteristics and the control function (course lecture 9)."""
    with st.expander(L("cmp.title")):
        st.caption(L("cmp.intro"))
        m, df = state["mapping"], state["df"]
        y, d, zs = m.get("outcome"), m.get("treatment"), list(m.get("instruments") or [])
        xs = [c for c in (m.get("controls") or []) if c in df and pd.api.types.is_numeric_dtype(df[c])]
        if y in df and d in df and zs and all(z in df for z in zs):
            st.markdown(f"**{L('cmp.data_title')}**")
            profile = None
            sub = df[[d] + zs[:1]].dropna()
            if len(zs) == 1 and all(set(np.unique(sub[c])) <= {0, 1} and sub[c].nunique() == 2 for c in (d, zs[0])):
                try:
                    profile = _cmp_profile(df, y, d, zs[0], tuple(xs))
                except LocalizedError as exc:
                    st.error(error_text(exc))
            else:
                st.caption(L("cmp.data_not_binary"))
            try:
                cf = _cmp_cf(df, y, d, tuple(zs), tuple(xs))
            except LocalizedError as exc:
                st.error(error_text(exc))
                cf = None
            _cmp_tables(profile, cf, L)
        st.markdown(f"**{L('cmp.world_title')}**")
        c = st.columns(4)
        cfg = ivc.ComplierWorldConfig(
            n=int(c[0].number_input(L("cmp.n"), 200, 50000, 2000, 100, key="cmp_n")),
            strength=c[1].number_input(L("cmp.strength"), 0.0, 5.0, 1.0, 0.1, key="cmp_strength"),
            selection_on_x=c[2].number_input(L("cmp.selection"), -3.0, 3.0, 1.0, 0.1, key="cmp_sel"),
            endogeneity=c[3].number_input(L("cmp.endogeneity"), -3.0, 3.0, 1.0, 0.1, key="cmp_endo"),
            effect=c[0].number_input(L("cmp.effect"), -5.0, 5.0, 1.0, 0.1, key="cmp_effect"),
            heterogeneity=c[1].number_input(L("cmp.heterogeneity"), -3.0, 3.0, 0.0, 0.1, key="cmp_het"),
            skewed=int(c[2].checkbox(L("cmp.skewed"), False, key="cmp_skewed")),
            seed=int(c[3].number_input(L("cmp.seed"), 0, 10 ** 6, 42, 1, key="cmp_seed")))
        try:
            truth, profile, cf = _cmp_example(cfg)
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        _cmp_tables(profile, cf, L)
        st.caption(F("cmp.truth", **truth))
        st.caption(L("cmp.validation"))
        references_caption("iv_compliers")


@st.cache_data(show_spinner=False, max_entries=8)
def _late_run(y: pd.Series, d: pd.Series, z: pd.Series):
    return lt.kitagawa_test(y, d, z), lt.huber_mellace_test(y, d, z)


def _late_tables(kit: dict, hm: pd.DataFrame, L) -> None:
    joint = hm.set_index("moment").loc["joint"]
    summary = pd.DataFrame([
        {L("late.col.test"): L("late.test.kitagawa"), L("late.col.statistic"): kit["statistic"],
         L("late.col.p_value"): kit["p_value"]},
        {L("late.col.test"): L("late.test.huber_mellace"), L("late.col.statistic"): joint["theta"],
         L("late.col.p_value"): joint["p_value"]}])
    c1, c2 = st.columns(2)
    c1.dataframe(summary.round(4), width="stretch", hide_index=True)
    moments = hm[hm["moment"] != "joint"].assign(moment=lambda t: [L(f"late.moment.{m}") for m in t["moment"]])
    c2.dataframe(moments.rename(columns={c: L(f"late.col.{c}") for c in moments.columns}).round(4), width="stretch",
                 hide_index=True)
    st.caption(F("late.caption", xi=kit["xi"], grid=kit["grid"], draws=kit["draws"]))


def _late_section(state: dict, L) -> None:
    """Testable implications of the LATE assumptions (course lecture 10)."""
    with st.expander(L("late.title")):
        st.caption(L("late.intro"))
        m, df = state["mapping"], state["df"]
        y, d, zs = m.get("outcome"), m.get("treatment"), list(m.get("instruments") or [])
        st.markdown(f"**{L('late.data_title')}**")
        if y in df and d in df and len(zs) == 1 and zs[0] in df:
            sub = df[[y, d, zs[0]]].dropna()
            binary = all(set(np.unique(sub[c])) <= {0, 1} and sub[c].nunique() == 2 for c in (d, zs[0]))
            if binary and sub[y].nunique() > 2:
                try:
                    with st.spinner(L("late.running")):
                        kit, hm = _late_run(sub[y], sub[d], sub[zs[0]])
                    _late_tables(kit, hm, L)
                except LocalizedError as exc:
                    st.error(error_text(exc))
            else:
                st.caption(L("late.data_not_binary"))
        else:
            st.caption(L("late.data_not_binary"))
        st.markdown(f"**{L('late.world_title')}**")
        c = st.columns(6)
        cfg = lt.LateTestWorldConfig(
            n=int(c[0].number_input(L("late.n"), 200, 20000, 2000, 100, key="late_n")),
            compliers=c[1].number_input(L("late.compliers"), 0.0, 1.0, 0.5, 0.05, key="late_c"),
            always_takers=c[2].number_input(L("late.always"), 0.0, 1.0, 0.2, 0.05, key="late_a"),
            defiers=c[3].number_input(L("late.defiers"), 0.0, 1.0, 0.0, 0.05, key="late_def"),
            exclusion_violation=c[4].number_input(L("late.exclusion"), -5.0, 5.0, 0.0, 0.1, key="late_excl"),
            seed=int(c[5].number_input(L("late.seed"), 0, 10 ** 6, 42, 1, key="late_seed")))
        try:
            wdf, truth = lt.late_test_world(cfg)
            with st.spinner(L("late.running")):
                kit, hm = _late_run(wdf["Y"], wdf["D"], wdf["Z"])
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        _late_tables(kit, hm, L)
        st.caption(L("late.truth_valid") if truth["valid"] else L("late.truth_invalid"))
        st.caption(L("late.validation"))
        references_caption("late_tests")


@st.cache_data(show_spinner=False, max_entries=8)
def _judge_run(df: pd.DataFrame, y: str, d: str, judge: str, location: str | None, xs: tuple):
    return jiv.judge_iv(df, y, d, judge, location, list(xs))


@st.cache_data(show_spinner=False, max_entries=8)
def _ssiv_example(cfg: ssiv.ShiftShareWorldConfig):
    df, shares, shocks, truth = ssiv.shift_share_world(cfg)
    return truth, ssiv.shift_share_iv(df["y"], df["x"], shares, shocks)


def _ssiv_section(L) -> None:
    """Shift-share instruments (course lecture 10)."""
    with st.expander(L("ssiv.title")):
        st.caption(L("ssiv.intro"))
        c = st.columns(4)
        cfg = ssiv.ShiftShareWorldConfig(
            locations=int(c[0].number_input(L("ssiv.locations"), 20, 5000, 300, 10, key="ssiv_n")),
            industries=int(c[1].number_input(L("ssiv.industries"), 3, 1000, 40, 1, key="ssiv_j")),
            concentration=c[2].number_input(L("ssiv.concentration"), 0.05, 10.0, 0.3, 0.05, key="ssiv_conc",
                                            help=L("ssiv.concentration_help")),
            effect=c[3].number_input(L("ssiv.effect"), -5.0, 5.0, -1.0, 0.1, key="ssiv_effect"),
            endogeneity=c[0].number_input(L("ssiv.endogeneity"), -3.0, 3.0, 1.0, 0.1, key="ssiv_endo"),
            industry_noise=c[1].number_input(L("ssiv.industry_noise"), 0.0, 5.0, 1.0, 0.1, key="ssiv_nu"),
            shock_confounding=c[2].number_input(L("ssiv.confounding"), -1.0, 1.0, 0.0, 0.1, key="ssiv_conf"),
            seed=int(c[3].number_input(L("ssiv.seed"), 0, 10 ** 6, 42, 1, key="ssiv_seed")))
        try:
            truth, r = _ssiv_example(cfg)
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        t = r.estimates.assign(estimator=[L(f"ssiv.estimator.{e}") for e in r.estimates["estimator"]])
        st.dataframe(t.rename(columns={k: L(f"ssiv.col.{k}") for k in t.columns}).round(4), width="stretch",
                     hide_index=True)
        st.caption(F("ssiv.caption", f=r.first_stage_f, n=r.n_locations, j=r.n_industries, effect=truth["effect"]))
        st.markdown(f"**{L('ssiv.rotemberg_title')}**")
        st.dataframe(r.rotemberg.rename(columns={k: L(f"ssiv.col.{k}") for k in r.rotemberg.columns}).round(4),
                     width="stretch", hide_index=True)
        st.caption(L("ssiv.rotemberg_caption"))
        st.caption(L("ssiv.validation"))
        references_caption("shift_share")


def _judge_tables(r: jiv.JudgeResult, L) -> None:
    t = r.estimates.assign(estimator=[L(f"judge.estimator.{e}") for e in r.estimates["estimator"]])
    st.dataframe(t.rename(columns={c: L(f"judge.col.{c}") for c in t.columns}).round(4), width="stretch",
                 hide_index=True)
    st.caption(F("judge.caption", judges=r.n_judges, locations=r.n_locations, f=r.first_stage_f))
    c1, c2 = st.columns(2)
    if len(r.balance):
        c1.markdown(f"**{L('judge.balance_title')}**")
        c1.dataframe(r.balance.rename(columns={c: L(f"judge.col.{c}") for c in r.balance.columns}).round(4),
                     width="stretch", hide_index=True)
    if len(r.monotonicity):
        c2.markdown(f"**{L('judge.mono_title')}**")
        c2.dataframe(r.monotonicity.rename(columns={c: L(f"judge.col.{c}") for c in r.monotonicity.columns})
                     .round(4), width="stretch", hide_index=True)
        if (r.monotonicity["p_negative"] < 0.05).any():
            st.warning(L("judge.mono_flag"))


def _judge_section(state: dict, L) -> None:
    """Judge (leniency) designs with many instruments (course lecture 10)."""
    with st.expander(L("judge.title")):
        st.caption(L("judge.intro"))
        m, df = state["mapping"], state["df"]
        y, d = m.get("outcome"), m.get("treatment")
        st.markdown(f"**{L('judge.data_title')}**")
        candidates = [c for c in df.columns if c not in (y, d) and 3 <= df[c].nunique() <= len(df) // 2]
        if y in df and d in df and candidates:
            c = st.columns(3)
            none = L("judge.none")
            judge = c[0].selectbox(L("judge.judge_col"), [none] + candidates, key="judge_col")
            location = c[1].selectbox(L("judge.location_col"), [none] + candidates, key="judge_loc")
            xs = [x for x in (m.get("controls") or []) if x in df and pd.api.types.is_numeric_dtype(df[x])
                  and x not in (judge, location)]
            if judge != none:
                try:
                    with st.spinner(L("judge.running")):
                        _judge_tables(_judge_run(df, y, d, judge, None if location == none else location,
                                                 tuple(xs)), L)
                except LocalizedError as exc:
                    st.error(error_text(exc))
            else:
                st.caption(L("judge.pick_judge"))
        else:
            st.caption(L("judge.needs_data"))
        st.markdown(f"**{L('judge.world_title')}**")
        c = st.columns(4)
        cfg = jiv.JudgeWorldConfig(
            n=int(c[0].number_input(L("judge.n"), 500, 50000, 5000, 500, key="judge_n")),
            judges=int(c[1].number_input(L("judge.judges"), 3, 1000, 50, 1, key="judge_k")),
            locations=int(c[2].number_input(L("judge.locations"), 1, 200, 1, 1, key="judge_l")),
            leniency_sd=c[3].number_input(L("judge.leniency_sd"), 0.0, 3.0, 0.5, 0.05, key="judge_sd"),
            endogeneity=c[0].number_input(L("judge.endogeneity"), -3.0, 3.0, 1.0, 0.1, key="judge_endo"),
            effect=c[1].number_input(L("judge.effect"), -5.0, 5.0, 1.0, 0.1, key="judge_effect"),
            rank_reversal=c[2].number_input(L("judge.rank_reversal"), 0.0, 1.0, 0.0, 0.05, key="judge_rr",
                                            help=L("judge.rank_reversal_help")),
            seed=int(c[3].number_input(L("judge.seed"), 0, 10 ** 6, 42, 1, key="judge_seed")))
        try:
            wdf, truth = jiv.judge_world(cfg)
            with st.spinner(L("judge.running")):
                r = _judge_run(wdf, "Y", "D", "judge", "location" if cfg.locations > 1 else None, ("X", "W"))
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        _judge_tables(r, L)
        st.caption(F("judge.truth", effect=truth["effect"]) + " "
                   + (L("judge.truth_monotone") if truth["monotone"] else L("judge.truth_not_monotone")))
        st.caption(L("judge.validation"))
        references_caption("judge_iv")


@st.cache_data(show_spinner=False, max_entries=8)
def _mo_run(df: pd.DataFrame, y: str, d: str, xs: tuple, m: int, caliper: float | None, metric: str,
            bias_adjust: bool, delta: float):
    return mopt.match_options(df, y, d, list(xs), m, caliper, metric, bias_adjust, delta)


@st.cache_data(show_spinner=False, max_entries=8)
def _minf_example(cfg: minf.MatchWorldConfig):
    y_t, x_t, y_c, x_c, tau = minf.match_world(cfg)
    return minf.matching_inference(y_t, x_t, y_c, x_c, seed=cfg.seed), tau


@st.cache_data(show_spinner=False, max_entries=4)
def _minf_study(cfg: minf.MatchWorldConfig):
    return minf.inference_study(cfg, reps=150, boot=100, sub=100)


def _minf_section(L) -> None:
    """Why the bootstrap fails for matching, and what works (course lecture 7)."""
    with st.expander(L("minf.title")):
        st.caption(L("minf.intro"))
        c = st.columns(3)
        cfg = minf.MatchWorldConfig(
            n_treated=int(c[0].number_input(L("minf.n_treated"), 20, 5000, 100, 10, key="minf_n1")),
            controls_per_treated=c[1].number_input(L("minf.ratio"), 0.25, 10.0, 4.0, 0.25, key="minf_ratio"),
            seed=int(c[2].number_input(L("minf.seed"), 0, 10 ** 6, 42, 1, key="minf_seed")))
        try:
            with st.spinner(L("minf.running")):
                r, tau = _minf_example(cfg)
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        rows = [{"method": L(f"minf.method.{m}"), "se": r.se[m], "ci_low": r.ci[m][0], "ci_high": r.ci[m][1]}
                for m in minf.METHODS]
        t = pd.DataFrame(rows)
        st.dataframe(t.rename(columns={k: L(f"minf.col.{k}") for k in t.columns}).round(4), width="stretch",
                     hide_index=True)
        st.caption(F("minf.caption", est=r.estimate, tau=tau, n1=r.n_treated, n0=r.n_controls))
        if st.toggle(L("minf.run_study"), key="minf_run"):
            with st.spinner(L("minf.running")):
                sim = _minf_study(cfg)
            s = sim.assign(method=[L(f"minf.method.{v}") for v in sim["method"]])
            st.dataframe(s.rename(columns={k: L(f"minf.col.{k}") for k in s.columns}).round(4), width="stretch",
                         hide_index=True)
            st.caption(L("minf.study_caption"))
        st.caption(L("minf.validation"))
        references_caption("matching_inference")


def _mo_section(state: dict, L) -> None:
    """Nearest-neighbour matching choices and equivalence tests of balance (course lecture 7)."""
    with st.expander(L("mo.title")):
        st.caption(L("mo.intro"))
        m, df = state["mapping"], state["df"]
        y, d = m.get("outcome"), m.get("treatment")
        xs = [c for c in (m.get("covariates") or []) if c in df and pd.api.types.is_numeric_dtype(df[c])]
        if not (y in df and d in df and xs):
            st.caption(L("mo.needs_data"))
            return
        c = st.columns(5)
        metric = c[0].selectbox(L("mo.metric"), mopt.METRICS, format_func=lambda v: L(f"mo.metric.{v}"), key="mo_metric")
        neighbours = int(c[1].number_input(L("mo.m"), 1, 20, 1, 1, key="mo_m"))
        caliper = c[2].number_input(L("mo.caliper"), 0.0, 5.0, 0.0, 0.05, key="mo_caliper", help=L("mo.caliper_help"))
        delta = c[3].number_input(L("mo.delta"), 0.01, 1.0, mopt.EQUIVALENCE_DELTA, 0.01, key="mo_delta",
                                  help=L("mo.delta_help"))
        bias_adjust = c[4].checkbox(L("mo.bias_adjust"), True, key="mo_ba")
        try:
            with st.spinner(L("mo.running")):
                r = _mo_run(df, y, d, tuple(xs), neighbours, caliper or None, metric, bias_adjust, delta)
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        t = r.table.assign(variant=[L(f"mo.variant.{v}") for v in r.table["variant"]],
                           metric=[L(f"mo.metric.{v}") for v in r.table["metric"]])
        st.dataframe(t.rename(columns={col: L(f"mo.col.{col}") for col in t.columns}).round(4), width="stretch",
                     hide_index=True)
        st.caption(L("mo.table_caption"))
        if r.weights is not None:
            st.caption(F("mo.weights", weights=", ".join(f"{name} {w:.3g}" for name, w in zip(xs, r.weights))))
        st.markdown(f"**{L('mo.balance_title')}**")
        b = r.balance
        st.dataframe(b.rename(columns={col: L(f"mo.col.{col}") for col in b.columns}).round(4), width="stretch",
                     hide_index=True)
        st.caption(F("mo.balance_caption", delta=r.delta))
        if ((b["p_ttest"] < 0.05) & b["equivalent"]).any():
            st.info(L("mo.fallacy"))
        st.caption(L("mo.validation"))
        references_caption("match_options")


@st.cache_data(show_spinner=False, max_entries=8)
def _boundary_example(cfg: brd.BoundaryWorldConfig, h: float, cutoff: float):
    x, y = brd.boundary_world(cfg)
    return x, y, brd.boundary_rd(x, y, cfg.amplitude, h=h, cutoff=cutoff, truth_fn=brd.effect_at(cfg))


def _boundary_section(L) -> None:
    """Boundary (geographic) discontinuity design on a simulated map (course lecture 17)."""
    with st.expander(L("brd.title")):
        st.caption(L("brd.intro"))
        c = st.columns(5)
        cfg = brd.BoundaryWorldConfig(
            n=int(c[0].number_input(L("brd.n"), 500, 20000, 3000, 500, key="brd_n")),
            amplitude=c[1].number_input(L("brd.amplitude"), 0.0, 0.3, 0.1, 0.05, key="brd_amp",
                                        help=L("brd.amplitude_help")),
            effect=c[2].number_input(L("brd.effect"), -5.0, 5.0, 1.0, 0.1, key="brd_effect"),
            effect_slope=c[3].number_input(L("brd.effect_slope"), -5.0, 5.0, 1.0, 0.1, key="brd_slope"),
            noise=c[4].number_input(L("brd.noise"), 0.0, 5.0, 1.0, 0.1, key="brd_noise"),
            spatial_sd=c[0].number_input(L("brd.spatial_sd"), 0.0, 5.0, 0.0, 0.25, key="brd_ssd",
                                         help=L("brd.spatial_help")),
            spatial_range=c[1].number_input(L("brd.spatial_range"), 0.02, 0.5, 0.1, 0.01, key="brd_srange"),
            spillover=c[2].number_input(L("brd.spillover"), -5.0, 5.0, 0.0, 0.25, key="brd_spill",
                                        help=L("brd.spillover_help")),
            seed=int(c[3].number_input(L("brd.seed"), 0, 10 ** 6, 42, 1, key="brd_seed")))
        h = c[4].number_input(L("brd.bandwidth"), 0.05, 0.2, 0.15, 0.01, key="brd_h")
        cutoff = c[4].number_input(L("brd.cutoff"), 0.01, 0.5, 0.1, 0.01, key="brd_cutoff",
                                   help=L("brd.cutoff_help"))
        try:
            with st.spinner(L("brd.running")):
                x, y, r = _boundary_example(cfg, h, cutoff)
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        g = brd.geometry(x[:1500], cfg.amplitude)
        pts, _ = brd.curve(cfg.amplitude, 401)
        fig = go.Figure([
            go.Scatter(x=x[:1500, 0], y=x[:1500, 1], mode="markers", marker=dict(size=4, color=y[:1500],
                       colorscale="Viridis", symbol=["circle" if t else "x" for t in g["treated"]]),
                       name=L("brd.locations")),
            go.Scatter(x=pts[:, 0], y=pts[:, 1], mode="lines", line=dict(color="black"), name=L("brd.boundary")),
            go.Scatter(x=r.points["x1"], y=r.points["x2"], mode="markers", marker=dict(size=10, color="red"),
                       name=L("brd.points"))])
        fig.update_layout(title=L("brd.map_title"), xaxis_title="X1", yaxis_title="X2", height=420,
                          margin=dict(t=50, b=30), yaxis_scaleanchor="x")
        st.plotly_chart(fig, width="stretch")
        st.dataframe(r.points.rename(columns={k: L(f"brd.col.{k}") for k in r.points.columns}).round(4),
                     width="stretch", hide_index=True)
        pooled = r.pooled.assign(estimator=[L(f"brd.estimator.{v}") for v in r.pooled["estimator"]])
        st.dataframe(pooled.rename(columns={k: L(f"brd.col.{k}") for k in pooled.columns}).round(4),
                     width="stretch", hide_index=True)
        st.caption(F("brd.caption", truth=r.truth, h=h, cutoff=cutoff))
        st.markdown(f"**{L('brd.donut_title')}**")
        st.dataframe(r.donut.rename(columns={k: L(f"brd.col.{k}") for k in r.donut.columns}).round(4),
                     width="stretch", hide_index=True)
        st.caption(L("brd.donut_caption"))
        st.caption(L("brd.validation"))
        references_caption("boundary_rd")


def _kink_section(L) -> None:
    """Regression kink design on its own simulated benefit schedule (course lecture 17)."""
    with st.expander(L("kink.title")):
        st.caption(L("kink.intro"))
        c = st.columns(6)
        cfg = mw.KinkWorldConfig(
            effect=c[0].number_input(L("kink.effect"), -5.0, 5.0, 1.5, 0.1, key="kink_effect"),
            slope_below=c[1].number_input(L("kink.slope_below"), -2.0, 2.0, 0.8, 0.1, key="kink_below"),
            slope_above=c[2].number_input(L("kink.slope_above"), -2.0, 2.0, 0.2, 0.1, key="kink_above"),
            benefit_noise=c[3].number_input(L("kink.noise"), 0.0, 1.0, 0.0, 0.01, key="kink_noise"),
            n=int(c[4].number_input(L("kink.n"), 500, 50000, 3000, 500, key="kink_n")),
            seed=int(c[5].number_input(L("kink.seed"), 0, 10 ** 6, 42, 1, key="kink_seed")))
        try:
            df, truth, result = _kink_example(cfg)
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        fig = go.Figure()
        for column, axis, symbol in (("Y", "y", "circle"), ("B", "y2", "diamond")):
            for side, mask in enumerate((df["X"] < 0, df["X"] >= 0)):
                b = _binned(df.loc[mask, "X"], df.loc[mask, column])
                fig.add_trace(go.Scatter(x=b["x"], y=b["y"], mode="markers", yaxis=axis, name=column,
                                         marker=dict(symbol=symbol, size=8), legendgroup=column,
                                         showlegend=side == 0))
        fig.add_vline(x=0, line_dash="dash", line_color=style.MARKER)
        fig.update_layout(title=L("kink.plot_title"), xaxis_title="X", yaxis=dict(title="Y"),
                          yaxis2=dict(title="B", overlaying="y", side="right"), height=380,
                          margin=dict(t=50, b=30))
        st.plotly_chart(fig, width="stretch")
        st.dataframe(estimates_frame(result.rows, L), width="stretch", hide_index=True)
        st.caption(F("kink.truth", effect=truth["true_effect"], outcome=truth["outcome_kink"]))
        st.caption(L("kink.caption"))
        references_caption("rd_kink")


def _plots(method: str, result: MethodResult, state: dict, L) -> None:
    d = result.details
    df, m = state["df"], state["mapping"]
    truth = state["truth"] if state["source"] == "virtual" else None
    if method == "rct":
        if len(d["balance"]):
            st.plotly_chart(_balance_chart(d["balance"], [("std_diff", L("methods.treated_vs_control"))], L),
                            width="stretch")
            st.dataframe(_translated_table(d["balance"].round(4), L), width="stretch")
        st.caption(F("methods.rct_caption", dim=d["difference_in_means"], se=d["difference_in_means_se"],
                     treated=d["n_treated"], control=d["n_control"]))
        if d.get("fisher"):
            st.caption(R(fisher_message(d["fisher"])) + ". " + L("methods.rct_fisher_note"))
        _sate_section(state, L)
        _moderation_section(state, L)
        _mediation_section(L)
        _mech_section(L)
        _mdes_section(L)
        _iot_section(L)
        _design_section(L)
        _factorial_section(L)
        _cluster_pairs_section(L)
        _css_section(L)
        _samp_section(L)
        _omni_section(L)
        _design_ext_section(L)
        _interference_section(L)
        _spatial_section(L)
        _contagion_section(L)
        _missing_section(L)
        _attrition_section(L)
        _dsamp_section(L)
        _heck_section(L)
        _admin_section(L)
        _imarg_section(L)
    elif method == "matching":
        c1, c2 = st.columns(2)
        ps = d["propensity"]
        fig = go.Figure()
        for flag, name in ((1, L("methods.treated")), (0, L("methods.control"))):
            fig.add_trace(go.Histogram(x=ps.loc[ps["treated"] == flag, "propensity"], name=name,
                                       opacity=0.6, nbinsx=40, histnorm="probability density"))
        fig.update_layout(barmode="overlay", title=L("methods.overlap_title"),
                          xaxis_title=L("methods.propensity"), height=320, margin=dict(t=50, b=30))
        c1.plotly_chart(fig, width="stretch")
        c2.plotly_chart(_balance_chart(d["balance"], [("std_diff_before", L("methods.before_matching")),
                                                      ("std_diff_after", L("methods.after_matching")),
                                                      ("std_diff_overlap", L("methods.after_overlap")),
                                                      ("std_diff_entropy", L("methods.after_entropy")),
                                                      ("std_diff_cem", L("methods.after_cem"))], L),
                        width="stretch")
        c1, c2, c3 = st.columns(3)
        c1.metric(L("methods.ipw_att"), f"{d['ipw_att']:.4f}", help=F("methods.bootstrap_se", se=d["ipw_se"], n=d["ipw_bootstrap_used"]))
        c2.metric(L("methods.naive_difference"), f"{d['naive_difference']:.4f}")
        c3.metric(L("methods.controls_used"), d["n_controls_used"])
        st.caption(F("methods.ess_caption", matched=d["ess_matched_controls"], ipw=d["ess_ipw_controls"],
                     n=d["n_control"]))
        st.caption(F("methods.cem_caption", kept=d["cem"]["n_treated_kept"], treated=d["n_treated"],
                     strata=d["cem"]["n_strata"], singletons=d["cem"]["n_singleton_strata"]))
        st.caption(R(d["notes"]))
        _mo_section(state, L)
        _minf_section(L)
        _sbw_section(L)
        _dag_section(L)
        _dc_section(L)
    elif method == "iv":
        z = m["instruments"][0]
        first = _binned(df[z], df[m["treatment"]])
        fig = go.Figure(go.Scatter(x=first["x"], y=first["y"], mode="markers+lines"))
        fig.update_layout(title=F("methods.first_stage_title", treatment=m["treatment"], instrument=z),
                          xaxis_title=z, yaxis_title=m["treatment"], height=320, margin=dict(t=50, b=30))
        c1, c2 = st.columns(2)
        c1.plotly_chart(fig, width="stretch")
        c2.plotly_chart(_comparison_chart(result, "2SLS", d["ols_estimate"], d["ols_se"], L("methods.naive_ols"),
                                          truth, L), width="stretch")
        st.caption(F("methods.iv_caption", f=d["first_stage_f"], r2=d["partial_r2"]))
        _bp_section(state, L)
        _cmp_section(state, L)
        _late_section(state, L)
        _ivx_section(L)
        _judge_section(state, L)
        _ssiv_section(L)
    elif method == "rdd":
        plot = d["plot_data"]
        cutoff, h = d["cutoff"], d["bandwidth"]
        fig = go.Figure()
        for side, mask in ((L("methods.below"), plot["x"] < cutoff), (L("methods.above"), plot["x"] >= cutoff)):
            b = _binned(plot.loc[mask, "x"], plot.loc[mask, "y"])
            fig.add_trace(go.Scatter(x=b["x"], y=b["y"], mode="markers", marker=dict(size=8),
                                     name=F("methods.binned_means", side=side)))
        for key, lo, hi in (("fit_left", cutoff - h, cutoff), ("fit_right", cutoff, cutoff + h)):
            xs = np.linspace(lo, hi, 50)
            fit = d[key]
            fig.add_trace(go.Scatter(x=xs, y=fit["intercept"] + fit["slope"] * (xs - cutoff), mode="lines",
                                     line=dict(width=3), name=L("methods.local_linear_fit"),
                                     showlegend=key == "fit_left"))
        fig.add_vline(x=cutoff, line_dash="dash", line_color=style.MARKER, annotation_text=L("methods.cutoff"))
        fig.update_layout(title=L("methods.rdd_title"), xaxis_title=m["running"], yaxis_title=m["outcome"],
                          height=420, margin=dict(t=50, b=30))
        st.plotly_chart(fig, width="stretch")
        st.markdown(f"**{L('methods.bandwidth_sensitivity')}**")
        st.dataframe(_translated_table(d["sensitivity"].round(4), L), width="stretch")
        man = d["manipulation"]
        rule = L("methods.rule_user") if d["bandwidth_rule"] == "user" else d["bandwidth_rule"]
        st.caption(F("methods.rdd_caption", rule=rule, test=Msg(f"test.{man['test']}"), below=man["count_below"],
                     above=man["count_above"], p=man["p_value"], notes=R(d["notes"])))
        rb = d["robust"]
        st.caption(F("methods.rdd_robust_caption", estimate=rb["estimate_bc"], se=rb["se"], lo=rb["ci_low"],
                     hi=rb["ci_high"], p=rb["p_value"]))
        if d["first_stage"] is not None:
            fs = d["first_stage"]
            st.caption(F("methods.rdd_first_stage_caption", jump=fs["jump"], se=fs["se"], f=fs["f"]))
        _rdd_d_section(d, L)
        _kink_section(L)
        _boundary_section(L)
    elif method == "synthetic_control":
        paths, tp = d["paths"], d["treatment_period"]
        c1, c2 = st.columns(2)
        fig = go.Figure([go.Scatter(x=paths["period"], y=paths["treated"], name=str(d["treated_unit"])),
                         go.Scatter(x=paths["period"], y=paths["synthetic"], name=L("methods.synthetic"),
                                    line=dict(dash="dash"))])
        fig.add_vline(x=tp - 0.5, line_dash="dot", line_color=style.MARKER, annotation_text=L("common.treatment"))
        fig.update_layout(title=L("methods.sc_paths_title"), height=360, margin=dict(t=50, b=30))
        c1.plotly_chart(fig, width="stretch")
        fig = go.Figure()
        for donor, gaps in d["placebo_gaps"].items():
            fig.add_trace(go.Scatter(x=paths["period"], y=gaps, mode="lines", name=str(donor), showlegend=False,
                                     line=dict(color=style.MUTED, width=1), opacity=0.5))
        fig.add_trace(go.Scatter(x=paths["period"], y=paths["gap"], name=L("methods.treated_gap"),
                                 line=dict(color=style.PRIMARY, width=3)))
        fig.add_vline(x=tp - 0.5, line_dash="dot", line_color=style.MARKER)
        fig.update_layout(title=L("methods.sc_gaps_title"), height=360, margin=dict(t=50, b=30))
        c2.plotly_chart(fig, width="stretch")
        st.markdown(f"**{L('methods.donor_weights')}**")
        st.dataframe(_translated_table(d["weights"][d["weights"]["weight"] > 1e-3].round(4), L), width="stretch")
        st.caption(F("methods.sc_caption", pre=d["pre_rmspe"], ratio=d["rmspe_ratio"], units=d["n_donors"] + 1))
        if d.get("factor_models"):
            st.caption(L("methods.sc_factor_caption"))
        if d["predictors"] is not None:
            st.markdown(f"**{L('methods.sc_predictors_title')}**")
            st.dataframe(_translated_table(d["predictors"].round(4), L), width="stretch")
            st.caption(L("methods.sc_predictors_caption"))
        _conformal_section(state, d, L)
        _scpi_section(state, d, L)
        _scr_section(state, d, L)
    elif method == "dml":
        st.plotly_chart(_comparison_chart(result, "DML", d["ols_estimate"], d["ols_se"],
                                          L("methods.naive_ols_linear"), truth, L), width="stretch")
        c1, c2 = st.columns(2)
        c1.metric(L("methods.r2_outcome"), f"{d['r2_outcome']:.3f}")
        c2.metric(L("methods.r2_treatment"), f"{d['r2_treatment']:.3f}")
        st.caption(F("methods.dml_caption", folds=d["n_folds"], learner=d["learner"]))
        if d.get("aipw"):
            a = d["aipw"]
            c1, c2 = st.columns(2)
            c1.metric(L("methods.aipw_ate"), f"{a['estimate']:.4f}", help=F("methods.its_se", se=a["se"]))
            c2.metric(L("common.ci95"), f"[{a['ci_low']:.3f}, {a['ci_high']:.3f}]")
            st.caption(F("methods.aipw_caption", clipped=a["n_clipped"], lo=a["propensity_range"][0],
                         hi=a["propensity_range"][1]))
        _dmlb_section(L)
    elif method == "its":
        paths, tp = d["paths"], d["treatment_period"]
        pre, post = paths[paths["post"] == 0], paths[paths["post"] == 1]
        fig = go.Figure([
            go.Scatter(x=paths["period"], y=paths["observed"], mode="markers", name=L("methods.its_observed"),
                       marker=dict(color=style.MUTED, size=7)),
            go.Scatter(x=pre["period"], y=pre["fitted"], mode="lines", name=L("methods.its_pre_trend"),
                       line=dict(color=style.PRIMARY, width=3)),
            go.Scatter(x=post["period"], y=post["fitted"], mode="lines", name=L("methods.its_post_fit"),
                       line=dict(color=style.PRIMARY, width=3)),
            go.Scatter(x=post["period"], y=post["counterfactual"], mode="lines", name=L("methods.its_counterfactual"),
                       line=dict(color=style.PRIMARY, width=2, dash="dash")),
        ])
        fig.add_vline(x=tp - 0.5, line_dash="dot", line_color=style.MARKER, annotation_text=L("common.treatment"))
        fig.update_layout(title=L("methods.its_title"), xaxis_title=L("common.period"), height=380,
                          margin=dict(t=50, b=30))
        st.plotly_chart(fig, width="stretch")
        lc, sc, pw = d["level_change"], d["slope_change"], d["prais_winsten"]
        c1, c2, c3 = st.columns(3)
        c1.metric(L("methods.its_level"), f"{lc['estimate']:.4f}", help=F("methods.its_se", se=lc["se"]))
        c2.metric(L("methods.its_slope"), f"{sc['estimate']:.4f}", help=F("methods.its_se", se=sc["se"]))
        c3.metric(L("methods.its_pw"), f"{pw['estimate']:.4f}", help=F("methods.its_se", se=pw["se"]))
        bt = d["bootstrap"]
        st.caption(F("methods.its_caption", pre=d["n_pre"], post=d["n_post"], lags=d["lags"], dof=d["dof"],
                     draws=bt["draws"], rho_b=bt["rho_reml"], q=bt["critical_value"],
                     q_t=d["t_interval"]["critical_value"],
                     lo=pw["ci_low"], hi=pw["ci_high"], rho=pw["rho"], dw=d["durbin_watson"]))
        st.caption(R(d["notes"]))


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------
def render(L) -> None:
    st.title(L("nav.methods"))
    st.caption(L("methods.intro"))

    method = st.selectbox(L("methods.choose"), list(METHODS), format_func=lambda k: L(f"method.{k}"),
                          key="methods_choice")
    spec = METHODS[method]
    state = _state(method)
    st.info(f"**{L('methods.assumption')}:** {L(f'methods.assumption.{method}')}")
    references_caption(method)

    if method == "rdd":
        # Streamlit drops a widget's key when its page is left: restore the choice
        # from the method's own options, or it would silently revert to conventional.
        if "mw_rdd_inference" not in st.session_state:
            st.session_state["mw_rdd_inference"] = (state["options"] or {}).get("inference", APP_INFERENCE)
        inference = st.radio(L("methods.rdd_inference"), list(INFERENCES), horizontal=True, key="mw_rdd_inference",
                             format_func=lambda v: L(f"methods.rdd_inference.{v}"))
        if state["options"] and state["options"].get("inference", APP_INFERENCE) != inference:
            state["options"] = {**state["options"], "inference": inference}
            state.update(result=None, stress=None, mc=None)       # results belong to the other inference

    source = st.radio(L("methods.source"), ["virtual", "upload"], horizontal=True, key=f"mw_{method}_source",
                      format_func=lambda s: L("methods.source_virtual") if s == "virtual" else L("methods.source_upload"))
    if source == "virtual":
        _virtual_world_inputs(method, spec, state, L)
    else:
        _upload_inputs(method, state, L)

    if state["df"] is None or state["source"] != source:
        return
    with st.expander(F("methods.preview", rows=len(state["df"]))):
        st.dataframe(state["df"].head(20), width="stretch")

    _slow_warning("methods.slow_estimate", _estimate_seconds(method, state["df"], state["mapping"]))
    if st.button(L("methods.estimate"), icon=":material/play_arrow:", type="primary", key=f"mw_{method}_run"):
        with st.spinner(L("methods.estimating")):
            try:
                state.update(result=run_method(method, state["df"], state["mapping"], state["options"]),
                             error=None, stress=None)
            except LocalizedError as exc:
                state.update(result=None, error=exc.msg)
            except Exception as exc:              # a library refusing these data
                state.update(result=None, error=Msg("methods.failed", detail=_detail(exc)))

    if state["error"]:
        st.error(R(state["error"]))
    result = state["result"]
    if result is None:
        return
    st.divider()
    _metrics(result, state["truth"] if state["source"] == "virtual" else None, L)
    _estimates_table(result, L)
    _bounds_section(result, state["truth"] if state["source"] == "virtual" else None, L)
    _family_section(result, L)
    _power_section(result, L)
    _plots(method, result, state, L)
    with st.expander(L("methods.technical_summary")):
        st.code("\n".join(R(line) for line in result.summary_lines), language="text")

    st.divider()
    tab_stress, tab_mc, tab_code = st.tabs([f":material/bolt: {L('methods.stress_title')}",
                                            f":material/casino: {L('methods.mc_title')}",
                                            f":material/code: {L('methods.code_title')}"])
    with tab_stress:
        _stress_section(method, state, result, L)
    with tab_mc:
        _monte_carlo_section(method, state, L)
    with tab_code:
        _code_section(method, state, result, L)


# --------------------------------------------------------------------------
# Break My Design, Monte Carlo and code for the six methods
# --------------------------------------------------------------------------
# Seconds per replication on the default worlds (IPW bootstrap skipped).
MC_SECONDS = {"rct": 0.01, "matching": 0.02, "iv": 0.07, "rdd": 0.01, "synthetic_control": 0.16, "dml": 4.6,
              "its": 0.03}
MC_DEFAULT_REPS = {"rct": 200, "matching": 200, "iv": 200, "rdd": 200, "synthetic_control": 100, "dml": 10,
                   "its": 500}
# Run time of one estimate where it can reach minutes, measured 2026-12-25 on an 8-core computer: power laws fitted
# on 8 full DML estimates and on 12 single synthetic control fits with covariates (an estimate makes one fit per
# unit: the treated unit and every donor as a placebo); within about 30%, one point off by a factor of 2.
SLOW_SECONDS = 60
STRESS_RERUNS = {"dml": 1, "synthetic_control": 2}      # seed-stability re-run; leave-one-out and in-time placebo
STRESS_STYLE = {"PASS": ("✓", st.success), "WARNING": ("⚠", st.warning), "N/A": ("–", st.info)}
LANGUAGES = (("python", "Python", "py"), ("r", "R", "R"), ("stata", "Stata", "do"))


def _detail(exc: Exception) -> str:
    """One line of technical detail for an unexpected library error."""
    text = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
    return f"{type(exc).__name__}: {text}"[:200] if text else type(exc).__name__


def _estimate_seconds(method: str, df: pd.DataFrame | None, mapping: dict | None) -> float | None:
    """Expected seconds of one estimate for DML and the synthetic control with covariates, else None."""
    covariates = list((mapping or {}).get("covariates") or [])
    if df is None or not covariates:
        return None
    try:
        if method == "dml":
            d = pd.to_numeric(df[mapping["treatment"]], errors="coerce").dropna()
            binary = set(np.unique(d)) <= {0.0, 1.0}
            return float(np.exp(-8.723) * len(df) ** 1.105 * len(covariates) ** 0.881 * (2.05 if binary else 1.0))
        if method == "synthetic_control":
            donors = max(int(df[mapping["unit"]].nunique()) - 1, 1)
            return float((donors + 1) * np.exp(-7.023) * donors ** 0.861 * (len(covariates) + 1) ** 2.445)
    except (KeyError, TypeError, ValueError):
        return None
    return None


def _duration(seconds: float) -> str:
    return f"{seconds / 60:.0f} min" if seconds >= 90 else f"{seconds:.0f} s"


def _slow_warning(key: str, seconds: float | None) -> None:
    if seconds is not None and seconds > SLOW_SECONDS:
        st.warning(F(key, time=_duration(seconds)), icon=":material/schedule:")


def _stress_section(method: str, state: dict, result: MethodResult, L) -> None:
    seconds = _estimate_seconds(method, state["df"], state["mapping"])
    _slow_warning("methods.slow_stress", None if seconds is None else seconds * STRESS_RERUNS.get(method, 1))
    if st.button(L("methods.stress_run"), icon=":material/bolt:", key=f"mw_{method}_stress"):
        with st.spinner(L("methods.estimating")):
            try:
                state["stress"] = run_method_stress_test(method, state["df"], state["mapping"], state["options"],
                                                         result)
            except LocalizedError as exc:
                st.error(error_text(exc))
            except Exception as exc:              # a library refusing these data
                st.error(F("methods.failed", detail=_detail(exc)))
    report = state.get("stress")
    if report is None:
        return
    for check in report.checks:
        icon, show = STRESS_STYLE[check.verdict]
        show(f"**{L(f'mcheck.{check.slug}')}** {icon} {L(f'verdict.{check.verdict}')} — {R(check.message)}")
    (st.warning if report.summary == "warning" else st.info)(L(f"break.summary.{report.summary}"))
    st.caption(F("break.summary_basis", k=report.n_computable, n=len(report.checks)))


def _size_factor(method: str, config) -> float:
    """Runtime grows roughly with the sample size relative to the default world."""
    field = {"synthetic_control": "n_donors", "its": "n_pre"}.get(method, "n")
    default = getattr(METHODS[method].config_cls(), field)
    return max(getattr(config, field) / default, 0.1)


def _monte_carlo_section(method: str, state: dict, L) -> None:
    if state["source"] != "virtual" or not state.get("config"):
        st.info(L("methods.mc_only_virtual"))
        return
    config = METHODS[method].config_cls(**state["config"])
    st.caption(F("methods.mc_intro", seed=config.seed))
    reps = int(st.number_input(L("methods.mc_reps"), min_value=2, max_value=2000, value=MC_DEFAULT_REPS[method],
                               step=1, key=f"mw_{method}_mc_reps"))
    per_rep = _estimate_seconds(method, state["df"], state["mapping"])
    if per_rep is None:
        per_rep = MC_SECONDS[method] * _size_factor(method, config)
    if reps * per_rep > SLOW_SECONDS:
        _slow_warning("methods.slow_mc", reps * per_rep)
    else:
        st.caption(F("methods.mc_time", seconds=reps * per_rep))
    if st.button(L("methods.mc_run"), icon=":material/casino:", key=f"mw_{method}_mc_run"):
        bar = st.progress(0.0)
        try:
            extra = {"inference": state["options"].get("inference", APP_INFERENCE)} if method == "rdd" else None
            state["mc"] = run_method_monte_carlo(method, config, n_reps=reps, base_seed=config.seed,
                                                 progress=lambda done, total: bar.progress(done / total),
                                                 extra_options=extra)
        except LocalizedError as exc:
            st.error(error_text(exc))
    mc = state.get("mc")
    if mc is None:
        return
    st.success(F("methods.mc_done", reps=mc.n_reps, failed=mc.n_failed))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(L("common.bias"), f"{mc.bias:+.4f}")
    c2.metric(L("common.rmse"), f"{mc.rmse:.4f}")
    c3.metric(L("common.coverage"), "—" if mc.coverage is None else f"{mc.coverage:.1%}")
    c4.metric(L("methods.mc_rejection"), f"{mc.rejection_rate:.1%}")
    c1, c2, c3 = st.columns(3)
    c1.metric(L("methods.true_effect"), f"{mc.true_effect:.4f}")
    c2.metric(L("common.ci_length"), "—" if mc.avg_ci_length is None else f"{mc.avg_ci_length:.4f}")
    c3.metric(L("methods.mc_se_ratio"), "—" if mc.se_ratio is None else f"{mc.se_ratio:.3f}")
    fig = go.Figure(go.Histogram(x=mc.estimates, nbinsx=40, name=L("common.estimate")))
    fig.add_vline(x=mc.true_effect, line_dash="dash", line_color=style.TRUTH, annotation_text=L("methods.true_effect"))
    fig.update_layout(title=L("methods.mc_hist"), xaxis_title=L("methods.effect"), height=320,
                      margin=dict(t=50, b=30))
    st.plotly_chart(fig, width="stretch")


def _code_section(method: str, state: dict, result: MethodResult, L) -> None:
    st.caption(L("methods.code_caption"))
    path = st.text_input(L("code.data_path"), value=f"{method}.csv", key=f"mw_{method}_code_path")
    code = generate_method_code(method, state["mapping"],
                                code_options(method, state["df"], state["mapping"], state["options"], result),
                                data_path=path, lang=st.session_state.lang)
    st.download_button(F("code.download", language="CSV"), state["df"].to_csv(index=False), path,
                       key=f"mw_{method}_code_csv")
    for tab, (language, label, ext) in zip(st.tabs([label for _, label, _ in LANGUAGES]), LANGUAGES):
        with tab:
            st.code(code[language], language=language)
            st.download_button(F("code.download", language=label), code[language], f"causal_lab_{method}.{ext}",
                               key=f"mw_{method}_code_{language}")
