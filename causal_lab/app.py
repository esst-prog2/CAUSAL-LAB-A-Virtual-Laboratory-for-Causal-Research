"""
CAUSAL LAB — Streamlit entry point (version 1.0; see utils/reproducibility.py).

Implements the first end-to-end user journey described in the spec
(Section 54):

    research question -> diagnosis -> method recommendation ->
    virtual world / data -> estimation -> stress test -> robustness ->
    code generation

Every user-facing string goes through the i18n layer: `L(key)` for
fixed text, `F(key, **params)` for text with values, and `R(msg)` for
translatable messages produced by the engines.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

# `streamlit run causal_lab/app.py` puts only causal_lab/ on the path; the
# modules are imported as the causal_lab package, so add the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from causal_lab.causal_engine.diagnosis import DiagnosisResult, ResearchDesignInput, diagnose
from causal_lab.causal_engine.question_analysis import ESTIMAND_METHODS, STATED, analyze, form_is_default
from causal_lab.causal_engine.recommendation import (NEEDS_INFO, NOT_SUPPORTED, MethodAssessment, recommend,
                                          recommended)
from causal_lab.code_generator.generator import CodeGenParams, generate_all
from causal_lab.estimators.did import estimate_did
from causal_lab.estimators.event_study import estimate_event_study
from causal_lab.estimators.honest_did import breakdown_m, sensitivity
from causal_lab.estimators.bacon import bacon_decomposition
from causal_lab.estimators import bacon_att as batt
from causal_lab.estimators.conditional_did import conditional_did, time_invariant_covariates
from causal_lab.estimators.triple_diff import triple_difference
from causal_lab.estimators import did_bracketing as brk
from causal_lab.estimators import did_continuous as cdd
from causal_lab.estimators import did_power as dpow
from causal_lab.estimators import did_lp_etwfe as lpe
from causal_lab.estimators import pooled_sc as psc
from causal_lab.estimators import matched_did as mdid
from causal_lab.estimators.conditional_did import time_invariant_covariates as _tic
from causal_lab.estimators.factor_models import factor_row, factor_staggered
from causal_lab.estimators.imputation_did import did_m, imputation_did
from causal_lab.simulation_engine.method_worlds import DDDWorldConfig, ddd_world
from causal_lab.estimators.staggered_did import SMALL_COHORT, estimate_staggered_did
from causal_lab.estimators.sun_abraham import estimate_sun_abraham
from causal_lab.report_engine.builder import build_report
from causal_lab.report_engine.render import FORMATS, render_report, to_markdown
from causal_lab.robustness_engine.robustness import run_robustness_battery
from causal_lab.robustness_engine.stress_test import run_stress_test
from causal_lab.simulation_engine.dgp import THREAT_LEVEL_FIELDS, VirtualWorldConfig, generate
from causal_lab.simulation_engine.drawn_world import PRESETS, Drawing, expected_did, generate_drawn, preset_drawing
from causal_lab.simulation_engine.monte_carlo import run_monte_carlo
from causal_lab.ui.data_sources_page import render as render_data_sources_page
from causal_lab.ui.draw_trends import draw_trends
from causal_lab.ui.demo_page import pretest_headline, render as render_demo_page
from causal_lab.ui.replications_page import render as render_replications_page
from causal_lab.ui.methods_page import estimates_frame, render as render_methods_page
from causal_lab.estimators.common import Z_95, estimate_row
from causal_lab.ui import question_panel, style
from causal_lab.ui.page_text import F, R, error_text, references_caption
from causal_lab.ui.theory_page import render as render_theory_page
from causal_lab.ui.guide_page import render as render_guide_page
from causal_lab.utils.i18n import LocalizedError, Msg, t, tf
from causal_lab.utils.project_file import EXTENSION, apply_project, load_project, project_file_name, save_project
from causal_lab.utils import deployment, reproducibility, session_data
from causal_lab.utils.real_data import load_card_krueger
from causal_lab.utils.validation import (INDICATOR_COLUMNS, REQUIRED_COLUMNS, drop_incomplete_rows, invalid_required_columns,
                              missing_required_columns)

st.set_page_config(page_title="CAUSAL LAB", page_icon="🔬", layout="wide")

# --------------------------------------------------------------------------
# Session state initialisation
# --------------------------------------------------------------------------
if "lang" not in st.session_state:
    st.session_state.lang = "en"
if "design" not in st.session_state:
    st.session_state.design = ResearchDesignInput()
if "diagnosis" not in st.session_state:
    st.session_state.diagnosis = None
if "recommendations" not in st.session_state:
    st.session_state.recommendations = None
if "virtual_df" not in st.session_state:
    st.session_state.virtual_df = None
if "virtual_truth" not in st.session_state:
    st.session_state.virtual_truth = None
if "vw_config" not in st.session_state:
    st.session_state.vw_config = VirtualWorldConfig()
if "virtual_cfg" not in st.session_state:
    # Snapshot of the configuration that generated `virtual_df`: the
    # Virtual Lab widgets keep editing `vw_config` after generation.
    st.session_state.virtual_cfg = None
if "uploaded_df" not in st.session_state:
    st.session_state.uploaded_df = None
if "uploaded_file_id" not in st.session_state:
    st.session_state.uploaded_file_id = None
if "page" not in st.session_state:
    st.session_state.page = "dashboard"
if "connectors_enabled" not in st.session_state:
    st.session_state.connectors_enabled = False      # no network request until turned on in Settings

lang = st.session_state.lang

PAGES = [
    "dashboard", "demo", "replications", "research_question", "diagnosis", "recommendation", "method_guide",
    "virtual_lab", "data_sources", "estimation", "methods", "theory", "break_my_design",
    "robustness", "code", "report", "settings",
]
LEVELS = ["none", "low", "medium", "high", "severe"]


def L(key: str) -> str:
    return t(key, lang)


def go_to(page_id: str) -> None:
    st.session_state.page = page_id


def active_df() -> pd.DataFrame | None:
    """Whichever dataset is currently loaded: an uploaded real-world
    dataset takes priority over the simulated Virtual World data."""
    return session_data.active_data(st.session_state)


def treatment_setup(df: pd.DataFrame) -> tuple[int, bool]:
    """(treatment period, staggered?) for the active dataset."""
    return session_data.treatment_setup(st.session_state, df)


def bound(widget, key: str, current, *args, **kwargs):
    """A form widget showing a value held in an object (the design, the world's settings).

    Passing that value as the widget's default would change the widget's identity
    whenever the value changes: the next edit is then sent to the old widget and lost,
    so every second change of a field did nothing. A key keeps the identity; the value
    is written to the widget only when it changed from outside (a button, an opened
    project)."""
    state = st.session_state
    if key not in state or state.get(f"_seen_{key}") != current:
        state[key] = current
    value = widget(*args, key=key, **kwargs)
    state[f"_seen_{key}"] = value
    return value


def option_select(container, label_key: str, options: list[str], current: str) -> str:
    """Selectbox over option codes, displayed through the opt.* keys."""
    current = current if current in options else options[0]
    return bound(container.selectbox, f"form_{label_key}", current, L(label_key), options,
                 format_func=lambda o: L(f"opt.{o}"))


# Results are cached by the data's content. Bounded, so that a server used by
# many people does not keep every uploaded dataset's results in memory.
CACHE_ENTRIES = 16


@st.cache_data(show_spinner=False, max_entries=CACHE_ENTRIES)
def cached_did(df: pd.DataFrame):
    return estimate_did(df)


@st.cache_data(show_spinner=False, max_entries=CACHE_ENTRIES)
def cached_event_study(df: pd.DataFrame, fixed_treatment_period: int | None):
    return estimate_event_study(df, fixed_treatment_period=fixed_treatment_period)


@st.cache_data(show_spinner=False, max_entries=CACHE_ENTRIES)
def cached_honest(df: pd.DataFrame, treatment_period: int):
    """Rambachan-Roth sensitivity, from the units' changes relative to the period
    before treatment (estimators/honest_did.py)."""
    return sensitivity(df, int(treatment_period))


@st.cache_data(show_spinner=False, max_entries=CACHE_ENTRIES)
def cached_staggered_did(df: pd.DataFrame):
    return estimate_staggered_did(df)


@st.cache_data(show_spinner=False, max_entries=CACHE_ENTRIES)
def cached_sun_abraham(df: pd.DataFrame):
    return estimate_sun_abraham(df)


@st.cache_data(show_spinner=False, max_entries=CACHE_ENTRIES)
def cached_imputation(df: pd.DataFrame):
    return imputation_did(df)


@st.cache_data(show_spinner=False, max_entries=CACHE_ENTRIES)
def cached_did_m(df: pd.DataFrame):
    return did_m(df)


# The factor models' 200-draw unit bootstrap refits matrix completion by
# iteration in every draw: about 17 s at 30,000 unit-periods, 31 s at 60,000
# and a minute or more at 120,000 (2026-12-20). Above this size they wait for a toggle.
FACTOR_AUTO_CELLS = 30_000


@st.cache_data(show_spinner=False, max_entries=CACHE_ENTRIES)
def cached_factor_staggered(df: pd.DataFrame):
    return factor_staggered(df)


@st.cache_data(show_spinner=False, max_entries=CACHE_ENTRIES)
def cached_bacon(df: pd.DataFrame):
    return bacon_decomposition(df)


@st.cache_data(show_spinner=False, max_entries=CACHE_ENTRIES)
def cached_conditional_did(df: pd.DataFrame, treatment_period: int, covariates: tuple[str, ...]):
    return conditional_did(df, treatment_period, list(covariates))


def conditional_did_section(df: pd.DataFrame, treatment_period: int, staggered: bool, truth: dict | None) -> None:
    """DiD under parallel trends conditional on covariates (course lecture 12)."""
    st.subheader(L("cdid.title"), anchor=False)
    st.caption(L("cdid.intro"))
    if staggered:
        st.info(L("cdid.staggered_na"))
        return
    candidates = time_invariant_covariates(df)
    if not candidates:
        st.info(L("cdid.none"))
        return
    chosen = st.multiselect(L("cdid.covariates"), candidates, default=candidates, key="cdid_covariates")
    if not chosen:
        return
    try:
        out = cached_conditional_did(df, treatment_period, tuple(chosen))
    except LocalizedError as exc:
        st.error(error_text(exc))
        return
    st.dataframe(estimates_frame(out["rows"], L), width="stretch", hide_index=True)
    if truth is not None:
        st.caption(F("staggered.true_att", value=truth["true_att"]))
    st.caption(F("cdid.caption", n=out["n_units"], treated=out["n_treated"]))
    references_caption("conditional_did")


@st.cache_data(show_spinner=False, max_entries=CACHE_ENTRIES)
def cached_ddd_example(effect: float, state_trend: float, group_trend: float, seed: int):
    df, truth = ddd_world(DDDWorldConfig(effect=effect, state_trend=state_trend, group_trend=group_trend, seed=seed))
    return triple_difference(df, truth["treatment_period"])


def ddd_section() -> None:
    """Triple differences on their own simulated data (course lecture 12)."""
    with st.expander(L("ddd.title")):
        st.caption(L("ddd.intro"))
        c1, c2, c3, c4 = st.columns(4)
        effect = c1.number_input(L("ddd.effect"), -5.0, 5.0, 1.0, 0.1, key="ddd_effect")
        state_trend = c2.number_input(L("ddd.state_trend"), -1.0, 1.0, 0.1, 0.01, key="ddd_state_trend")
        group_trend = c3.number_input(L("ddd.group_trend"), -1.0, 1.0, 0.1, 0.01, key="ddd_group_trend")
        seed = int(c4.number_input(L("ddd.seed"), 0, 10 ** 6, 42, 1, key="ddd_seed"))
        out = cached_ddd_example(effect, state_trend, group_trend, seed)
        st.dataframe(estimates_frame(out["rows"], L), width="stretch", hide_index=True)
        st.caption(F("ddd.caption", df=out["n_states"] - 1))
        references_caption("triple_diff")


@st.cache_data(show_spinner=False, max_entries=CACHE_ENTRIES)
def cached_bracket_example(cfg: brk.BracketWorldConfig):
    df, truth = brk.bracket_world(cfg)
    return df, truth, brk.bracketing(df, cfg.treatment_period)


def bracket_section() -> None:
    """Bracketing with two control groups (course lecture 12; Ye et al. 2024)."""
    with st.expander(L("brk.title")):
        st.caption(L("brk.intro"))
        c = st.columns(5)
        cfg = brk.BracketWorldConfig(
            effect=c[0].number_input(L("brk.effect"), -5.0, 5.0, 1.0, 0.1, key="brk_effect"),
            exposure_treated=c[1].number_input(L("brk.exp_treated"), -3.0, 3.0, 0.3, 0.1, key="brk_et"),
            exposure_a=c[2].number_input(L("brk.exp_a"), -3.0, 3.0, 1.0, 0.1, key="brk_ea"),
            exposure_b=c[3].number_input(L("brk.exp_b"), -3.0, 3.0, -0.5, 0.1, key="brk_eb"),
            shock_sd=c[4].number_input(L("brk.shock"), 0.0, 3.0, 1.0, 0.1, key="brk_shock"),
            units=int(c[0].number_input(L("brk.units"), 5, 2000, 100, 5, key="brk_units")),
            seed=int(c[1].number_input(L("brk.seed"), 0, 10 ** 6, 42, 1, key="brk_seed")))
        try:
            df, truth, r = cached_bracket_example(cfg)
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        means = df.groupby(["group", "period"])["Y"].mean().reset_index()
        fig = go.Figure()
        for g in brk.GROUPS:
            sub = means[means["group"] == g]
            fig.add_trace(go.Scatter(x=sub["period"], y=sub["Y"] - sub["Y"].iloc[0], mode="lines+markers",
                                     name=L(f"brk.group.{g}")))
        fig.add_vline(x=cfg.treatment_period - 0.5, line_dash="dash", line_color=style.MARKER)
        fig.update_layout(title=L("brk.plot_title"), xaxis_title=L("brk.period"), height=320, margin=dict(t=50, b=30))
        st.plotly_chart(fig, width="stretch")
        est = r.estimates.assign(control=[L(f"brk.group.{g}") for g in r.estimates["control"]])
        c1, c2 = st.columns(2)
        c1.dataframe(est.rename(columns={k: L(f"brk.col.{k}") for k in est.columns}).round(4), width="stretch",
                     hide_index=True)
        if len(r.pre_checks):
            pc = r.pre_checks.rename(columns={k: L(f"brk.col.{k}") for k in r.pre_checks.columns})
            c2.dataframe(pc.round(4), width="stretch", hide_index=True)
        st.caption(F("brk.bounds", lo=r.bounds[0], hi=r.bounds[1], ci_lo=r.ci[0], ci_hi=r.ci[1]))
        st.caption(F("brk.truth", att=truth["att"], tau_a=truth["tau_a"], tau_b=truth["tau_b"])
                   + " " + (L("brk.truth_brackets") if truth["brackets"] else L("brk.truth_fails")))
        st.caption(L("brk.validation"))
        references_caption("did_bracketing")


@st.cache_data(show_spinner=False, max_entries=CACHE_ENTRIES)
def cached_cdose_example(cfg: cdd.ContinuousWorldConfig):
    df, truth = cdd.continuous_world(cfg)
    return truth, cdd.continuous_did(df["dose"], df["dY"])


def cdose_section() -> None:
    """Difference-in-differences with a continuous dose (course lecture 12; Callaway et al. 2026)."""
    with st.expander(L("cdose.title")):
        st.caption(L("cdose.intro"))
        c = st.columns(4)
        cfg = cdd.ContinuousWorldConfig(
            shape=c[0].selectbox(L("cdose.shape"), cdd.SHAPES, index=1, format_func=lambda v: L(f"cdose.shape.{v}"),
                                 key="cdose_shape"),
            scale=c[1].number_input(L("cdose.scale"), -5.0, 5.0, 1.0, 0.1, key="cdose_scale"),
            selection=c[2].number_input(L("cdose.selection"), -1.0, 1.0, 0.0, 0.1, key="cdose_sel",
                                        help=L("cdose.selection_help")),
            untreated_share=c[3].number_input(L("cdose.untreated"), 0.05, 0.95, 0.3, 0.05, key="cdose_u"),
            n=int(c[0].number_input(L("cdose.n"), 200, 50000, 2000, 100, key="cdose_n")),
            seed=int(c[1].number_input(L("cdose.seed"), 0, 10 ** 6, 42, 1, key="cdose_seed")))
        try:
            with st.spinner(L("cdose.running")):
                truth, r = cached_cdose_example(cfg)
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        fig = go.Figure()
        cv = r.curve
        fig.add_trace(go.Scatter(x=list(cv["dose"]) + list(cv["dose"][::-1]),
                                 y=list(cv["ci_high"]) + list(cv["ci_low"][::-1]), fill="toself", line=dict(width=0),
                                 opacity=0.25, name=L("cdose.band")))
        fig.add_trace(go.Scatter(x=cv["dose"], y=cv["att"], mode="lines", name=L("cdose.spline")))
        fig.add_trace(go.Scatter(x=r.bins["dose_mean"], y=r.bins["att"], mode="markers",
                                 error_y=dict(type="data", array=Z_95 * r.bins["se"]), name=L("cdose.bins")))
        fig.add_trace(go.Scatter(x=truth["grid"], y=truth["att_dd"], mode="lines", line=dict(dash="dash"),
                                 name=L("cdose.true_att")))
        fig.add_trace(go.Scatter(x=truth["grid"], y=truth["ate_d"], mode="lines", line=dict(dash="dot"),
                                 name=L("cdose.true_ate")))
        fig.update_layout(title=L("cdose.plot_title"), xaxis_title=L("cdose.dose"), height=360,
                          margin=dict(t=50, b=30))
        st.plotly_chart(fig, width="stretch")
        s = r.summary.assign(quantity=[L(f"cdose.quantity.{q}") for q in r.summary["quantity"]])
        st.dataframe(s.rename(columns={k: L(f"cdose.col.{k}") for k in s.columns}).round(4), width="stretch",
                     hide_index=True)
        st.caption(F("cdose.caption", treated=r.n_treated, untreated=r.n_untreated))
        st.caption(F("cdose.truth", att_o=truth["att_o"], slope=truth["acrt_o_slope"], causal=truth["acrt_o_causal"]))
        st.caption(L("cdose.validation"))
        references_caption("did_continuous")


@st.cache_data(show_spinner=False, max_entries=CACHE_ENTRIES)
def cached_did_power(cfg: dpow.DidPowerConfig):
    return dpow.simulate(cfg), dpow.design_table(cfg)


def did_power_section() -> None:
    """Power of a DiD design with serially correlated errors (course lecture 12)."""
    with st.expander(L("dpow.title")):
        st.caption(L("dpow.intro"))
        c = st.columns(4)
        cfg = dpow.DidPowerConfig(
            units=int(c[0].number_input(L("dpow.units"), 4, 5000, 50, 1, key="dpow_n")),
            treated_share=c[1].number_input(L("dpow.treated_share"), 0.05, 0.95, 0.5, 0.05, key="dpow_p"),
            pre_periods=int(c[2].number_input(L("dpow.pre"), 1, 50, 5, 1, key="dpow_m")),
            post_periods=int(c[3].number_input(L("dpow.post"), 1, 50, 5, 1, key="dpow_r")),
            sd=c[0].number_input(L("dpow.sd"), 0.01, 100.0, 1.0, 0.1, key="dpow_sd"),
            rho=c[1].number_input(L("dpow.rho"), -0.95, 0.99, 0.5, 0.05, key="dpow_rho",
                                  help=L("dpow.rho_help")),
            effect=c[2].number_input(L("dpow.effect"), -100.0, 100.0, 0.3, 0.05, key="dpow_effect"),
            power=c[3].number_input(L("dpow.target_power"), 0.5, 0.99, 0.8, 0.05, key="dpow_power"),
            sims=int(c[0].number_input(L("dpow.sims"), 100, 5000, 500, 100, key="dpow_sims")),
            seed=int(c[1].number_input(L("dpow.seed"), 0, 10 ** 6, 42, 1, key="dpow_seed")))
        try:
            with st.spinner(L("dpow.running")):
                r, table = cached_did_power(cfg)
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        a = dict(zip(r.analytic["quantity"], r.analytic["value"]))
        m = st.columns(3)
        m[0].metric(L("dpow.mde"), f"{a['mde']:.3f}", help=F("dpow.mde_independent", v=a["mde_independent"]))
        m[1].metric(L("dpow.power"), f"{a['power']:.1%}", help=F("dpow.power_independent", v=a["power_independent"]))
        m[2].metric(L("dpow.se"), f"{a['se']:.4f}", help=F("dpow.se_sim", v=r.sd_estimate))
        top = max(3 * a["mde"], 1.5 * abs(cfg.effect))
        grid = [top * k / 79 for k in range(80)]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=grid, y=dpow.power_at(grid, a["se"], cfg.alpha), mode="lines",
                                 name=F("dpow.curve_rho", rho=cfg.rho)))
        fig.add_trace(go.Scatter(x=grid, y=dpow.power_at(grid, a["se_independent"], cfg.alpha), mode="lines",
                                 line=dict(dash="dash"), name=L("dpow.curve_independent")))
        fig.add_hline(y=cfg.power, line_dash="dot")
        fig.update_layout(title=L("dpow.plot_title"), xaxis_title=L("dpow.effect"), yaxis_title=L("dpow.power"),
                          yaxis_range=[0, 1], height=340, margin=dict(t=50, b=30))
        st.plotly_chart(fig, width="stretch")
        s = r.simulation.assign(method=[L(f"dpow.method.{v}") for v in r.simulation["method"]])
        st.dataframe(s.rename(columns={k: L(f"dpow.col.{k}") for k in s.columns}).round(4), width="stretch",
                     hide_index=True)
        st.caption(F("dpow.sim_caption", sims=cfg.sims, n1=r.n_treated, n0=r.n_control, effect=cfg.effect))
        st.markdown(f"**{L('dpow.table_title')}**")
        st.dataframe(table.rename(columns={k: L(f"dpow.col.{k}") for k in table.columns}).round(3),
                     width="stretch", hide_index=True)
        st.caption(L("dpow.table_caption"))
        st.caption(L("dpow.validation"))
        references_caption("did_power")


@st.cache_data(show_spinner=False, max_entries=CACHE_ENTRIES)
def cached_etwfe(df: pd.DataFrame):
    return lpe.etwfe(df)


@st.cache_data(show_spinner=False, max_entries=CACHE_ENTRIES)
def cached_lp_vw(df: pd.DataFrame):
    return lpe.lp_did(df)


@st.cache_data(show_spinner=False, max_entries=CACHE_ENTRIES)
def cached_lp_rw(df: pd.DataFrame):
    return lpe.lp_did(df, reweight=True)


@st.cache_data(show_spinner=False, max_entries=CACHE_ENTRIES)
def cached_homogeneity(df: pd.DataFrame):
    return lpe.cohort_homogeneity_test(df)


def hte_test_section(df: pd.DataFrame) -> None:
    """Lal's F-test of cohort homogeneity and the TWFE / imputation comparison (course lecture 13)."""
    with st.expander(L("hte.title")):
        st.caption(L("hte.intro"))
        try:
            r = cached_homogeneity(df)
        except LocalizedError as exc:
            st.caption(error_text(exc))
            r = None
        if r is not None:
            _hte_output(df, r)
        st.caption(L("hte.chiu"))
        st.caption(L("hte.validation"))
        references_caption("did_hte_test")


def _hte_output(df: pd.DataFrame, r) -> None:
    st.markdown(F("hte.result", f=r.f, q=r.df[0], d=r.df[1], p=r.p_value))
    st.caption(L("hte.reject") if r.p_value < 0.05 else L("hte.no_reject"))
    fig = go.Figure()
    for c, grp in r.cells.groupby("cohort"):
        fig.add_trace(go.Scatter(x=grp["rel_period"], y=grp["estimate"], mode="markers+lines",
                                 error_y=dict(type="data", array=Z_95 * grp["se"]),
                                 name=F("hte.series.cohort", g=c)))
    common = r.cells.drop_duplicates("rel_period").sort_values("rel_period")
    fig.add_trace(go.Scatter(x=common["rel_period"], y=common["common"], mode="lines",
                             line=dict(color="black", dash="dash"), name=L("hte.series.common")))
    fig.update_layout(xaxis_title=L("event_study.x_axis"), yaxis_title=L("event_study.y_axis"), height=360)
    st.plotly_chart(fig, width="stretch")
    cells_table = r.cells.rename(columns={k: L(f"hte.col.{k}") for k in r.cells.columns})
    st.dataframe(cells_table.round(4), width="stretch", hide_index=True)
    try:
        tw, im = cached_did(df), cached_imputation(df)
        st.caption(F("hte.compare", tw=tw.att, tw_se=tw.se, im=im.att, im_se=im.se,
                     ratio=im.att / tw.att if tw.att else float("nan"),
                     se_ratio=im.se / tw.se if tw.se else float("nan")))
    except LocalizedError as exc:
        st.caption(error_text(exc))


@st.cache_data(show_spinner=False, max_entries=CACHE_ENTRIES)
def cached_pooled_sc(df: pd.DataFrame, lags: int, horizons: int, intercept: bool):
    return psc.pooled_sc(df, lags=lags, horizons=horizons, intercept=intercept)


@st.cache_data(show_spinner=False, max_entries=CACHE_ENTRIES)
def cached_pooled_world(cfg: psc.PooledWorldConfig, lags: int, intercept: bool):
    df, truth = psc.pooled_world(cfg)
    return psc.pooled_sc(df, lags=lags, horizons=4, intercept=intercept), truth


def _pooled_sc_output(r, truth=None) -> None:
    tab = r.table.assign(estimator=[L(f"psc.est.{e}") for e in r.table["estimator"]])
    st.dataframe(tab.rename(columns={k: L(f"psc.col.{k}") for k in tab.columns}).round(4), width="stretch",
                 hide_index=True)
    st.caption(F("psc.summary", j=r.n_treated, lags=r.lags, nu=r.nu_default))
    if truth is not None:
        st.caption(F("psc.truth", truth=truth))
    c1, c2 = st.columns(2)
    fig = go.Figure()
    for name, grp in r.event.groupby("estimator", sort=False):
        fig.add_trace(go.Scatter(x=grp["k"], y=grp["estimate"], mode="markers+lines", name=L(f"psc.est.{name}"),
                                 error_y=dict(type="data", array=Z_95 * grp["se"].fillna(0))))
    fig.update_layout(xaxis_title=L("event_study.x_axis"), yaxis_title=L("event_study.y_axis"), height=340,
                      legend=dict(orientation="h", y=-0.3), margin=dict(t=20))
    c1.plotly_chart(fig, width="stretch")
    fr = go.Figure(go.Scatter(x=r.frontier["q_sep"], y=r.frontier["q_pool"], mode="markers+lines+text",
                              text=[f"{v:.1f}" for v in r.frontier["nu"]], textposition="top right"))
    fr.update_layout(xaxis_title=L("psc.frontier_x"), yaxis_title=L("psc.frontier_y"), height=340,
                     margin=dict(t=20))
    c2.plotly_chart(fr, width="stretch")


def pooled_sc_section(df: pd.DataFrame) -> None:
    """Partially pooled synthetic control for staggered adoption (course lecture 15)."""
    with st.expander(L("psc.title")):
        st.caption(L("psc.intro"))
        c = st.columns(3)
        lags = int(c[0].number_input(L("psc.lags"), 2, 30, 6, 1, key="psc_lags", help=L("psc.lags_help")))
        horizons = int(c[1].number_input(L("psc.horizons"), 0, 10, 3, 1, key="psc_h"))
        intercept = c[2].checkbox(L("psc.intercept"), True, key="psc_int", help=L("psc.intercept_help"))
        if not st.toggle(L("psc.run"), False, key="psc_run", help=L("psc.run_help")):
            st.caption(L("psc.validation"))
            references_caption("pooled_sc")
            return
        st.markdown(f"**{L('psc.data_title')}**")
        try:
            with st.spinner(L("psc.running")):
                _pooled_sc_output(cached_pooled_sc(df, lags, horizons, intercept))
        except LocalizedError as exc:
            st.caption(error_text(exc))
        st.markdown(f"**{L('psc.world_title')}**")
        c = st.columns(4)
        cfg = psc.PooledWorldConfig(
            donors=int(c[0].number_input(L("psc.donors"), 5, 200, 40, 5, key="psc_w_n")),
            treated=int(c[1].number_input(L("psc.treated"), 2, 50, 10, 1, key="psc_w_j")),
            selection=c[2].number_input(L("psc.selection"), -3.0, 3.0, 1.0, 0.1, key="psc_w_sel",
                                        help=L("psc.selection_help")),
            noise=c[3].number_input(L("psc.noise"), 0.1, 5.0, 1.0, 0.1, key="psc_w_noise"),
            effect=c[0].number_input(L("psc.effect"), -5.0, 5.0, 1.0, 0.1, key="psc_w_eff"),
            dynamic=c[1].number_input(L("psc.dynamic"), -1.0, 1.0, 0.1, 0.05, key="psc_w_dyn"),
            seed=int(c[2].number_input(L("psc.seed"), 0, 10 ** 6, 42, 1, key="psc_w_seed")))
        try:
            with st.spinner(L("psc.running")):
                r, truth = cached_pooled_world(cfg, lags, intercept)
            _pooled_sc_output(r, truth)
        except LocalizedError as exc:
            st.error(error_text(exc))
        st.caption(L("psc.validation"))
        references_caption("pooled_sc")


def lp_etwfe_section(df: pd.DataFrame) -> None:
    """Event studies of the extended TWFE regression and of LP-DiD (course lecture 13)."""
    with st.expander(L("lpe.title")):
        st.caption(L("lpe.intro"))
        fig = go.Figure()
        tables = []
        for offset, (name, fn) in enumerate((("etwfe", cached_etwfe), ("lp_vw", cached_lp_vw), ("lp_rw", cached_lp_rw))):
            try:
                es = fn(df).event_study
            except LocalizedError as exc:
                st.caption(error_text(exc))
                continue
            fig.add_trace(go.Scatter(x=es["rel_period"] + 0.12 * offset, y=es["estimate"], mode="markers+lines",
                                     error_y=dict(type="data", array=es["ci_high"] - es["estimate"],
                                                  arrayminus=es["estimate"] - es["ci_low"]),
                                     name=L(f"lpe.series.{name}")))
            tables.append(es.assign(estimator=L(f"lpe.series.{name}")))
        if not tables:
            return
        fig.add_hline(y=0, line_dash="dot", line_color="gray")
        fig.add_vline(x=-0.5, line_dash="dash", line_color=style.MARKER)
        fig.update_layout(title=L("lpe.plot_title"), xaxis_title=L("event_study.x_axis"),
                          yaxis_title=L("event_study.y_axis"), height=380)
        st.plotly_chart(fig, width="stretch")
        table = pd.concat(tables, ignore_index=True)[["estimator", "rel_period", "estimate", "se", "ci_low", "ci_high"]]
        st.dataframe(table.rename(columns={k: L(f"lpe.col.{k}") for k in table.columns}).round(4), width="stretch",
                     hide_index=True)
        st.caption(L("lpe.validation"))
        references_caption("did_lp_etwfe")


def _panel_matrix(df: pd.DataFrame, treatment_period: int):
    wide = df.pivot_table(index="unit", columns="period", values="Y").dropna()
    periods = list(wide.columns)
    treated = df.groupby("unit")["D"].max().reindex(wide.index).to_numpy() == 1
    return wide.to_numpy(float), treated, periods.index(treatment_period) if treatment_period in periods else -1, \
        wide.index


@st.cache_data(show_spinner=False, max_entries=CACHE_ENTRIES)
def cached_matched_page(df: pd.DataFrame, treatment_period: int, covariates: tuple[str, ...], match_on: str):
    y, treated, event, units = _panel_matrix(df, treatment_period)
    x = df.groupby("unit")[list(covariates)].first().reindex(units).to_numpy(float) if covariates else None
    return mdid.matched_did(y, treated, event, x, match_on)


@st.cache_data(show_spinner=False, max_entries=CACHE_ENTRIES)
def cached_matched_world(cfg: mdid.MatchedWorldConfig):
    y, treated, x, truth = mdid.matched_world(cfg)
    return truth, {k: mdid.matched_did(y, treated, cfg.event, x, k) for k in mdid.MATCH_ON}


def _matched_report(results: dict, truth: dict | None) -> None:
    fig = go.Figure()
    rows = []
    for offset, (k, r) in enumerate(results.items()):
        es = r.event_study
        fig.add_trace(go.Scatter(x=es["rel_period"] + 0.1 * offset, y=es["estimate"], mode="markers+lines",
                                 error_y=dict(type="data", array=es["ci_high"] - es["estimate"],
                                              arrayminus=es["estimate"] - es["ci_low"]),
                                 name=L(f"mdid.match.{k}")))
        rows.append({L("mdid.col.match"): L(f"mdid.match.{k}"), L("mdid.col.att"): r.att, L("mdid.col.se"): r.att_se,
                     L("mdid.col.pre_gap"): r.pre_gap, L("mdid.col.pairs"): r.n_pairs})
    if truth is not None:
        fig.add_hline(y=truth["effect"], line_dash="dash", line_color=style.MARKER)
    fig.add_hline(y=0, line_dash="dot", line_color="gray")
    fig.update_layout(title=L("mdid.plot_title"), xaxis_title=L("event_study.x_axis"),
                      yaxis_title=L("event_study.y_axis"), height=360)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(pd.DataFrame(rows).round(4), width="stretch", hide_index=True)


def matched_did_section(df: pd.DataFrame, treatment_period: int, staggered: bool) -> None:
    """Matched DiD and regression to the mean (course lecture 13; Daw & Hatfield 2018)."""
    with st.expander(L("mdid.title")):
        st.caption(L("mdid.intro"))
        st.markdown(f"**{L('mdid.data_title')}**")
        covariates = [] if staggered else _tic(df)
        if staggered:
            st.caption(L("mdid.staggered_na"))
        else:
            results = {}
            for k in mdid.MATCH_ON:
                if k in ("covariate", "both") and not covariates:
                    continue
                try:
                    results[k] = cached_matched_page(df, treatment_period, tuple(covariates), k)
                except LocalizedError as exc:
                    st.caption(error_text(exc))
            if results:
                _matched_report(results, None)
                st.caption(F("mdid.data_caption", covariates=", ".join(covariates) or L("mdid.no_covariates")))
        st.markdown(f"**{L('mdid.world_title')}**")
        c = st.columns(4)
        cfg = mdid.MatchedWorldConfig(
            effect=c[0].number_input(L("mdid.effect"), -5.0, 5.0, 1.0, 0.1, key="mdid_effect"),
            level_gap=c[1].number_input(L("mdid.level_gap"), -3.0, 3.0, 1.0, 0.1, key="mdid_gap"),
            trend_on_x=c[2].number_input(L("mdid.trend_on_x"), -1.0, 1.0, 0.3, 0.05, key="mdid_trend"),
            rho=c[3].number_input(L("mdid.rho"), 0.0, 0.95, 0.5, 0.05, key="mdid_rho"),
            treated=int(c[0].number_input(L("mdid.treated"), 5, 1000, 100, 5, key="mdid_t")),
            controls=int(c[1].number_input(L("mdid.controls"), 5, 5000, 400, 10, key="mdid_c")),
            seed=int(c[2].number_input(L("mdid.seed"), 0, 10 ** 6, 42, 1, key="mdid_seed")))
        try:
            truth, results = cached_matched_world(cfg)
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        _matched_report(results, truth)
        st.caption(F("mdid.truth", effect=truth["effect"]))
        st.caption(L("mdid.validation"))
        references_caption("matched_did")


def bacon_section(df: pd.DataFrame) -> None:
    """Goodman-Bacon decomposition of the TWFE coefficient (course lecture 13)."""
    st.markdown(f"**{L('bacon.title')}**")
    try:
        bd = cached_bacon(df)
    except LocalizedError as exc:
        st.error(error_text(exc))
        return
    table = bd.by_kind.assign(kind=[L(f"bacon.kind.{k}") for k in bd.by_kind["kind"]])
    st.dataframe(table.rename(columns={"kind": L("bacon.col.kind"), "weight": L("bacon.col.weight"),
                                       "estimate": L("bacon.col.estimate")}).round(4),
                 width="stretch", hide_index=True)
    fig = go.Figure()
    for kind, symbol in zip(("treated_vs_never", "earlier_vs_later", "later_vs_earlier"),
                            ("circle", "triangle-up", "x")):
        part = bd.comparisons[bd.comparisons["kind"] == kind]
        if len(part):
            fig.add_trace(go.Scatter(x=part["weight"], y=part["estimate"], mode="markers",
                                     marker=dict(symbol=symbol, size=10), name=L(f"bacon.kind.{kind}")))
    fig.add_hline(y=bd.twfe, line_dash="dot", line_color="gray", annotation_text=L("staggered.twfe"))
    fig.update_layout(title=L("bacon.plot_title"), xaxis_title=L("bacon.col.weight"),
                      yaxis_title=L("bacon.col.estimate"), height=380)
    st.plotly_chart(fig, width="stretch")
    forbidden = float(bd.by_kind.loc[bd.by_kind["kind"] == "later_vs_earlier", "weight"].sum())
    st.caption(F("bacon.caption", twfe=bd.twfe, n=len(bd.comparisons), forbidden=forbidden, gap=bd.identity_gap))


@st.cache_data(show_spinner=False, max_entries=8)
def cached_bacon_att(cfg: batt.StaggerWorldConfig):
    return batt.decompose(batt.stagger_world(cfg)), batt.scenario_table(cfg)


def bacon_att_section() -> None:
    """TWFE = VWATT + VWCT - DeltaATT on a simulated staggered panel (Goodman-Bacon 2021, eq. 15)."""
    with st.expander(L("batt.title")):
        st.caption(L("batt.intro"))
        c = st.columns(4)
        cfg = batt.StaggerWorldConfig(
            n_units=int(c[0].number_input(L("batt.n_units"), 6, 3000, 90, 3, key="batt_n")),
            effect=c[1].number_input(L("batt.effect"), -10.0, 10.0, 1.0, 0.1, key="batt_eff"),
            late_ratio=c[2].number_input(L("batt.late_ratio"), -5.0, 10.0, 1.0, 0.5, key="batt_ratio"),
            growth=c[3].number_input(L("batt.growth"), -2.0, 2.0, 0.5, 0.1, key="batt_growth"),
            trend_gap=c[0].number_input(L("batt.trend_gap"), -1.0, 1.0, 0.0, 0.05, key="batt_trend"),
            noise=c[1].number_input(L("batt.noise"), 0.0, 5.0, 0.5, 0.1, key="batt_noise"),
            seed=int(c[2].number_input(L("batt.seed"), 0, 10 ** 6, 0, 1, key="batt_seed")))
        try:
            r, table = cached_bacon_att(cfg)
        except LocalizedError as exc:
            st.error(error_text(exc))
            return
        cols = {k: L(f"batt.col.{k}") for k in ("kind", "weight", "vwatt", "vwct", "delta_att", "scenario",
                                                 "twfe", "att", "gap")}
        parts = r.by_kind.assign(kind=[L(f"bacon.kind.{k}") for k in r.by_kind["kind"]])
        st.dataframe(parts.rename(columns=cols).round(4), width="stretch", hide_index=True)
        st.caption(F("batt.caption", twfe=r.twfe, vwatt=r.vwatt, vwct=r.vwct, delta=r.delta_att, att=r.att,
                     gap=r.identity_gap))
        scen = table.assign(scenario=[L(f"batt.scenario.{s}") for s in table["scenario"]])
        st.dataframe(scen.rename(columns=cols).round(4), width="stretch", hide_index=True)
        st.caption(L("batt.scenario_caption"))
        st.caption(L("batt.validation"))
        references_caption("bacon_att")


@st.cache_data(show_spinner=False, max_entries=CACHE_ENTRIES)
def cached_stress_test(df: pd.DataFrame, treatment_period: int, ids_encode_neighbourhood: bool):
    return run_stress_test(df, treatment_period=treatment_period,
                           ids_encode_neighbourhood=ids_encode_neighbourhood)


@st.cache_data(show_spinner=False, max_entries=CACHE_ENTRIES)
def cached_robustness(df: pd.DataFrame, treatment_period: int, ids_encode_neighbourhood: bool):
    return run_robustness_battery(df, treatment_period=treatment_period,
                                  ids_encode_neighbourhood=ids_encode_neighbourhood)


def open_project_from_upload() -> None:
    """File-uploader callback: replace the session by the opened project.
    Runs before the script, so the page and language can still be set."""
    uploaded = st.session_state.get("project_upload")
    if uploaded is None:
        return
    try:
        state = load_project(uploaded.getvalue())
    except LocalizedError as exc:
        st.session_state.project_message = ("error", R(exc.msg))
        return
    apply_project(st.session_state, state)
    st.session_state.page = "settings"
    st.session_state.project_message = ("ok", tf("project.opened", state["lang"], name=uploaded.name))


def ids_encode_neighbourhood() -> bool:
    """Unit ids encode a neighbourhood only in a generated Virtual World."""
    return session_data.ids_encode_neighbourhood(st.session_state)


def use_card_krueger() -> None:
    """Make the Card & Krueger (1994) data shipped with the app the active dataset."""
    st.session_state.uploaded_df = load_card_krueger()
    st.session_state.uploaded_file_id = "card_krueger_1994"
    st.session_state.virtual_df = None
    st.session_state.virtual_truth = None
    st.session_state.virtual_cfg = None


def render_parametric_world(cfg: VirtualWorldConfig) -> None:
    """Virtual Lab: a world set by its parameters and its causal threats."""
    st.subheader(L("virtual.threats"))

    def threat(container, key: str, value: str) -> str:
        return bound(container.select_slider, f"world_{key}", value, L(f"threat.{key}"), LEVELS,
                     format_func=lambda v: L(f"intensity.{v}"))

    c1, c2, c3 = st.columns(3)
    cfg.confounding = threat(c1, "confounding", cfg.confounding)
    cfg.spillovers = threat(c2, "spillovers", cfg.spillovers)
    cfg.serial_correlation = threat(c3, "serial_correlation", cfg.serial_correlation)
    c1, c2, c3 = st.columns(3)
    cfg.treatment_heterogeneity = threat(c1, "treatment_heterogeneity", cfg.treatment_heterogeneity)
    cfg.differential_trend = threat(c2, "differential_trend", cfg.differential_trend)
    cfg.anticipation = threat(c3, "anticipation", cfg.anticipation)
    c1, c2, c3 = st.columns(3)
    cfg.dynamic_effects = threat(c1, "dynamic_effects", cfg.dynamic_effects)
    cfg.staggered_adoption = bound(c2.checkbox, "world_staggered", cfg.staggered_adoption, L("threat.staggered_adoption"))
    cfg.seed = int(bound(c3.number_input, "world_seed", cfg.seed or 42, L("common.seed"), min_value=0, step=1))

    st.session_state.vw_config = cfg

    if st.button(L("virtual.generate"), icon=":material/play_arrow:", type="primary"):
        df, truth = generate(cfg)
        st.session_state.virtual_df = df
        st.session_state.virtual_truth = truth
        st.session_state.virtual_cfg = replace(cfg)
        st.session_state.uploaded_df = None
        st.success(F("virtual.generated", units=cfg.n_units, periods=cfg.n_periods, rows=len(df),
                     att=truth["true_att"]))


def render_drawn_world(cfg: VirtualWorldConfig) -> None:
    """Virtual Lab, teaching mode: the student draws the average trends of both
    groups and the treated group's counterfactual; the panel follows the drawing
    and its true effect is the gap drawn (simulation_engine.drawn_world)."""
    state = st.session_state
    st.subheader(L("drawn.title"))
    st.caption(L("drawn.intro"))
    n, tp = cfg.n_periods, cfg.treatment_period

    def replace_drawing(drawing: Drawing) -> None:
        # A new version: the component's last stroke, made on the old drawing, is then ignored.
        state.drawn_curves = drawing
        state.drawn_version = state.get("drawn_version", 0) + 1

    c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
    preset = c1.selectbox(L("drawn.preset"), PRESETS, key="drawn_preset", format_func=lambda p: L(f"drawn.preset.{p}"))
    if c2.button(L("drawn.load"), icon=":material/auto_graph:", width="stretch"):
        replace_drawing(preset_drawing(preset, n, tp))
    st.caption(L(f"drawn.lesson.{preset}"))
    drawing = state.get("drawn_curves")
    if drawing is None or len(drawing.control) != n:
        replace_drawing(preset_drawing("parallel", n, tp))
        drawing = state.drawn_curves

    active = st.segmented_control(L("drawn.curve"), ["treated", "counterfactual", "control"], key="drawn_active",
                                  default="treated", required=True, format_func=lambda c: L(f"drawn.curve.{c}"))
    truth = state.get("virtual_truth") or {}
    observed = None
    if (truth.get("drawn") and state.get("uploaded_df") is None and state.get("virtual_df") is not None
            and truth["drawing"]["control"] == list(drawing.control) and truth["drawing"]["treated"] == list(drawing.treated)):
        means = state.virtual_df.groupby(["treated_unit", "period"])["Y"].mean()
        observed = {"control": means.loc[0].round(3).tolist(), "treated": means.loc[1].round(3).tolist()}
    labels = {name: L(f"drawn.curve.{name}") for name in ("treated", "counterfactual", "control")}
    labels.update({k: L(f"drawn.{k}") for k in ("assumed", "effect", "observed", "true_att", "expected_did",
                                                 "bias", "undo", "aria")},
                  period=L("common.period"), treatment=L("common.treatment"), locale=state.get("lang", "en"))
    drawing = draw_trends(drawing, treatment_period=tp, active=active, labels=labels, key="drawn_canvas",
                          version=state.get("drawn_version", 0), observed=observed)
    state.drawn_curves = drawing

    expected = expected_did(drawing, tp)
    signed = {k: f"{(0.0 if abs(v) < 0.0005 else v):+.3f}" for k, v in expected.items()}
    parallel = abs(expected["bias"]) < 0.0005
    (st.success if parallel else st.warning)(
        F("drawn.verdict", true_att=signed["true_att"], did=signed["expected_did"], bias=signed["bias"])
        + " " + L("drawn.parallel_ok" if parallel else "drawn.parallel_broken"))

    state.vw_config = cfg
    if st.button(L("virtual.generate"), icon=":material/play_arrow:", type="primary"):
        # No threat is set in a drawn world: whatever breaks the design is in the drawing.
        drawn_cfg = replace(cfg, true_att=expected["true_att"], staggered_adoption=False,
                            **{name: "none" for name in THREAT_LEVEL_FIELDS})
        df, truth = generate_drawn(drawing, drawn_cfg)
        state.virtual_df = df
        state.virtual_truth = truth
        state.virtual_cfg = drawn_cfg
        state.uploaded_df = None
        # Rerun so the chart shows the data's group means at once; the message survives it.
        state.drawn_flash = F("drawn.generated", units=cfg.n_units, periods=n, rows=len(df), att=truth["true_att"])
        st.rerun()
    if state.get("drawn_flash"):
        st.success(state.pop("drawn_flash"))


def page_title(page_id: str) -> None:
    """Every page is titled with its name in the sidebar."""
    st.title(L(f"nav.{page_id}"))


def honest_section(df: pd.DataFrame, treatment_period: int, staggered: bool) -> None:
    """How far parallel trends may fail before the event study's conclusion changes."""
    st.subheader(L("honest.title"), anchor=False)
    st.caption(L("honest.intro"))
    if staggered:
        st.info(L("honest.staggered_na"))
        return
    try:
        table = cached_honest(df, treatment_period)
    except LocalizedError as exc:
        st.info(error_text(exc))
        return
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=table["M"], y=(table["ci_low"] + table["ci_high"]) / 2, mode="markers",
                             error_y=dict(type="data", symmetric=False,
                                          array=table["ci_high"] - (table["ci_low"] + table["ci_high"]) / 2,
                                          arrayminus=(table["ci_low"] + table["ci_high"]) / 2 - table["ci_low"]),
                             name=L("honest.interval")))
    fig.add_hline(y=0, line_dash="dot", line_color="gray")
    fig.update_layout(xaxis_title=L("honest.x_axis"), yaxis_title=L("honest.y_axis"), height=360,
                      margin=dict(t=20, b=30), showlegend=False)
    st.plotly_chart(fig, width="stretch")
    shown = table.rename(columns={"M": "M", "estimate": L("common.estimate"), "se": L("honest.se"),
                                  "max_bias": L("honest.max_bias"), "ci_low": L("honest.ci_low"),
                                  "ci_high": L("honest.ci_high")})
    st.dataframe(shown.round(4), width="stretch", hide_index=True)
    m = breakdown_m(table)
    if m is None:
        st.caption(F("honest.breakdown_none", top=float(table["M"].max())))
    elif m == 0:
        st.caption(L("honest.breakdown_zero"))
    else:
        st.caption(F("honest.breakdown", m=m))
    references_caption("honest_did")


def empty_state(message_key: str, actions: list[tuple[str, str, object]]) -> None:
    """Why the page is empty, and buttons that lead out of it: (label key, icon, on_click)."""
    st.info(L(message_key))
    cols = st.columns(3)
    for col, (label_key, icon, callback) in zip(cols, actions):
        col.button(L(label_key), icon=icon, on_click=callback, width="stretch", key=f"empty_{label_key}")


def no_dataset() -> None:
    empty_state("common.no_dataset", [
        ("empty.open_virtual_lab", style.PAGE_ICONS["virtual_lab"], lambda: go_to("virtual_lab")),
        ("empty.load_example", ":material/dataset:", use_card_krueger),
    ])


def no_design(message_key: str) -> None:
    empty_state(message_key, [("empty.open_wizard", style.PAGE_ICONS["research_question"],
                               lambda: go_to("research_question"))])

# --------------------------------------------------------------------------
# Sidebar navigation
# --------------------------------------------------------------------------
style.inject({section: L(f"nav.group.{section}") for section, _ in style.NAV_SECTIONS}, PAGES)

with st.sidebar:
    style.brand(L("app.title"), L("app.tagline"))
    st.caption(L("app.subtitle"))

    lang_choice = st.radio("Language / Langue", ["en", "fr"],
                            index=0 if lang == "en" else 1, horizontal=True,
                            label_visibility="collapsed", format_func=str.upper)
    if lang_choice != st.session_state.lang:
        st.session_state.lang = lang_choice
        st.rerun()

    # Page ids (not translated labels) are the radio values, so the
    # selected page survives a language switch and can be set by the
    # dashboard shortcuts.
    with st.container(key="nav"):
        st.radio("Navigation", PAGES, key="page", format_func=lambda p: f"{style.PAGE_ICONS[p]} {L(f'nav.{p}')}",
                 label_visibility="collapsed")
    page = st.session_state.page

    st.divider()
    if deployment.running_online():
        st.caption(f":material/public: {L('online.sidebar_note')}")
    else:
        st.caption(f":material/lock: {L('settings.local_mode_note')}")
    st.caption(F("app.author", name=reproducibility.APP_AUTHOR_NAME))

# --------------------------------------------------------------------------
# DASHBOARD
# --------------------------------------------------------------------------
if page == "dashboard":
    style.header(L("app.title"), L("app.tagline"), L("home.mission"), L("app.subtitle"))

    # The guided demo's main finding, computed from the stored simulation study.
    headline = pretest_headline()
    if headline is not None:
        style.finding(L("home.finding_title"), F("home.finding", level=L(f"intensity.{headline['level']}"),
                                                  n_pass=headline["n_pass"], reps=headline["reps"],
                                                  coverage=headline["coverage"]))
    st.button(L("home.open_demo"), icon=style.PAGE_ICONS["demo"], type="primary",
              on_click=go_to, args=("demo",))

    n_recommendations = len(st.session_state.recommendations or [])
    progress = [
        (L("home.metric.question"), bool(st.session_state.design.research_question), None),
        (L("home.metric.diagnosis"), st.session_state.diagnosis is not None, None),
        (L("home.metric.recommendations"), n_recommendations > 0, n_recommendations),
        (L("home.metric.dataset"), active_df() is not None, None),
    ]
    style.progress_cards(L("home.progress_title"), [
        (str(i), name, done,
         str(count) if count else L("home.status.done") if done else L("home.status.todo"))
        for i, (name, done, count) in enumerate(progress, start=1)])

    st.write("")
    cols = st.columns(4)
    shortcuts = (("home.start_project", "research_question"), ("home.start_experiment", "virtual_lab"),
                 ("home.diagnose", "break_my_design"), ("home.project", "settings"))
    for col, (key, target) in zip(cols, shortcuts, strict=True):
        col.button(L(key), icon=style.PAGE_ICONS[target], width="stretch", on_click=go_to, args=(target,))

    style.citation(L("home.cite_title"), reproducibility.citation())

# --------------------------------------------------------------------------
# STEP 1-5: RESEARCH QUESTION WIZARD
# --------------------------------------------------------------------------
elif page == "research_question":
    page_title("research_question")
    d = st.session_state.design

    style.wizard_step(1, 6, L("step1.title"))
    previous_question = d.research_question
    d.research_question = bound(st.text_area, "form_question", d.research_question, L("step1.question"), height=100,
                                placeholder=L("step1.placeholder"))
    if d.research_question != previous_question:
        # A stated causal aim belongs to the question it was stated for.
        d.causal_confirmed = False
        st.session_state.pop("qa_confirm_causal", None)
    # The question is analysed first: the rest of the form is checked against it.
    if d.research_question.strip():
        with st.container(border=True):
            question_panel.render(analyze(d), d, L, editable=True)

    style.wizard_step(2, 6, L("step2.title"))
    c1, c2, c3 = st.columns(3)
    d.treatment_type = option_select(c1, "wizard.treatment_type", ["binary", "continuous", "multiple"],
                                     d.treatment_type)
    d.treatment_timing = option_select(c2, "wizard.treatment_timing",
                                       ["single_date", "staggered", "continuous_time"], d.treatment_timing)
    d.assignment_mechanism = option_select(c3, "wizard.assignment_mechanism",
                                           ["random", "policy", "geographic", "self_selected", "threshold"],
                                           d.assignment_mechanism)

    style.wizard_step(3, 6, L("step3.title"))
    d.outcome_type = option_select(st, "wizard.outcome_type",
                                   ["continuous", "binary", "count", "survival", "categorical"], d.outcome_type)

    style.wizard_step(4, 6, L("step4.title"))
    d.unit_of_analysis = option_select(st, "wizard.unit_of_analysis",
                                       ["individual", "household", "firm", "municipality", "territory",
                                        "district", "country", "region", "spatial_cell", "time_series"],
                                       d.unit_of_analysis)

    style.wizard_step(5, 6, L("step5.title"))
    c1, c2 = st.columns(2)
    d.data_structure = option_select(c1, "wizard.data_structure",
                                     ["cross_section", "panel", "repeated_cross_section", "time_series",
                                      "spatial", "spatio_temporal_panel", "experimental", "survey",
                                      "administrative"], d.data_structure)
    d.has_spatial_component = bound(c2.checkbox, "form_spatial", d.has_spatial_component, L("wizard.spatial"))

    c1, c2, c3 = st.columns(3)
    d.has_pre_treatment_periods = bound(c1.checkbox, "form_has_pre", d.has_pre_treatment_periods, L("wizard.has_pre"))
    d.n_pre_periods = bound(c2.number_input, "form_n_pre", d.n_pre_periods, L("wizard.n_pre"), min_value=0,
                            disabled=not d.has_pre_treatment_periods)
    d.n_post_periods = bound(c3.number_input, "form_n_post", d.n_post_periods, L("wizard.n_post"), min_value=0)

    style.wizard_step(6, 6, L("step6.title"))
    st.caption(L("step6.intro"))
    c1, c2 = st.columns(2)
    d.has_control_group = bound(c1.checkbox, "form_control", d.has_control_group, L("wizard.control_group"))
    d.n_treated_units = option_select(c2, "wizard.n_treated", ["one", "few", "many"], d.n_treated_units)
    c1, c2 = st.columns(2)
    d.instrument = option_select(c1, "wizard.instrument", ["available", "none", "unsure"], d.instrument)
    d.confounders_observed = option_select(c2, "wizard.confounders", ["measured", "not_measured", "unsure"],
                                           d.confounders_observed)

    d.answers_confirmed = bound(st.checkbox, "form_confirmed", d.answers_confirmed, L("wizard.answers_confirmed"),
                                help=L("wizard.answers_confirmed_help"))

    st.session_state.design = d

    if st.button(L("wizard.run"), icon=":material/play_arrow:", type="primary"):
        st.session_state.diagnosis = diagnose(d)
        st.session_state.recommendations = recommend(d, st.session_state.diagnosis)
        st.session_state.diagnosed_design = replace(d)
        st.success(L("wizard.done"))
        cols = st.columns(3)
        for col, target in zip(cols, ("diagnosis", "recommendation")):
            col.button(L(f"nav.{target}"), icon=style.PAGE_ICONS[target], on_click=go_to, args=(target,),
                       width="stretch")

# --------------------------------------------------------------------------
# CAUSAL DIAGNOSIS ENGINE
# --------------------------------------------------------------------------
elif page == "diagnosis":
    page_title("diagnosis")

    if st.session_state.diagnosis is None:
        no_design("diagnosis.empty")
    else:
        diag: DiagnosisResult = st.session_state.diagnosis
        cols = st.columns(4)
        for i, (slug, level) in enumerate(diag.as_rows()):
            with cols[i % 4]:
                st.metric(L(f"diagnosis.dim.{slug}"), L(f"level.{level.value}"))

        if diag.notes:
            st.subheader(L("diagnosis.notes"))
            for note in diag.notes:
                st.warning(R(note))

# --------------------------------------------------------------------------
# METHOD RECOMMENDATION ENGINE
# --------------------------------------------------------------------------
elif page == "recommendation":
    page_title("recommendation")

    if not st.session_state.recommendations:
        no_design("recommendation.empty")
    else:
        recs: list[MethodAssessment] = st.session_state.recommendations
        best = recommended(recs)
        others = [r for r in recs if r.supported and r is not best]
        pending = [r for r in recs if r.status == NEEDS_INFO]
        ruled_out = [r for r in recs if r.status == NOT_SUPPORTED]

        def method_name(method: MethodAssessment) -> str:
            return L(f"method.{method.key}")

        def reasons(method: MethodAssessment) -> str:
            return " ".join(R(m) for m in method.unmet)

        # 1. The research question, analysed before any method.
        d = st.session_state.design
        if st.session_state.get("diagnosed_design") not in (None, d):
            st.warning(L("recommendation.stale"))
        analysis = st.session_state.diagnosis.analysis if st.session_state.diagnosis is not None else None
        with st.container(border=True):
            question_panel.render(analysis, d, L)

        # 2. The answers the recommendation rests on, so that a default answer is visible.
        st.caption(F("recommendation.based_on", assignment=L(f"opt.{d.assignment_mechanism}"),
                     data=L(f"opt.{d.data_structure}"),
                     pre=d.n_pre_periods if d.has_pre_treatment_periods else 0,
                     control=L("common.yes") if d.has_control_group else L("common.no"),
                     treated=L(f"opt.{d.n_treated_units}"), instrument=L(f"opt.{d.instrument}"),
                     confounders=L(f"opt.{d.confounders_observed}")))
        if form_is_default(d):
            st.info(L("recommendation.defaults_warning"))

        if best is None and pending:
            st.warning(f"**{L('recommendation.ask_title')}**")
            st.markdown(L("recommendation.ask_body"))
            st.markdown("\n".join(f"- **{method_name(r)}**: {reasons(r)}" for r in pending))
        elif best is None:
            st.error(f"**{L('recommendation.none_title')}**")
            st.markdown(L("recommendation.none_body"))
            st.markdown("\n".join(f"- **{method_name(r)}**: {reasons(r)}" for r in ruled_out))
        else:
            st.markdown(f"### {L('recommendation.recommended')}: {method_name(best)}")
            # The question is quoted back only when its reading leaves no doubt.
            if analysis is not None and analysis.status("treatment") == STATED and analysis.status("outcome") == STATED:
                population = analysis.elements["population"].text
                st.markdown(F("recommendation.applied", treatment=f"*{analysis.elements['treatment'].text}*",
                              outcome=f"*{analysis.elements['outcome'].text}*",
                              population=F("recommendation.applied_population", population=f"*{population}*")
                              if population else "", why=R(analysis.elements["assignment"].text)
                              if analysis.elements["assignment"].text else R(best.rationale[0])))
            st.markdown(f"**{L('recommendation.estimand')}.** {L(f'rec.{best.key}.estimand')}")
            st.markdown(f"**{L('recommendation.why')}**")
            st.markdown("\n".join(f"- {R(note)}" for note in best.rationale))
            st.markdown(f"**{L('recommendation.identification')}.** {L(f'rec.{best.key}.identification')}")
            c1, c2 = st.columns(2)
            c1.info(f"**{L('recommendation.assumptions')}.** {L(f'rec.{best.key}.assumptions')}")
            c2.warning(f"**{L('recommendation.diagnostics')}.** {L(f'rec.{best.key}.diagnostics')}")
            st.markdown(f"**{L('recommendation.internal')}.** {L(f'rec.{best.key}.internal')}")
            st.markdown(f"**{L('recommendation.external')}.** {L(f'rec.{best.key}.external')}")
            if others or pending:
                st.markdown(f"**{L('recommendation.alternatives')}**")
                st.markdown("\n".join([f"- **{method_name(r)}**: {L(f'rec.{r.key}.when')}" for r in others]
                                       + [f"- **{method_name(r)}** ({L('recommendation.needs_info').lower()}): "
                                          f"{L(f'rec.{r.key}.when')}" for r in pending]))
            if pending:
                st.markdown(f"**{L('recommendation.details_needed')}**")
                st.markdown("\n".join(f"- {reasons(r)}" for r in pending))
            # Why not the others: a weaker argument here, missing information, failed conditions.
            lines = []
            estimand = analysis.elements["estimand"].text if analysis is not None else None
            targets = ESTIMAND_METHODS.get(getattr(estimand, "key", None))
            for r in others + pending + ruled_out:
                why = []
                if targets and r.key not in targets and r.status != NOT_SUPPORTED:
                    # It answers a different question from the one asked.
                    why.append(F("recommendation.other_estimand", estimand=L(f"rec.{r.key}.estimand").rstrip("."),
                                 asked=R(estimand).rstrip(".")))
                if r.supported:
                    why.append(L(f"rec.{r.key}.rank"))
                else:
                    why.append(reasons(r))
                if why:
                    lines.append(f"- **{method_name(r)}**: " + " ".join(why))
            if lines:
                st.markdown(f"**{L('recommendation.why_not')}**")
                st.markdown("\n".join(lines))

        supported = [r for r in recs if r.supported]
        if supported:
            st.divider()
            st.subheader(L("recommendation.all_candidates"))
            st.caption(L("recommendation.order_note"))
            for r in supported:
                with st.expander(method_name(r)):
                    for note in r.rationale:
                        st.write("— " + R(note))
                    st.caption(f"{L('recommendation.main_assumption')}: {R(r.main_assumption)}")
                    st.caption(f"{L('recommendation.main_concern')}: {R(r.main_concern)}")
                    st.caption(f"{L('recommendation.internal')}: {L(f'rec.{r.key}.internal')}")
                    st.caption(f"{L('recommendation.external')}: {L(f'rec.{r.key}.external')}")
        if best is None and pending and ruled_out:
            with st.expander(L("recommendation.ruled_out")):
                st.markdown("\n".join(f"- **{method_name(r)}**: {reasons(r)}" for r in ruled_out))

# --------------------------------------------------------------------------
# VIRTUAL WORLD
# --------------------------------------------------------------------------
elif page == "virtual_lab":
    page_title("virtual_lab")
    st.caption(L("virtual.intro"))

    # Two ways to build a world: set its parameters and threats, or draw its
    # average trends by hand (teaching mode, simulation_engine.drawn_world).
    mode = st.segmented_control(L("virtual.mode"), ["parameters", "draw"], key="world_mode", default="parameters",
                                format_func=lambda m: L(f"virtual.mode.{m}"), required=True)
    drawing_mode = mode == "draw"
    cfg = st.session_state.vw_config
    c1, c2, c3 = st.columns(3)
    cfg.n_units = bound(c1.number_input, "world_n_units", cfg.n_units, L("virtual.n_units"), 20, 2000, step=10)
    cfg.n_periods = bound(c2.number_input, "world_n_periods", cfg.n_periods, L("virtual.n_periods"), 4, 60)
    cfg.treatment_period = bound(c3.number_input, "world_treatment_period",
                                 min(max(cfg.treatment_period, 2), cfg.n_periods - 1),
                                 L("virtual.treatment_period"), 2, cfg.n_periods - 1)

    c1, c2, c3 = st.columns(3)
    cfg.share_treated = bound(c1.slider, "world_share_treated", cfg.share_treated, L("virtual.share_treated"), 0.05, 0.9)
    if drawing_mode:
        cfg.seed = int(bound(c2.number_input, "world_seed", cfg.seed or 42, L("common.seed"), min_value=0, step=1))
    else:
        cfg.true_att = bound(c2.number_input, "world_true_att", cfg.true_att, L("virtual.true_att"), step=0.1)
    cfg.noise_sd = bound(c3.number_input, "world_noise", cfg.noise_sd, L("virtual.noise"), 0.1, 5.0)

    if drawing_mode:
        render_drawn_world(cfg)
    else:
        render_parametric_world(cfg)

    st.divider()
    st.subheader(L("virtual.upload_title"))
    uploaded = st.file_uploader(L("virtual.upload_label"), type=["csv"])
    # The uploader returns the same file on every rerun: load it once per
    # file, so generating a Virtual World afterwards is not silently
    # overridden by the stale upload.
    if uploaded is not None and uploaded.file_id != st.session_state.uploaded_file_id:
        st.session_state.uploaded_file_id = uploaded.file_id
        try:
            up_df = pd.read_csv(uploaded)
        except Exception as exc:
            st.error(F("common.read_error", error=exc))
        else:
            missing = missing_required_columns(up_df)
            invalid = [] if missing else invalid_required_columns(up_df)
            n_dropped = 0
            if not (missing or invalid):
                up_df, n_dropped = drop_incomplete_rows(up_df)
            if missing:
                st.error(F("virtual.missing_columns", missing=", ".join(missing),
                           expected=", ".join(REQUIRED_COLUMNS)))
            elif invalid:
                st.error(F("virtual.invalid_columns", columns=", ".join(invalid)))
            elif up_df["D"].nunique() < 2:
                st.error(L("virtual.no_variation"))
            else:
                if n_dropped:
                    st.warning(F("virtual.dropped_incomplete", n=n_dropped))
                up_df = up_df.astype({c: int for c in INDICATOR_COLUMNS})
                st.session_state.uploaded_df = up_df
                st.session_state.virtual_df = None
                st.session_state.virtual_truth = None
                st.session_state.virtual_cfg = None
                st.success(F("virtual.loaded", rows=len(up_df), columns=", ".join(map(str, up_df.columns))))

    # Real data shipped with the app: the raw Card & Krueger file cannot go
    # through the CSV uploader (fixed-width .dat, no unit/period/D/Y columns).
    if st.button(L("virtual.load_card_krueger"), icon=":material/dataset:"):
        use_card_krueger()
        st.success(F("virtual.card_krueger_loaded", rows=len(st.session_state.uploaded_df)))

    if active_df() is not None:
        st.dataframe(active_df().head(20), width="stretch")
        st.download_button(L("virtual.download"), active_df().to_csv(index=False),
                           "causal_lab_data.csv", mime="text/csv")

    if st.session_state.virtual_df is not None:
        st.divider()
        st.subheader(L("mc.title"))
        st.caption(L("mc.caption"))
        n_reps = st.select_slider(L("mc.replications"), [100, 500, 1000, 5000], value=500)
        if st.button(L("mc.run"), icon=":material/casino:"):
            with st.spinner(L("mc.running")):
                truth = st.session_state.virtual_truth or {}
                if truth.get("drawn"):
                    # A drawn world replicates its own drawing, with the settings it was generated with.
                    drawn = Drawing(**truth["drawing"])
                    mc_cfg = st.session_state.virtual_cfg
                    summary = run_monte_carlo(mc_cfg, n_reps=n_reps, base_seed=int(mc_cfg.seed or 0),
                                              generator=lambda c: generate_drawn(drawn, c))
                else:
                    summary = run_monte_carlo(cfg, n_reps=n_reps, base_seed=int(cfg.seed or 0))
            c1, c2, c3, c4 = st.columns(4)
            c1.metric(L("mc.bias"), f"{summary.bias:+.4f}")
            c2.metric(L("mc.rmse"), f"{summary.rmse:.4f}")
            c3.metric(L("mc.coverage"), f"{summary.coverage:.0%}")
            c4.metric(L("mc.ci_length"), f"{summary.avg_ci_length:.3f}")
            fig = go.Figure(go.Histogram(x=summary.estimates, nbinsx=40))
            fig.add_vline(x=summary.true_att, line_color=style.TRUTH, line_dash="dash",
                           annotation_text=L("common.true_att"))
            fig.update_layout(title=L("mc.histogram_title"), xaxis_title=L("common.estimated_att"), height=350)
            st.plotly_chart(fig, width="stretch")

# --------------------------------------------------------------------------
# ESTIMATION
# --------------------------------------------------------------------------
elif page == "estimation":
    page_title("estimation")
    df = active_df()
    if df is None:
        no_dataset()
    else:
        treatment_period, staggered = treatment_setup(df)

        # Treated vs untreated average outcome over time (README section 3).
        means = df.groupby(["period", "treated_unit"])["Y"].mean().unstack("treated_unit")
        fig = go.Figure()
        for flag, name in ((1, L("trend.treated")), (0, L("trend.untreated"))):
            if flag in means.columns:
                fig.add_trace(go.Scatter(x=means.index, y=means[flag], mode="lines+markers", name=name))
        fig.add_vline(x=treatment_period - 0.5, line_dash="dash", line_color=style.MARKER,
                      annotation_text=L("trend.first_adoption") if staggered else L("common.treatment"))
        fig.update_layout(title=L("trend.title"), xaxis_title=L("common.period"),
                          yaxis_title=L("trend.y_axis"), height=360)
        st.plotly_chart(fig, width="stretch")

        truth = st.session_state.virtual_truth if st.session_state.uploaded_df is None else None
        tab1, tab2, tab3 = st.tabs([L("method.did"), L("method.event_study"), L("staggered.tab")])

        with tab1:
            try:
                result = cached_did(df)
            except LocalizedError as exc:
                st.error(error_text(exc))
                result = None
            if result is not None:
                c1, c2, c3 = st.columns(3)
                c1.metric(L("common.estimated_att"), f"{result.att:.4f}")
                c2.metric(L("estimation.cluster_se"), f"{result.se:.4f}")
                c3.metric(L("common.ci95"), f"[{result.ci_low:.3f}, {result.ci_high:.3f}]")
                for warning in result.warnings:
                    st.warning(R(warning))
                if result.wild_p is not None:
                    st.caption(F("estimation.wild_p", draws=result.wild_draws, p=result.wild_p, p_t=result.p_value))

                if truth is not None:
                    true_att = truth["true_att"]
                    st.markdown(f"#### {L('estimation.truth_title')}")
                    c1, c2, c3 = st.columns(3)
                    c1.metric(L("common.estimated_att"), f"{result.att:.4f}")
                    c2.metric(L("common.true_att"), f"{true_att:.4f}")
                    c3.metric(L("common.bias"), f"{result.att - true_att:+.4f}")
                if staggered:
                    st.warning(L("estimation.staggered_warning"))

                st.code(F("estimation.summary", att=result.att, se=result.se, t=result.t_stat,
                          p=result.p_value, lo=result.ci_low, hi=result.ci_high), language="text")
                references_caption("did")
                conditional_did_section(df, treatment_period, staggered, truth)
                ddd_section()
                bracket_section()
                cdose_section()
                did_power_section()
                matched_did_section(df, treatment_period, staggered)

        with tab2:
            # Staggered adoption: each unit's own adoption period is
            # inferred from D; otherwise the common treatment date is used.
            es = cached_event_study(df, None if staggered else treatment_period)
            coefs = es.coefficients
            fig = go.Figure()
            # The estimator's own intervals (Student t with G - 1 df), not +/- 1.96 SE,
            # which is narrower with few clusters.
            fig.add_trace(go.Scatter(
                x=coefs["rel_period"], y=coefs["estimate"],
                error_y=dict(type="data", array=coefs["ci_high"] - coefs["estimate"],
                             arrayminus=coefs["estimate"] - coefs["ci_low"], visible=True),
                mode="markers+lines", name=L("common.estimate")))
            fig.add_hline(y=0, line_dash="dot", line_color="gray")
            fig.add_vline(x=-0.5, line_dash="dash", line_color=style.MARKER, annotation_text=L("common.treatment"))
            fig.update_layout(title=L("event_study.title"), xaxis_title=L("event_study.x_axis"),
                              yaxis_title=L("event_study.y_axis"), height=400)
            st.plotly_chart(fig, width="stretch")
            st.caption(L("event_study.caption"))
            if pd.notna(es.pretrend_p):
                st.caption(F("event_study.joint_test", f=es.pretrend_f, q=es.pretrend_df[0], g=es.pretrend_df[1],
                             p=es.pretrend_p))
            if pd.notna(es.equivalence_bound):
                att_ref = abs(cached_did(df).att)
                st.caption(F("event_study.equivalence", c=es.equivalence_bound,
                             share=es.equivalence_bound / att_ref if att_ref > 0 else float("nan")))
            references_caption("event_study")
            honest_section(df, treatment_period, staggered)

        with tab3:
            st.caption(L("staggered.intro"))
            try:
                cs = cached_staggered_did(df)
            except LocalizedError as exc:
                st.error(error_text(exc))
                cs = None
            if cs is not None:
                c1, c2, c3 = st.columns(3)
                c1.metric(L("common.estimated_att"), f"{cs.att:.4f}")
                c2.metric(F("staggered.se_label", df=cs.df) if cs.inference == "analytic" else L("staggered.bootstrap_se"), f"{cs.se:.4f}")
                c3.metric(L("common.ci95"), f"[{cs.ci_low:.3f}, {cs.ci_high:.3f}]")
                did = cached_did(df)
                rows = [estimate_row("att", Msg("est.did_twfe"), did.att, did.se, did.ci_low, did.ci_high,
                                     did.p_value, n=did.n_units)]
                if did.wild_p is not None:
                    rows.append(estimate_row("att", Msg("est.did_twfe_wild", draws=did.wild_draws), did.att,
                                             p_value=did.wild_p, n=did.n_units))
                rows.append(estimate_row("att", Msg("est.did_cs", comparison=Msg(f"staggered.comparison.{cs.comparison}")),
                                         cs.att, cs.se, cs.ci_low, cs.ci_high, cs.p_value, n=cs.n_units))
                try:
                    sa = cached_sun_abraham(df)
                except LocalizedError as exc:
                    sa = None
                    st.caption(error_text(exc))
                if sa is not None:
                    rows.append(estimate_row("att", Msg("est.did_sa"), sa.att, sa.se, sa.ci_low, sa.ci_high,
                                             sa.p_value, n=sa.n_units))
                for fn, build in ((cached_imputation, lambda r: estimate_row(
                                      "att", Msg("est.did_imputation"), r.att, r.se, r.ci_low, r.ci_high, r.p_value,
                                      n=r.n_units)),
                                  (cached_did_m, lambda r: estimate_row(
                                      "att_switch", Msg("est.did_m"), r.estimate, r.se, r.ci_low, r.ci_high,
                                      r.p_value, n=r.n_switchers)),
                                  (cached_etwfe, lambda r: estimate_row(
                                      "att", Msg("est.did_etwfe"), r.att, r.se, r.ci_low, r.ci_high, r.p_value,
                                      n=r.n_units)),
                                  (cached_lp_vw, lambda r: estimate_row(
                                      "att_pooled", Msg("est.did_lp", pool=lpe.POOL), r.att, r.se, r.ci_low,
                                      r.ci_high, r.p_value, n=r.n_units)),
                                  (cached_lp_rw, lambda r: estimate_row(
                                      "att_pooled", Msg("est.did_lp_rw", pool=lpe.POOL), r.att, r.se, r.ci_low,
                                      r.ci_high, r.p_value, n=r.n_units))):
                    try:
                        rows.append(build(fn(df)))
                    except LocalizedError as exc:
                        st.caption(error_text(exc))
                factor_rows = {}
                if len(df) <= FACTOR_AUTO_CELLS or st.toggle(F("staggered.factor_run_large", n=len(df)),
                                                             key="factor_large"):
                    try:
                        factor_rows = cached_factor_staggered(df)
                    except LocalizedError as exc:
                        st.caption(error_text(exc))
                rows.extend(factor_row(name, r) for name, r in factor_rows.items())
                st.markdown(f"**{L('tbl.title')}**")
                st.dataframe(estimates_frame(rows, L), width="stretch", hide_index=True)
                st.caption(L("staggered.estimators_note"))
                if truth is not None:
                    st.caption(F("staggered.true_att", value=truth["true_att"]))
                st.caption(F("staggered.details", cohorts=cs.n_cohorts, units=cs.n_units,
                             comparison=L(f"staggered.comparison.{cs.comparison}")))
                references_caption("staggered")
                if cs.n_dropped:
                    st.caption(F("staggered.dropped", n=cs.n_dropped))
                if cs.n_always_treated:
                    st.caption(F("staggered.always_treated", n=cs.n_always_treated))
                if cs.min_cohort_size < SMALL_COHORT:
                    st.info(F("staggered.small_cohorts", n=cs.min_cohort_size, minimum=SMALL_COHORT, df=cs.df))
                es_cs = cs.event_study
                fig = go.Figure(go.Scatter(
                    x=es_cs["rel_period"], y=es_cs["estimate"],
                    error_y=dict(type="data", array=es_cs["ci_high"] - es_cs["estimate"], visible=True),
                    mode="markers+lines", name=L("staggered.cs")))
                if sa is not None:
                    es_sa = sa.event_study
                    fig.add_trace(go.Scatter(
                        x=es_sa["rel_period"] + 0.15, y=es_sa["estimate"],
                        error_y=dict(type="data", array=es_sa["ci_high"] - es_sa["estimate"], visible=True),
                        mode="markers+lines", line=dict(dash="dash"), name=L("staggered.sa")))
                fig.add_hline(y=0, line_dash="dot", line_color="gray")
                fig.add_vline(x=-0.5, line_dash="dash", line_color=style.MARKER, annotation_text=L("common.treatment"))
                fig.update_layout(title=L("staggered.event_title"), xaxis_title=L("event_study.x_axis"),
                                  yaxis_title=L("event_study.y_axis"), height=400)
                st.plotly_chart(fig, width="stretch")
                if sa is not None:
                    st.caption(F("staggered.sa_caption", clusters=sa.n_clusters))
                lp_etwfe_section(df)
                hte_test_section(df)
                pooled_sc_section(df)
            bacon_section(df)
            bacon_att_section()

# --------------------------------------------------------------------------
# GUIDED DEMO (simulation study and Card & Krueger replication)
# --------------------------------------------------------------------------
elif page == "demo":
    render_demo_page(L)

# --------------------------------------------------------------------------
# REPLICATIONS (Card & Krueger 1994, Dehejia & Wahba 1999, Abadie et al. 2010)
# --------------------------------------------------------------------------
elif page == "replications":
    render_replications_page(L)

# --------------------------------------------------------------------------
# CAUSAL METHODS (RCT, Matching, IV, RDD, Synthetic Control, DML)
# --------------------------------------------------------------------------
elif page == "method_guide":
    page_title("method_guide")
    render_guide_page(L, lang)

elif page == "methods":
    render_methods_page(L)

# --------------------------------------------------------------------------
# EXTERNAL DATA (DHS, WorldPop, ACLED; off until enabled in Settings)
# --------------------------------------------------------------------------
elif page == "data_sources":
    render_data_sources_page(L)

# --------------------------------------------------------------------------
# THEORETICAL MODEL (agents, equilibrium, calibration, predictions)
# --------------------------------------------------------------------------
elif page == "theory":
    render_theory_page(L)

# --------------------------------------------------------------------------
# BREAK MY DESIGN
# --------------------------------------------------------------------------
elif page == "break_my_design":
    page_title("break_my_design")
    df = active_df()
    if df is None:
        no_dataset()
    else:
        treatment_period, _ = treatment_setup(df)
        report = cached_stress_test(df, treatment_period, ids_encode_neighbourhood())

        pt = next(c for c in report.checks if c.name == "Parallel Trends")
        if pt.assessment:
            # Not rejected is not a success: the test can pass at a large bias (Guided Demo).
            {"plausible": st.info, "questionable": st.warning, "violated": st.error}[pt.assessment](
                "### " + F("break.pt_banner", assessment=L(f"assessment.{pt.assessment}")))

        st.subheader(L("break.results"))
        verdict_style = {"PASS": ("✓", st.success), "WARNING": ("⚠", st.warning), "N/A": ("–", st.info)}
        for check in report.checks:
            icon, show = verdict_style[check.verdict]
            show(f"**{L(f'check.{check.slug}')}** {icon} {L(f'verdict.{check.verdict}')} — {R(check.message)}")

        st.divider()
        st.subheader(L("break.summary_title"))
        (st.warning if report.summary == "warning" else st.info)(L(f"break.summary.{report.summary}"))
        st.caption(F("break.summary_basis", k=report.n_computable, n=len(report.checks)))
        references_caption("stress_test")

# --------------------------------------------------------------------------
# ROBUSTNESS
# --------------------------------------------------------------------------
elif page == "robustness":
    page_title("robustness")
    df = active_df()
    if df is None:
        no_dataset()
    else:
        treatment_period, _ = treatment_setup(df)
        rows = cached_robustness(df, treatment_period, ids_encode_neighbourhood())
        col_spec, col_att, col_se, col_n, col_note = (L("robustness.col.specification"), "ATT", L("common.se"),
                                                      "N", L("robustness.col.note"))
        table = pd.DataFrame([{
            col_spec: R(r.specification), col_att: round(r.att, 4),
            col_se: round(r.se, 4), col_n: r.n_obs, col_note: R(r.note),
        } for r in rows])
        # The DiD's own intervals (Student t with G - 1 df), not +/- 1.96 SE.
        hi = pd.Series([r.ci_high - r.att for r in rows]).fillna(0)
        lo = pd.Series([r.att - r.ci_low for r in rows]).fillna(0)
        st.dataframe(table, width="stretch")
        if not ids_encode_neighbourhood():
            st.caption(L("robustness.adjacent_na"))

        fig = go.Figure(go.Scatter(
            x=table[col_att], y=table[col_spec], mode="markers",
            error_x=dict(type="data", array=hi, arrayminus=lo, visible=True),
            marker=dict(size=10),
        ))
        fig.add_vline(x=rows[0].att, line_dash="dot", line_color="gray", annotation_text=L("robustness.baseline_mark"))
        fig.update_layout(height=350, xaxis_title=L("common.estimated_att"), yaxis_title="")
        st.plotly_chart(fig, width="stretch")

# --------------------------------------------------------------------------
# CODE GENERATOR
# --------------------------------------------------------------------------
elif page == "code":
    page_title("code")
    c1, c2 = st.columns(2)
    data_path = c1.text_input(L("code.data_path"), value="data.csv")
    cluster_col = c2.text_input(L("code.cluster"), value="unit")
    params = CodeGenParams(data_path=data_path, cluster_col=cluster_col)
    code = generate_all(params, lang)

    tab1, tab2, tab3 = st.tabs(["Python", "R", "Stata"])
    with tab1:
        st.code(code["python"], language="python")
        st.download_button(F("code.download", language="Python"), code["python"], "causal_lab_did.py")
    with tab2:
        st.code(code["r"], language="r")
        st.download_button(F("code.download", language="R"), code["r"], "causal_lab_did.R")
    with tab3:
        st.code(code["stata"], language="stata")
        st.download_button(F("code.download", language="Stata"), code["stata"], "causal_lab_did.do")

# --------------------------------------------------------------------------
# REPORT
# --------------------------------------------------------------------------
elif page == "report":
    page_title("report")
    st.caption(L("report.intro"))
    fmt = st.radio(L("report.format"), list(FORMATS), horizontal=True, key="report_format",
                   format_func=lambda f: L(f"report.format.{f}"))
    if st.button(L("report.generate"), icon=":material/description:", type="primary"):
        with st.spinner(L("report.generate")):
            built = build_report(st.session_state, lang)
            st.session_state.report_output = (fmt, render_report(built, fmt), to_markdown(built))
    output = st.session_state.get("report_output")
    if output is not None:
        out_fmt, content, preview = output
        extension, mime = FORMATS[out_fmt]
        st.success(F("report.ready", size=f"{len(content) / 1024:.0f}"))
        st.download_button(F("report.download", format=L(f"report.format.{out_fmt}")), content,
                           icon=":material/download:",
                           file_name=project_file_name(st.session_state).replace(EXTENSION, extension), mime=mime)
        with st.expander(L("report.preview")):
            st.markdown(preview)

# --------------------------------------------------------------------------
# SETTINGS
# --------------------------------------------------------------------------
elif page == "settings":
    page_title("settings")
    st.subheader(L("settings.language"))
    st.write(F("settings.current_language", language=st.session_state.lang.upper()))
    if deployment.running_online():
        st.warning(L("online.settings_note"))
    else:
        st.info(L("settings.local_mode_note"))
        st.caption(L("settings.build_note"))

    st.divider()
    st.subheader(L("settings.connectors"))
    # A widget's own key is dropped when its page is left, so the choice lives in
    # connectors_enabled and the toggle only mirrors it.
    st.toggle(L("settings.connectors_toggle"), value=st.session_state.connectors_enabled,
              key="connectors_toggle", on_change=lambda: st.session_state.update(
                  connectors_enabled=st.session_state.connectors_toggle))
    st.caption(L("settings.connectors_note"))

    st.divider()
    st.subheader(L("project.title"))
    st.caption(L("project.intro"))
    c1, c2 = st.columns(2)
    with c1:
        st.download_button(L("project.save"), data=save_project(st.session_state), icon=":material/save:",
                           file_name=project_file_name(st.session_state),
                           mime="application/zip", type="primary", width="stretch")
        st.caption(L("project.save_note"))
    with c2:
        st.file_uploader(L("project.open"), type=[EXTENSION.lstrip(".")], key="project_upload",
                         on_change=open_project_from_upload)
    if st.session_state.get("project_message"):
        kind, text = st.session_state.pop("project_message")
        (st.success if kind == "ok" else st.error)(text)
