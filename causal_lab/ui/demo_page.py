"""
Guided demo: the app's main claim, demonstrated as a short paper.

1. Question and design of the simulation study.
2. One world with parallel trends and one without (live, seed 42).
3. The simulation study: four threats x five levels x 1000 worlds (stored
   by spike/demo_study.py; up to 100 worlds of any cell can be re-run live
   and are checked against the stored values), judged by the author's
   decision rule (|bias| <= 10% of the effect and coverage >= 90%).
4. Replication of Card & Krueger (1994), Table 3.
5. What this does not show.

Every number on the page comes from an engine or from the stored study;
none is typed in a text. Numbers follow the interface language's
conventions (decimal comma and a space before % in French).
"""
from __future__ import annotations

from dataclasses import replace

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from causal_lab.estimators.did import estimate_did
from causal_lab.robustness_engine.stress_test import _check_parallel_trends
from causal_lab.simulation_engine.demo_study import (CARD_KRUEGER_TABLE3, LEVELS, MAX_BIAS_SHARE, MIN_COVERAGE,
                                          SUPPLEMENT_FILE, design, largest_acceptable, load_study,
                                          replicate_card_krueger, run_level, same, summarize)
from causal_lab.simulation_engine.dgp import generate
from causal_lab.ui import style
from causal_lab.ui.page_text import F, lang, references_caption
from causal_lab.utils.real_data import load_card_krueger

ONE_WORLD = 42                    # the seed of the single-world illustration (README section 1)
LIVE_CHOICES = (20, 50, 100)     # worlds to re-run live; about 1 s each on the free hosting tier


# --------------------------------------------------------------------------
# Numbers in the interface language
# --------------------------------------------------------------------------
def num(x: float, digits: int = 3, sign: bool = False) -> str:
    text = f"{x:+.{digits}f}" if sign else f"{x:.{digits}f}"
    text = text.replace("-", "−")                                     # typographic minus
    return text.replace(".", ",") if lang() == "fr" else text


def pct(x: float | None, digits: int = 1) -> str:
    if x is None:
        return "—"
    text = f"{100 * x:.{digits}f}"
    return text.replace(".", ",") + " %" if lang() == "fr" else text + "%"


# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _one_world(level: str):
    cfg = replace(design("differential_trend", level), seed=ONE_WORLD)
    df, truth = generate(cfg)
    did = estimate_did(df)
    pre = _check_parallel_trends(df, "Y", "unit", "period", "treated_unit", cfg.treatment_period)
    return truth["true_att"], did, pre


@st.cache_data(show_spinner=False)
def _study():
    return load_study()


@st.cache_data(show_spinner=False)
def _supplement_study():
    return load_study(SUPPLEMENT_FILE)


@st.cache_data(show_spinner=False)
def _replication():
    return replicate_card_krueger(load_card_krueger())


def _pretest_trap(summaries):
    """The violated pre-trend level where the most worlds pass the pre-trend test, or None."""
    violated = [s for s in summaries.values() if s.level != "none" and s.coverage_given_pass is not None]
    return max(violated, key=lambda s: s.n_pass) if violated else None


def pretest_headline() -> dict | None:
    """The demo's main finding, for the dashboard: how often a DiD whose pre-trend test
    passed covers the true effect, at the level where most worlds pass it."""
    stored = _study()
    if stored is None or "differential_trend" not in stored[1]:
        return None
    levels = stored[1]["differential_trend"]
    s = _pretest_trap({level: summarize(level, reps) for level, reps in levels.items()})
    if s is None:
        return None
    return {"level": s.level, "n_pass": s.n_pass, "reps": s.n_reps, "coverage": pct(s.coverage_given_pass)}


def render(L) -> None:
    st.title(L("nav.demo"))
    st.caption(L("demo.intro"))

    # 1. Question and design
    st.header(L("demo.s1"))
    cfg = design("differential_trend", "none")
    st.markdown(L("demo.question"))
    st.markdown(F("demo.design", units=cfg.n_units, periods=cfg.n_periods, tp=cfg.treatment_period,
                  share=pct(cfg.share_treated, 0), att=num(cfg.true_att, 2, sign=True), sd=num(cfg.noise_sd, 1)))
    st.markdown(F("demo.rule", share=pct(MAX_BIAS_SHARE, 0), tolerance=num(MAX_BIAS_SHARE * abs(cfg.true_att), 2),
                  coverage=pct(MIN_COVERAGE, 0)))

    # 2. One world each way
    st.header(L("demo.s2"))
    rows = []
    for level in ("none", "severe"):
        truth, did, pre = _one_world(level)
        ci = (f"[{num(did.ci_low)} ; {num(did.ci_high)}]" if lang() == "fr"
              else f"[{num(did.ci_low)}, {num(did.ci_high)}]")
        rows.append({L("demo.col.pretrends"): L(f"intensity.{level}"), L("common.true_att"): num(truth),
                     L("common.estimated_att"): num(did.att), L("common.ci95"): ci,
                     L("demo.col.covers"): L("common.yes") if did.ci_low <= truth <= did.ci_high else L("common.no"),
                     L("demo.col.pretest"): f"{L('verdict.' + pre.verdict)} (p = {num(pre.p_value)})"})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption(F("demo.one_world_caption", seed=ONE_WORLD))

    # 3. Simulation study
    st.header(L("demo.s3"))
    stored = _study()
    if stored is None:
        st.info(L("demo.no_study"))
    else:
        meta, study = stored
        summaries = {threat: {level: summarize(level, reps) for level, reps in levels.items()}
                     for threat, levels in study.items()}
        _overview(summaries, L)
        st.caption(F("demo.provenance", reps=meta["replications_per_level"], seed=meta["seed_base"],
                     date=meta["computed_at"][:10], script=meta["script"]))
        tabs = st.tabs([L(f"demo.threat.{t}.name") for t in summaries])
        for tab, (threat, by_level) in zip(tabs, summaries.items(), strict=True):
            with tab:
                st.caption(L(f"demo.threat.{threat}.desc"))
                _study_table(by_level, L)
                _study_figure(by_level, L, threat)
                _bias_distribution(study[threat], L, threat)
                if threat == "differential_trend":
                    _reading_pretrends(by_level, L)
                else:
                    _reading_threat(by_level, L)
        st.caption(L("demo.table_note"))
        _live_rerun(study, L)
        _supplement(L)

    # 4. Replication
    st.header(L("demo.s4"))
    _replication_table(L)

    # 5. Limits
    st.header(L("demo.s5"))
    st.markdown(L("demo.limits"))
    references_caption("demo_study", "demo_replication")


def _first_failure(by_level):
    return next((by_level[lv] for lv in LEVELS if not by_level[lv].acceptable), None)


def _overview(summaries, L) -> None:
    """For each threat: up to which level the DiD meets the decision rule, and what happens beyond it."""
    rows = []
    for threat, by_level in summaries.items():
        last = largest_acceptable(by_level)
        beyond = _first_failure(by_level)
        if beyond is None:
            failure = L("demo.always_ok")
        else:
            failure = F("demo.failure_cell", level=L(f"intensity.{beyond.level}"), bias=num(beyond.bias, sign=True),
                        share=pct(beyond.bias_share, 0), coverage=pct(beyond.coverage))
        rows.append({L("demo.col.threat"): L(f"demo.threat.{threat}.name"),
                     L("demo.col.last_ok"): L(f"intensity.{last}") if last else L("demo.never"),
                     L("demo.col.first_bad"): failure})
    st.markdown(f"**{L('demo.overview_title')}**")
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def _reading_pretrends(summaries, L) -> None:
    none, high, severe = summaries["none"], summaries["high"], summaries["severe"]
    st.markdown(F("demo.reading_clean", coverage=pct(none.coverage), mcse=pct(none.coverage_mcse),
                  bias=num(none.bias, sign=True), bias_mcse=num(none.bias_mcse), rejection=pct(none.rejection),
                  false_alarm=pct(none.detection)))
    st.markdown(F("demo.reading_violated", coverage=pct(severe.coverage), bias=num(severe.bias, sign=True),
                  mean=num(severe.mean_estimate, sign=True), att=num(severe.true_att, sign=True),
                  wrong_sign=pct(severe.wrong_sign), detection=pct(severe.detection),
                  high_level=L("intensity.high"), high_detection=pct(high.detection)))
    s = _pretest_trap(summaries)
    if s is not None:
        st.markdown(F("demo.reading_pretest", level=L(f"intensity.{s.level}"), n_pass=s.n_pass, reps=s.n_reps,
                      coverage_pass=pct(s.coverage_given_pass)))


def _reading_threat(summaries, L) -> None:
    last = largest_acceptable(summaries)
    beyond = _first_failure(summaries)
    if beyond is None:
        severe = summaries["severe"]
        st.markdown(F("demo.reading_threat_all_ok", bias=num(severe.bias, sign=True),
                      share=pct(severe.bias_share, 1), coverage=pct(severe.coverage)))
        return
    key = "demo.reading_threat_bad" if last else "demo.reading_threat_never"
    st.markdown(F(key, last=L(f"intensity.{last}") if last else "", level=L(f"intensity.{beyond.level}"),
                  bias=num(beyond.bias, sign=True), share=pct(beyond.bias_share, 0),
                  coverage=pct(beyond.coverage), detection=pct(beyond.detection),
                  baseline=pct(summaries["none"].detection)))


def _supplement(L) -> None:
    """Effects that differ across units: stored apart from the four threats (demo_study.SUPPLEMENT)."""
    stored = _supplement_study()
    if stored is None:
        return
    meta, study = stored
    reps = study["unit_heterogeneity"]
    st.subheader(L("demo.supplement.title"), anchor=False)
    st.caption(L("demo.threat.unit_heterogeneity.desc"))
    by_level = {level: summarize(level, r) for level, r in reps.items()}
    _study_table(by_level, L)
    design_att = design("unit_heterogeneity", "none").true_att
    design_cov = {level: sum(x.ci_low <= design_att <= x.ci_high for x in r) / len(r) for level, r in reps.items()}
    worst = max(by_level.values(), key=lambda s: abs(s.bias))
    top = by_level[LEVELS[-1]]
    st.markdown(F("demo.supplement.reading", bias=num(worst.bias, sign=True), mcse=num(worst.bias_mcse),
                  n_ok=sum(s.acceptable for s in by_level.values()), n=len(by_level),
                  cov_top=pct(top.coverage), cov_design=pct(design_cov[LEVELS[-1]]),
                  design_att=num(design_att, 2, sign=True)))
    st.caption(F("demo.provenance", reps=meta["replications_per_level"], seed=meta["seed_base"],
                 date=meta["computed_at"][:10], script=meta["script"]))


def _study_table(summaries, L) -> None:
    # The columns the text discusses first; the rest of the Morris et al. (2019) set after them.
    rows = [{L("demo.col.level"): L(f"intensity.{s.level}"),
             L("demo.col.ok"): "✓" if s.acceptable else "✗",
             L("common.bias"): f"{num(s.bias, sign=True)} ({num(s.bias_mcse)})",
             L("demo.col.coverage"): f"{pct(s.coverage)} ({pct(s.coverage_mcse)})",
             L("demo.col.wrong_sign"): pct(s.wrong_sign),
             L("demo.col.detection"): f"{pct(s.detection)} ({pct(s.detection_mcse)})",
             L("demo.col.coverage_pass"): f"{pct(s.coverage_given_pass)} (n = {s.n_pass})",
             L("demo.col.mean"): num(s.mean_estimate),
             L("demo.col.emp_se"): f"{num(s.empirical_se)} / {num(s.mean_model_se)}",
             "RMSE": num(s.rmse),
             L("demo.col.rejection"): pct(s.rejection)}
            for s in summaries.values()]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def _study_figure(summaries, L, threat: str) -> None:
    x = [L(f"intensity.{level}") for level in summaries]
    fig = go.Figure()
    for attr, mcse, name, color in (("coverage", "coverage_mcse", L("demo.col.coverage"), style.PRIMARY),
                                    ("detection", "detection_mcse", L("demo.col.detection"), style.CATEGORICAL[1])):
        fig.add_trace(go.Scatter(x=x, y=[getattr(s, attr) for s in summaries.values()], mode="lines+markers",
                                 name=name, line_color=color, error_y=dict(type="data", visible=True,
                                                         array=[1.96 * getattr(s, mcse) for s in summaries.values()])))
    fig.add_hline(y=0.95, line_dash="dot", line_color=style.MUTED, annotation_text=L("demo.nominal"), annotation_position="top left")
    fig.add_hline(y=MIN_COVERAGE, line_dash="dash", line_color=style.MARKER, annotation_text=L("demo.min_coverage"),
                  annotation_position="bottom right")
    fig.update_layout(xaxis_title=L(f"demo.threat.{threat}.name"), yaxis_title=L("demo.share"),
                      yaxis_tickformat=".0%", yaxis_range=[0, 1.02], height=340, margin=dict(t=30, b=40),
                      separators=", " if lang() == "fr" else ".,")
    st.plotly_chart(fig, width="stretch", key=f"demo_fig_{threat}")


def _bias_distribution(levels, L, threat: str) -> None:
    """Estimate minus true effect in every world, by level, with the tolerance band."""
    fig = go.Figure()
    tolerance = None
    # Levels are ordered (none -> severe): one sequential ramp, not five unrelated hues.
    for color, (level, reps) in zip(style.SEQUENTIAL, levels.items()):
        errors = [r.estimate - r.true_att for r in reps]
        tolerance = MAX_BIAS_SHARE * abs(sum(r.true_att for r in reps) / len(reps))
        fig.add_trace(go.Box(y=errors, name=L(f"intensity.{level}"), boxpoints=False, showlegend=False,
                             marker_color=color, line_color=color))
    if tolerance is not None:
        fig.add_hrect(y0=-tolerance, y1=tolerance, fillcolor=style.TRUTH, opacity=0.15, line_width=0,
                      annotation_text=L("demo.tolerance_band"), annotation_position="top right")
    fig.add_hline(y=0, line_dash="dot", line_color=style.MUTED)
    fig.update_layout(title=L("demo.bias_dist_title"), xaxis_title=L(f"demo.threat.{threat}.name"),
                      yaxis_title=L("demo.bias_axis"), height=340, margin=dict(t=50, b=40),
                      separators=", " if lang() == "fr" else ".,")
    st.plotly_chart(fig, width="stretch", key=f"demo_bias_{threat}")


def _live_rerun(study, L) -> None:
    with st.expander(L("demo.rerun_title")):
        st.caption(L("demo.rerun_intro"))
        c1, c2, c3 = st.columns(3)
        threat = c1.selectbox(L("demo.col.threat"), list(study), format_func=lambda t: L(f"demo.threat.{t}.name"),
                              key="demo_rerun_threat")
        level = c2.selectbox(L("demo.col.level"), LEVELS, format_func=lambda v: L(f"intensity.{v}"),
                             key="demo_rerun_level")
        n = c3.selectbox(L("demo.rerun_count"), LIVE_CHOICES, key="demo_rerun_n")
        if st.button(F("demo.rerun_button", n=n), icon=":material/replay:", key="demo_rerun"):
            with st.spinner(F("demo.rerun_running", n=n)):
                live = run_level(threat, level, n)
            identical = all(same(a, b) for a, b in zip(live, study[threat][level][:n], strict=True))
            s = summarize(level, live)
            st.write(F("demo.rerun_result", n=n, coverage=pct(s.coverage), bias=num(s.bias, sign=True),
                       detection=pct(s.detection)))
            (st.success if identical else st.error)(L("demo.rerun_identical" if identical else "demo.rerun_differs"))


def _replication_table(L) -> None:
    ours = _replication()
    rows, agree, cells = [], 0, 0
    for row, published in CARD_KRUEGER_TABLE3.items():
        record = {L("demo.col.ck_row"): L(f"demo.ck.{row}")}
        for col in ("pa", "nj", "diff"):
            (pm, ps), (om, os_) = published[col], ours[row][col]
            record[L(f"demo.ck.{col}")] = f"{num(pm, 2)} ({num(ps, 2)}) · {num(om, 2)} ({num(os_, 2)})"
            agree += (f"{pm:.2f}" == f"{om:.2f}") + (f"{ps:.2f}" == f"{os_:.2f}")
            cells += 2
        rows.append(record)
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption(L("demo.ck_note"))
    st.markdown(F("demo.ck_agreement", agree=agree, cells=cells))
