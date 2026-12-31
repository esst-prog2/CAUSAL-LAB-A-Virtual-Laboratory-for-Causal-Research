"""
Report of a Causal Lab project, as a format-neutral list of blocks.

`build_report` runs the same engines as the app pages on the session's data
(DiD, event study, Callaway & Sant'Anna, stress test, robustness battery,
code generation) and collects the Causal Methods results already computed,
in the interface language. `report_engine.render` turns the blocks into
Markdown, LaTeX, Word or PDF. No number is typed here: every value comes from
an engine, as in the app.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from causal_lab.causal_engine.question_analysis import ELEMENTS
from causal_lab.causal_engine.recommendation import NEEDS_INFO, recommended
from causal_lab.code_generator.generator import CodeGenParams, generate_all
from causal_lab.estimators.conditional_did import conditional_did, time_invariant_covariates
from causal_lab.estimators.did import estimate_did
from causal_lab.estimators.factor_models import factor_label, factor_staggered
from causal_lab.estimators.imputation_did import did_m, imputation_did
from causal_lab.estimators.event_study import estimate_event_study
from causal_lab.estimators.staggered_did import SMALL_COHORT, estimate_staggered_did
from causal_lab.estimators.sun_abraham import estimate_sun_abraham
from causal_lab.robustness_engine.robustness import run_robustness_battery
from causal_lab.robustness_engine.stress_test import run_stress_test
from causal_lab.utils import reproducibility, session_data
from causal_lab.utils.i18n import LocalizedError, render, t, tf
from causal_lab.utils.references import METHOD_REFERENCES, cite, keys_of, reference_list

DESIGN_FIELDS = (            # (wizard label key, ResearchDesignInput field, option values translated?)
    ("wizard.treatment_type", "treatment_type", True),
    ("wizard.treatment_timing", "treatment_timing", True),
    ("wizard.assignment_mechanism", "assignment_mechanism", True),
    ("wizard.outcome_type", "outcome_type", True),
    ("wizard.unit_of_analysis", "unit_of_analysis", True),
    ("wizard.data_structure", "data_structure", True),
    ("wizard.spatial", "has_spatial_component", False),
    ("wizard.has_pre", "has_pre_treatment_periods", False),
    ("wizard.n_pre", "n_pre_periods", False),
    ("wizard.n_post", "n_post_periods", False),
    ("wizard.control_group", "has_control_group", False),
    ("wizard.n_treated", "n_treated_units", True),
    ("wizard.instrument", "instrument", True),
    ("wizard.confounders", "confounders_observed", True),
    ("qa.confirm_causal", "causal_confirmed", False),
    ("wizard.answers_confirmed", "answers_confirmed", False),
)
THREATS = ("confounding", "spillovers", "serial_correlation", "treatment_heterogeneity",
           "differential_trend", "anticipation", "dynamic_effects")


@dataclass
class Heading:
    text: str
    level: int = 1                 # 1 = section, 2 = subsection


@dataclass
class Paragraph:
    text: str
    emphasis: bool = False         # a note or caveat, shown in italics


@dataclass
class Table:
    columns: list[str]
    rows: list[list[str]]


@dataclass
class Code:
    text: str
    language: str


@dataclass
class Report:
    title: str
    subtitle: str
    lang: str
    blocks: list = field(default_factory=list)


def _num(value, digits: int = 4) -> str:
    return "—" if value is None or value != value else f"{value:.{digits}f}"


def build_report(state, lang: str, now: datetime | None = None) -> Report:
    L = lambda key: t(key, lang)                                    # noqa: E731
    F = lambda key, **params: tf(key, lang, **params)               # noqa: E731
    R = lambda msg: render(msg, lang)                               # noqa: E731
    yes_no = lambda flag: L("common.yes") if flag else L("common.no")   # noqa: E731
    colon = " : " if lang == "fr" else ": "            # French puts a space before the colon

    now = now or datetime.now()
    report = Report(title=L("report.doc_title"), lang=lang,
                    subtitle=F("report.generated_on", date=now.strftime("%Y-%m-%d %H:%M")))
    add = report.blocks.append
    cited: list[str] = []                  # citation items, for the reference list at the end

    def references(*items: str) -> None:
        cited.extend(items)
        add(Paragraph(F("report.references_line", refs=cite(*items))))

    # 1. Research question and design
    design = state.get("design")
    add(Heading(L("report.section.question")))
    if design is not None and design.research_question:
        add(Paragraph(design.research_question))
    else:
        add(Paragraph(L("report.no_question"), emphasis=True))
    if design is not None:
        rows = []
        for label, attr, option in DESIGN_FIELDS:
            value = getattr(design, attr)
            shown = L(f"opt.{value}") if option else (yes_no(value) if isinstance(value, bool) else str(value))
            rows.append([L(label), shown])
        add(Table([L("report.col.item"), L("report.col.value")], rows))

    # 2. Diagnosis and recommendation
    diagnosis, recs = state.get("diagnosis"), state.get("recommendations")
    add(Heading(L("diagnosis.title")))
    if diagnosis is None:
        add(Paragraph(L("diagnosis.empty"), emphasis=True))
    else:
        add(Table([L("report.col.dimension"), L("report.col.level")],
                  [[L(f"diagnosis.dim.{slug}"), L(f"level.{level.value}")] for slug, level in diagnosis.as_rows()]))
        for note in diagnosis.notes:
            add(Paragraph(R(note)))
    analysis = diagnosis.analysis if diagnosis is not None else None
    if analysis is not None:
        add(Heading(L("qa.title"), 2))
        add(Paragraph(" ".join(R(m) for m in analysis.intent_messages())))
        add(Table([L("qa.col.element"), L("qa.col.status"), L("qa.col.analysis")],
                  [[L(f"qa.element.{name}"), L(f"qa.status.{analysis.elements[name].status}"),
                    R(analysis.elements[name].text) if analysis.elements[name].text else L("qa.unknown")]
                   for name in ELEMENTS]))
        for reason in analysis.blocking:
            add(Paragraph(R(reason), emphasis=True))
        for i, question in enumerate(analysis.follow_up, start=1):
            add(Paragraph(f"{L('qa.follow_up')} {i}{colon}{R(question)}"))
    if recs:
        best = recommended(recs)
        add(Heading(L("recommendation.title"), 2))
        if best is None:
            asking = any(r.status == NEEDS_INFO for r in recs)
            add(Paragraph(L("recommendation.ask_title" if asking else "recommendation.none_title"), emphasis=True))
            add(Paragraph(L("recommendation.ask_body" if asking else "recommendation.none_body")))
        else:
            add(Paragraph(f"{L('recommendation.recommended')}{colon}{L(f'method.{best.key}')}"))
            add(Paragraph(f"{L('recommendation.estimand')}{colon}{L(f'rec.{best.key}.estimand')}"))
            for note in best.rationale:
                add(Paragraph("— " + R(note)))
            for part in ("identification", "assumptions", "diagnostics", "internal", "external"):
                add(Paragraph(f"{L(f'recommendation.{part}')}{colon}{L(f'rec.{best.key}.{part}')}"))
        add(Table([L("report.col.method"), L("recommendation.col.status"), L("recommendation.col.argument")],
                  [[L(f"method.{r.key}"), L(f"recommendation.status.{r.status}"),
                    L(f"rec.{r.key}.rank") if r.supported else " ".join(R(m) for m in r.unmet)] for r in recs]))
        add(Paragraph(L("recommendation.order_note"), emphasis=True))

    # 3. Data
    df = session_data.active_data(state)
    add(Heading(L("report.section.data")))
    if df is None:
        add(Paragraph(L("common.no_dataset"), emphasis=True))
    else:
        truth = session_data.virtual_truth(state)
        treatment_period, staggered = session_data.treatment_setup(state, df)
        if state.get("uploaded_df") is None:
            add(Paragraph(L("report.data.drawn" if (truth or {}).get("drawn") else "report.data.virtual")))
        elif state.get("uploaded_file_id") == "card_krueger_1994":
            add(Paragraph(L("report.data.card_krueger")))
            references("card_krueger_1994")
        else:
            add(Paragraph(L("report.data.uploaded")))
        add(Table([L("report.col.item"), L("report.col.value")], [
            [L("report.rows"), str(len(df))],
            [L("report.units"), str(df["unit"].nunique())],
            [L("report.periods"), str(df["period"].nunique())],
            [L("virtual.treatment_period"), str(treatment_period)],
            [L("threat.staggered_adoption"), yes_no(staggered)],
        ]))
        cfg = state.get("virtual_cfg") if truth is not None else None
        # A drawn world has no threat settings: the drawing replaces them.
        if cfg is not None and not truth.get("drawn"):
            add(Heading(L("virtual.threats"), 2))
            add(Table([L("report.col.item"), L("report.col.value")],
                      [[L("virtual.true_att"), _num(cfg.true_att)], [L("virtual.noise"), _num(cfg.noise_sd, 2)],
                       [L("virtual.share_treated"), _num(cfg.share_treated, 2)], [L("common.seed"), str(cfg.seed)]]
                      + [[L(f"threat.{k}"), L(f"intensity.{getattr(cfg, k)}")] for k in THREATS]))

        # 4. Estimation
        add(Heading(L("estimation.title")))
        try:
            did = estimate_did(df)
        except LocalizedError as exc:
            add(Paragraph(R(exc.msg), emphasis=True))
            did = None
        if did is not None:
            rows = [[L("common.estimated_att"), _num(did.att)], [L("estimation.cluster_se"), _num(did.se)],
                    [L("common.ci95"), f"[{_num(did.ci_low, 3)}, {_num(did.ci_high, 3)}]"],
                    ["p", _num(did.p_value)], ["N", str(did.n_obs)]]
            if truth is not None:
                rows += [[L("common.true_att"), _num(truth["true_att"])],
                         [L("common.bias"), f"{did.att - truth['true_att']:+.4f}"]]
            add(Heading(L("method.did"), 2))
            add(Table([L("report.col.item"), L("report.col.value")], rows))
            for warning in did.warnings:
                add(Paragraph(R(warning), emphasis=True))
            references(*METHOD_REFERENCES["did"])
            if staggered:
                add(Paragraph(L("estimation.staggered_warning"), emphasis=True))
            covariates = [] if staggered else time_invariant_covariates(df)
            if covariates:
                try:
                    cdid = conditional_did(df, treatment_period, covariates)
                except LocalizedError as exc:
                    add(Paragraph(R(exc.msg), emphasis=True))
                    cdid = None
                if cdid is not None:
                    add(Heading(L("cdid.title"), 2))
                    add(Paragraph(L("cdid.intro")))
                    add(Table([L("tbl.col.estimand"), L("tbl.col.estimator"), L("tbl.col.estimate"), L("tbl.col.se"),
                               L("common.ci95"), L("tbl.col.p"), "N"],
                              [[L(f"tbl.estimand.{e['estimand']}"), R(e["estimator"]), _num(e["estimate"]),
                                _num(e["se"]), f"[{_num(e['ci_low'], 3)}, {_num(e['ci_high'], 3)}]",
                                _num(e["p_value"]), str(e["n"])] for e in cdid["rows"]]))
                    add(Paragraph(F("cdid.caption", n=cdid["n_units"], treated=cdid["n_treated"])))
                    references(*METHOD_REFERENCES["conditional_did"])

        es = estimate_event_study(df, fixed_treatment_period=None if staggered else treatment_period)
        add(Heading(L("event_study.title"), 2))
        add(Table([L("event_study.x_axis"), L("common.estimate"), L("common.se"), L("common.ci95")],
                  [[str(int(r.rel_period)), _num(r.estimate), _num(r.se), f"[{_num(r.ci_low, 3)}, {_num(r.ci_high, 3)}]"]
                   for r in es.coefficients.itertuples()]))
        add(Paragraph(L("event_study.caption"), emphasis=True))
        if es.pretrend_p == es.pretrend_p:
            add(Paragraph(F("event_study.joint_test", f=es.pretrend_f, q=es.pretrend_df[0], g=es.pretrend_df[1],
                            p=es.pretrend_p)))
        if es.equivalence_bound == es.equivalence_bound and did is not None and did.att != 0:
            add(Paragraph(F("event_study.equivalence", c=es.equivalence_bound,
                            share=es.equivalence_bound / abs(did.att))))
        references(*METHOD_REFERENCES["event_study"])

        if staggered:
            add(Heading(L("staggered.tab"), 2))
            try:
                cs = estimate_staggered_did(df)
            except LocalizedError as exc:
                add(Paragraph(R(exc.msg), emphasis=True))
            else:
                try:
                    sa = estimate_sun_abraham(df)
                except LocalizedError:
                    sa = None
                extra = []
                for fn, label, attr in ((imputation_did, "est.did_imputation", "att"), (did_m, "est.did_m", "estimate")):
                    try:
                        r = fn(df)
                        extra.append([L(label), _num(getattr(r, attr)), _num(r.se)])
                    except LocalizedError:
                        pass
                try:
                    extra += [[factor_label(name, r).render(lang), _num(r.att), _num(r.se)]
                              for name, r in factor_staggered(df).items()]
                except LocalizedError:
                    pass
                add(Table([L("staggered.col.estimator"), "ATT", L("common.se")],
                          [[L("staggered.cs"), _num(cs.att), _num(cs.se)]]
                          + ([[L("staggered.sa"), _num(sa.att), _num(sa.se)]] if sa is not None else [])
                          + extra
                          + ([[L("staggered.twfe"), _num(did.att), _num(did.se)]] if did is not None else [])
                          + ([[L("common.true_att"), _num(truth["true_att"]), ""]] if truth is not None else [])))
                add(Paragraph(F("staggered.details", cohorts=cs.n_cohorts, units=cs.n_units,
                                comparison=L(f"staggered.comparison.{cs.comparison}"))))
                add(Paragraph(L("staggered.estimators_note")))
                if cs.n_always_treated:
                    add(Paragraph(F("staggered.always_treated", n=cs.n_always_treated)))
                if cs.min_cohort_size < SMALL_COHORT:
                    add(Paragraph(F("staggered.small_cohorts", n=cs.min_cohort_size, minimum=SMALL_COHORT, df=cs.df),
                                  emphasis=True))
                references(*METHOD_REFERENCES["staggered"])

        # 5. Break My Design and robustness
        neighbourhood = session_data.ids_encode_neighbourhood(state)
        stress = run_stress_test(df, treatment_period=treatment_period, ids_encode_neighbourhood=neighbourhood)
        add(Heading(L("break.title")))
        add(Table([L("report.col.check"), L("report.col.verdict"), L("report.col.detail")],
                  [[L(f"check.{c.slug}"), L(f"verdict.{c.verdict}"), R(c.message)] for c in stress.checks]))
        add(Paragraph(f"{L('break.summary_title')}{colon}{L(f'break.summary.{stress.summary}')} "
                      + F("break.summary_basis", k=stress.n_computable, n=len(stress.checks))))
        references(*METHOD_REFERENCES["stress_test"])

        battery = run_robustness_battery(df, treatment_period=treatment_period,
                                         ids_encode_neighbourhood=neighbourhood)
        add(Heading(L("robustness.title")))
        add(Table([L("robustness.col.specification"), "ATT", L("common.se"), "N", L("robustness.col.note")],
                  [[R(r.specification), _num(r.att), _num(r.se), str(r.n_obs), R(r.note)] for r in battery]))
        if not neighbourhood:
            add(Paragraph(L("robustness.adjacent_na"), emphasis=True))

    # 6. Causal Methods results computed on that page
    methods = [(m, d) for m, d in (state.get("method_data") or {}).items() if d.get("result") is not None]
    if methods:
        add(Heading(L("methods.title")))
        for _, data in methods:
            result = data["result"]
            add(Heading(L(f"method.{result.key}"), 2))
            rows = [[L("methods.estimate_of"), R(result.estimand)], [L("common.estimate"), _num(result.estimate)],
                    [L("methods.std_error"), _num(result.se)],
                    [L("common.ci95"), f"[{_num(result.ci_low, 3)}, {_num(result.ci_high, 3)}]"
                     if result.ci_low is not None else "—"],
                    ["p", _num(result.p_value)], ["N", str(result.n_obs)]]
            if data.get("source") == "virtual" and data.get("truth"):
                rows += [[L("methods.true_effect"), _num(data["truth"]["true_effect"])],
                         [L("common.bias"), f"{result.estimate - data['truth']['true_effect']:+.4f}"]]
            add(Table([L("report.col.item"), L("report.col.value")], rows))
            if result.details.get("estimates"):
                add(Paragraph(L("tbl.title"), emphasis=True))
                add(Table([L("tbl.col.estimand"), L("tbl.col.estimator"), L("tbl.col.estimate"), L("tbl.col.se"),
                           L("common.ci95"), L("tbl.col.p"), "N"],
                          [[L(f"tbl.estimand.{e['estimand']}"), R(e["estimator"]), _num(e["estimate"]), _num(e["se"]),
                            f"[{_num(e['ci_low'], 3)}, {_num(e['ci_high'], 3)}]" if e["ci_low"] is not None else "",
                            _num(e["p_value"]), "" if e["n"] is None else str(e["n"])]
                           for e in result.details["estimates"]]))
                add(Paragraph(L("tbl.caption")))
            if result.details.get("manski"):
                m = result.details["manski"]
                add(Paragraph(L("bounds.manski_title"), emphasis=True))
                add(Table([L("bounds.col.assumption"), L("bounds.col.lower"), L("bounds.col.upper"), L("bounds.col.ci")],
                          [[L(f"bounds.assumption.{a}"), "" if b["empty"] else _num(b["low"]),
                            "" if b["empty"] else _num(b["high"]),
                            L("bounds.empty") if b["empty"] else f"[{_num(b['ci_low'], 3)}, {_num(b['ci_high'], 3)}]"]
                           for a, b in m["bounds"].items()]))
                add(Paragraph(F("bounds.manski_caption", low=m["y_min"], high=m["y_max"])))
            if result.details.get("multiple_testing"):
                fam = result.details["multiple_testing"]
                cols = ("p_raw", "p_bonferroni", "p_holm", "p_romano_wolf", "p_bh", "p_by")
                add(Paragraph(L("mt.title"), emphasis=True))
                add(Table([L("mt.col.outcome"), L("tbl.col.estimate"), L("tbl.col.se")] + [L(f"mt.col.{c}") for c in cols],
                          [[r["outcome"], _num(r["estimate"]), _num(r["se"])] + [_num(r[c]) for c in cols] for r in fam]))
                add(Paragraph(F("mt.caption", m=len(fam))))
            if result.details.get("lee"):
                lee = result.details["lee"]
                add(Paragraph(L("bounds.lee_title"), emphasis=True))
                add(Paragraph(F("bounds.lee_caption", missing=lee["n_missing"], p1=lee["p1"], p0=lee["p0"], q=lee["q"],
                                trimmed=L(f"bounds.trimmed.{lee['trimmed']}"))))
            for line in result.summary_lines[1:]:
                add(Paragraph(R(line)))
            for warning in result.warnings:
                add(Paragraph(R(warning), emphasis=True))
            if result.key in METHOD_REFERENCES:
                references(*METHOD_REFERENCES[result.key])

    # 7. Reproducible code
    add(Heading(L("report.section.code")))
    add(Paragraph(L("report.code_intro")))
    for language, code in generate_all(CodeGenParams(), lang).items():
        add(Heading({"python": "Python", "r": "R", "stata": "Stata"}[language], 2))
        add(Code(code, language))

    # 8. Software and reproducibility
    add(Heading(L("report.section.software")))
    add(Paragraph(L("report.software_intro")))
    add(Table([L("report.col.software"), L("report.col.version")],
              [[name, version] for name, version in reproducibility.software_versions()]
              + [["Causal Lab", reproducibility.APP_VERSION]]))
    add(Paragraph(F("report.cite_app", citation=reproducibility.citation())))

    # 9. References
    if cited:
        add(Heading(L("report.section.references")))
        for entry in reference_list(keys_of(cited)):
            add(Paragraph(entry))

    add(Paragraph(L("report.footer"), emphasis=True))
    return report
