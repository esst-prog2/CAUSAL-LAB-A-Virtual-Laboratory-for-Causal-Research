"""
Causal Diagnosis Engine (CAUSAL LAB spec, Section 9).

This module turns the structured answers collected in the Research
Question wizard (treatment type/timing, outcome type, unit of
analysis, data structure, plus free-text keywords found in the
research question) into a set of qualitative diagnostic flags:

    LOW / MEDIUM / HIGH / UNKNOWN

This is a transparent, rule-based heuristic layer, NOT a statistical
test. It is meant to orient the researcher toward the right questions
before any data is collected or analyzed, exactly as described in the
project's core principle:

    "Never start by choosing an estimator. Start by understanding the
    causal problem."

Nothing here invents a statistical result. Actual hypothesis tests
(parallel trends, serial correlation, etc.) are computed later, on
real or simulated data, by the robustness_engine.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum

from causal_lab.causal_engine.question_analysis import QuestionAnalysis, analyze
from causal_lab.causal_engine.question_reading import THRESHOLD_ASSIGNMENT, THRESHOLD_UNCLEAR
from causal_lab.utils.i18n import Msg


class Level(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    UNKNOWN = "UNKNOWN"


@dataclass
class ResearchDesignInput:
    """Structured input collected from the Research Question wizard."""

    research_question: str = ""
    treatment_type: str = "binary"            # binary | continuous | multiple
    treatment_timing: str = "single_date"      # single_date | staggered | continuous_time
    assignment_mechanism: str = "policy"       # random | policy | geographic | self_selected | threshold
    outcome_type: str = "continuous"           # continuous | binary | count | survival | categorical
    unit_of_analysis: str = "individual"
    data_structure: str = "panel"              # cross_section | panel | repeated_cross_section
                                                # | time_series | spatial | spatio_temporal_panel
                                                # | experimental | survey | administrative
    has_spatial_component: bool = False
    has_pre_treatment_periods: bool = True
    n_pre_periods: int = 1
    n_post_periods: int = 1
    # What the identification of each method needs (Method Recommendation gates).
    has_control_group: bool = True             # untreated units observed alongside the treated
    n_treated_units: str = "many"              # one | few | many
    instrument: str = "unsure"                 # available | none | unsure
    confounders_observed: str = "unsure"       # measured | not_measured | unsure
    # The researcher's own statements, which the wording of a question cannot give.
    causal_confirmed: bool = False             # the aim is a causal effect, whatever the wording suggests
    answers_confirmed: bool = False            # these answers, defaults included, describe the study


@dataclass
class DiagnosisResult:
    treatment_type: Level = Level.UNKNOWN
    treatment_timing: Level = Level.UNKNOWN
    outcome_type: Level = Level.UNKNOWN
    data_structure: Level = Level.UNKNOWN
    potential_endogeneity: Level = Level.UNKNOWN
    potential_confounding: Level = Level.UNKNOWN
    treatment_heterogeneity: Level = Level.UNKNOWN
    potential_spillovers: Level = Level.UNKNOWN
    question_signals: frozenset = frozenset()   # design features the question's wording describes
    analysis: QuestionAnalysis | None = None     # the research question's causal structure
    notes: list[Msg] = field(default_factory=list)

    @property
    def cutoff_in_question(self) -> bool:
        return "cutoff" in self.question_signals

    def as_rows(self) -> list[tuple[str, Level]]:
        """(locale key suffix diagnosis.dim.<slug>, level) per dimension."""
        return [
            ("treatment_type", self.treatment_type),
            ("treatment_timing", self.treatment_timing),
            ("outcome_type", self.outcome_type),
            ("data_structure", self.data_structure),
            ("potential_endogeneity", self.potential_endogeneity),
            ("potential_confounding", self.potential_confounding),
            ("treatment_heterogeneity", self.treatment_heterogeneity),
            ("potential_spillovers", self.potential_spillovers),
        ]


_SPILLOVER_KEYWORDS = (
    "neighbor", "neighbour", "nearby", "spatial", "adjacent",
    "surrounding", "diffusion", "spread",
)
_ENDOGENEITY_KEYWORDS = (
    "self-select", "chose", "choice", "endogenous", "reverse causal", "reverse causation",
)
_HETEROGENEITY_KEYWORDS = (
    "heterogene", "differ by", "vary by", "varies by", "by gender", "by income", "by age",
    "across groups", "subgroup", "for whom",
)
# Design features the wording of the question describes (English and French),
# checked against the form by the recommendation engine. Each pattern is narrow on
# purpose: "eligibility" alone is not a cutoff (an eligibility expansion over time
# is a DiD design), "natural experiment" is not randomisation, and "National" in a
# programme's name is not a nationwide treatment.
QUESTION_SIGNALS = {
    "random": r"randomi[sz]|random(ly)?\s+assign|\blotter(y|ies)\b|\brcts?\b|tirage au sort|al[ée]atoire|loterie",
    "instrument": r"\binstrument|exogenous (shock|variation)|variable instrumentale|choc exog",
    "staggered": r"stagger|roll-?out|phased[ -]in|[ée]chelonn|d[ée]ploiement progressif",
    "single_unit": r"nationwide|country-?wide|at the national level|[àa] l'[ée]chelle nationale|"
                   r"\b(one|single) (country|state|region|province|city)\b|\bun seul (pays|[ée]tat)\b",
    "border": r"\bborders?\b|boundar|fronti[èe]re",
    "heterogeneity": r"for whom|subgroup|heterogene|differ by|vary by|sous-groupe|pour qui|h[ée]t[ée]rog[ée]n",
    "mechanism": r"mechanism|through which|mediat|channel|m[ée]canisme|\bcanal\b|m[ée]diat",
    "dose": r"\bdoses?\b|each additional|how much|per (euro|dollar)|suppl[ée]mentaire",
    "dynamic": r"long[- ]run|long[- ]term|over time|years after|dynamic|[àa] long terme|dans le temps|dynamique",
}


def question_signals(text: str) -> frozenset:
    """The design features the question's wording describes."""
    low = text.lower()
    return frozenset(name for name, pattern in QUESTION_SIGNALS.items() if re.search(pattern, low))
# Keywords that must match as whole words rather than word prefixes
# (otherwise "age" would match "average", "agency", ...).
_WHOLE_WORD_KEYWORDS = {"by age", "chose", "choice", "spread"}


def _keyword_flag(text: str, keywords: tuple[str, ...]) -> bool:
    text_low = text.lower()
    for k in keywords:
        pattern = rf"\b{re.escape(k)}" + (r"s?\b" if k in _WHOLE_WORD_KEYWORDS else "")
        if re.search(pattern, text_low):
            return True
    return False


def diagnose(design: ResearchDesignInput) -> DiagnosisResult:
    """Produce a DiagnosisResult from a ResearchDesignInput.

    The logic here is intentionally simple and explainable: each rule
    is a direct, documented mapping from a design feature to a risk
    level, so the researcher can see exactly why a flag was raised.
    """
    result = DiagnosisResult()

    # --- Treatment type -------------------------------------------------
    result.treatment_type = Level.LOW if design.treatment_type in (
        "binary", "continuous") else Level.MEDIUM

    # --- Treatment timing ------------------------------------------------
    if design.treatment_timing == "single_date":
        result.treatment_timing = Level.LOW
    elif design.treatment_timing == "staggered":
        result.treatment_timing = Level.HIGH
        result.notes.append(Msg("diagnosis.note.staggered"))
    else:
        result.treatment_timing = Level.MEDIUM

    # --- Outcome type ------------------------------------------------
    result.outcome_type = Level.LOW if design.outcome_type == "continuous" else Level.MEDIUM

    # --- Data structure ------------------------------------------------
    if design.data_structure in ("panel", "spatio_temporal_panel", "experimental"):
        result.data_structure = Level.LOW
    elif design.data_structure in ("repeated_cross_section", "survey", "administrative"):
        result.data_structure = Level.MEDIUM
    else:
        result.data_structure = Level.HIGH

    # --- Potential endogeneity ------------------------------------------------
    if design.assignment_mechanism == "random":
        result.potential_endogeneity = Level.LOW
    elif design.assignment_mechanism in ("threshold", "policy"):
        result.potential_endogeneity = Level.MEDIUM
    else:
        result.potential_endogeneity = Level.HIGH
    if _keyword_flag(design.research_question, _ENDOGENEITY_KEYWORDS):
        result.potential_endogeneity = Level.HIGH
        result.notes.append(Msg("diagnosis.note.endogenous_language"))

    # --- Potential confounding ------------------------------------------------
    if design.assignment_mechanism == "random":
        result.potential_confounding = Level.LOW
    elif not design.has_pre_treatment_periods:
        result.potential_confounding = Level.HIGH
        result.notes.append(Msg("diagnosis.note.no_pre_periods"))
    else:
        result.potential_confounding = Level.MEDIUM

    # --- Treatment heterogeneity ------------------------------------------------
    result.treatment_heterogeneity = (
        Level.HIGH if _keyword_flag(design.research_question, _HETEROGENEITY_KEYWORDS)
        or design.treatment_timing == "staggered"
        else Level.MEDIUM
    )

    # --- Assignment cutoff described in the question ---------------------------
    # Whether a threshold assigns treatment is decided by the analysis of the question,
    # which tells an assignment rule from an ordinary number.
    result.analysis = analyze(design)
    threshold = result.analysis.threshold if result.analysis is not None else None
    result.question_signals = question_signals(design.research_question) | {
        signal for kind, signal in ((THRESHOLD_ASSIGNMENT, "cutoff"), (THRESHOLD_UNCLEAR, "threshold_unclear"))
        if threshold == kind}
    if result.cutoff_in_question and design.assignment_mechanism != "threshold":
        result.notes.append(Msg("diagnosis.note.cutoff_language"))

    # --- Potential spillovers ------------------------------------------------
    if design.has_spatial_component or _keyword_flag(design.research_question, _SPILLOVER_KEYWORDS):
        result.potential_spillovers = Level.HIGH
        result.notes.append(Msg("diagnosis.note.spatial"))
    else:
        result.potential_spillovers = Level.LOW

    return result
