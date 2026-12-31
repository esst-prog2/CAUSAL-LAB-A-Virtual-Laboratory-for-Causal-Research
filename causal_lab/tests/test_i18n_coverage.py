"""Every translation key the code can ask for exists in English and
French, with the same placeholders (README section 4: switching to FR
redraws every page's text in French)."""
import itertools
import json
import re
import string
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

ROOT = Path(__file__).resolve().parent.parent
EN = json.loads((ROOT / "locales" / "en.json").read_text(encoding="utf-8"))
FR = json.loads((ROOT / "locales" / "fr.json").read_text(encoding="utf-8"))

STATIC_CALL = re.compile(r"""\b(?:L|F|t|tf|Msg|LocalizedError|CalibrationError)\(\s*"([a-z_][\w.\- ]*)\"""")


def _fields(template: str) -> set[str]:
    return {f for _, f, _, _ in string.Formatter().parse(template) if f}


def test_same_keys_and_placeholders():
    assert set(EN) == set(FR), sorted(set(EN) ^ set(FR))
    mismatched = [k for k in EN if _fields(EN[k]) != _fields(FR[k])]
    assert not mismatched, mismatched


def test_every_static_key_in_code_exists():
    missing = set()
    for path in ROOT.rglob("*.py"):
        parts = path.relative_to(ROOT).parts
        # Skip the tests and any virtual environment created inside causal_lab/
        # (README section 6 puts .venv there): only the app's own code counts.
        if parts[0] == "tests" or any(p.startswith(".") or p in ("venv", "site-packages") for p in parts):
            continue
        for key in STATIC_CALL.findall(path.read_text(encoding="utf-8")):
            if "." in key and key not in EN:
                missing.add(f"{path.name}: {key}")
    assert not missing, sorted(missing)


def test_dynamic_key_families_exist():
    from causal_lab.causal_engine.diagnosis import ResearchDesignInput, diagnose
    from causal_lab.causal_engine.recommendation import recommend
    from causal_lab.robustness_engine.stress_test import CHECK_SLUGS
    from causal_lab.simulation_engine.dgp import VirtualWorldConfig
    from causal_lab.theory_engine.calibration import STATISTICS
    from causal_lab.ui.methods_page import METHODS

    expected = set()
    pages = ["dashboard", "research_question", "diagnosis", "recommendation", "virtual_lab", "estimation",
             "methods", "theory", "break_my_design", "robustness", "code", "settings"]
    expected |= {f"nav.{p}" for p in pages}
    expected |= {f"check.{s}" for s in CHECK_SLUGS.values()}
    expected |= {f"verdict.{v}" for v in ("PASS", "WARNING", "N/A")}
    expected |= {f"assessment.{a}" for a in ("plausible", "questionable", "violated")}
    expected |= {f"level.{lv}" for lv in ("LOW", "MEDIUM", "HIGH", "UNKNOWN")}
    expected |= {f"intensity.{i}" for i in ("none", "low", "medium", "high", "severe")}
    expected |= {f"stat.{s}" for s in STATISTICS} | {"coef.slope", "coef.intercept"}
    expected |= {f"structure.{s}" for s in ("cross-section", "panel", "repeated cross-section", "time series")}
    expected |= {f"threat.{f}" for f in ("confounding", "spillovers", "serial_correlation", "treatment_heterogeneity",
                                         "differential_trend", "anticipation", "dynamic_effects",
                                         "staggered_adoption")}
    expected |= {f"staggered.comparison.{c}" for c in ("never_treated", "not_yet_treated")}
    for method, spec in METHODS.items():
        expected |= {f"method.{method}", f"methods.assumption.{method}"}
        expected |= {f"mparam.{method}.{p.field}" for p in spec.params}
    options = {
        "treatment_type": ["binary", "continuous", "multiple"],
        "treatment_timing": ["single_date", "staggered", "continuous_time"],
        "assignment_mechanism": ["random", "policy", "geographic", "self_selected", "threshold"],
        "outcome_type": ["continuous", "binary", "count", "survival", "categorical"],
        "unit_of_analysis": ["individual", "household", "firm", "municipality", "territory", "district", "country",
                             "region", "spatial_cell", "time_series"],
        "data_structure": ["cross_section", "panel", "repeated_cross_section", "time_series", "spatial",
                           "spatio_temporal_panel", "experimental", "survey", "administrative"],
        "n_treated_units": ["one", "few", "many"],
        "instrument": ["available", "none", "unsure"],
        "confounders_observed": ["measured", "not_measured", "unsure"],
    }
    expected |= {f"opt.{o}" for values in options.values() for o in values}
    # recommendation components and method keys for several designs
    for mech, timing, data, treated, instrument, confounders in itertools.product(
            options["assignment_mechanism"], options["treatment_timing"], ["panel", "cross_section", "time_series"],
            options["n_treated_units"], options["instrument"], options["confounders_observed"]):
        design = ResearchDesignInput(assignment_mechanism=mech, treatment_timing=timing, data_structure=data,
                                     n_treated_units=treated, instrument=instrument, confounders_observed=confounders,
                                     n_pre_periods=6, treatment_type="continuous", has_spatial_component=True,
                                     has_control_group=data != "time_series")
        diag = diagnose(design)
        expected |= {f"diagnosis.dim.{slug}" for slug, _ in diag.as_rows()}
        for score in recommend(design, diag):
            expected.add(f"method.{score.key}")
            expected |= {m.key for m in score.unmet + score.rationale + [score.main_assumption, score.main_concern]}
            expected |= {f"rec.{score.key}.{part}" for part in ("estimand", "identification", "assumptions",
                                                                 "diagnostics", "when", "internal", "external", "rank")}
            expected.add(f"recommendation.status.{score.status}")
    # every intent and element status of the question analysis
    expected |= {f"qa.intent.{i}" for i in ("causal", "predictive", "descriptive", "ambiguous")}
    expected |= {f"qa.status.{s}" for s in ("stated", "inferred", "uncertain", "unknown")}
    assert VirtualWorldConfig  # imported for the threat field names above
    missing = sorted(k for k in expected if k not in EN)
    assert not missing, missing


def test_engine_messages_render_in_french():
    from causal_lab.causal_engine.diagnosis import ResearchDesignInput, diagnose
    from causal_lab.causal_engine.recommendation import recommend
    from causal_lab.robustness_engine.stress_test import run_stress_test
    from causal_lab.simulation_engine.dgp import VirtualWorldConfig, generate
    from causal_lab.theory_engine.catalogue import CATALOGUE, build

    df, _ = generate(VirtualWorldConfig(n_units=60, seed=1, spillovers="high"))
    report = run_stress_test(df, treatment_period=10, ids_encode_neighbourhood=True)
    design = ResearchDesignInput(research_question="effect on neighboring territories", treatment_timing="staggered")
    diag = diagnose(design)
    messages = [c.message for c in report.checks] + list(diag.notes)
    for score in recommend(design, diag):
        messages += [*score.rationale, score.main_assumption, score.main_concern]
    for key, entry in CATALOGUE.items():
        game = build(key, entry.n_range[0] if entry.n_range else None)
        messages += [game.name, game.description, *game.parameter_info.values(), *game.outcomes,
                     *[a.name for a in game.agents]]
    for m in messages:
        fr = m.render("fr")
        assert fr and fr != m.key, m.key
        if EN[m.key] != FR[m.key]:
            assert fr != str(m), m.key          # actually translated


def test_generated_scripts_and_summaries_follow_language():
    from causal_lab.code_generator.generator import CodeGenParams, generate_all
    from causal_lab.estimators.rct import estimate_rct
    from causal_lab.simulation_engine.method_worlds import RCTWorldConfig, rct_world

    en, fr = generate_all(CodeGenParams(), "en"), generate_all(CodeGenParams(), "fr")
    for language in ("python", "r", "stata"):
        assert "Différence de différences" in fr[language]
        assert "Difference-in-Differences" in en[language]
        # only comments, the docstring header and printed labels differ: the code is identical
        changed = set(en[language].splitlines()) ^ set(fr[language].splitlines())
        allowed = ("#", "*", "CAUSAL LAB", "print(", "Model", "Modèle", "Two-way", "Différence")
        assert all(line.lstrip().startswith(allowed) for line in changed), changed

    df, truth = rct_world(RCTWorldConfig(seed=1))
    result = estimate_rct(df, covariate_cols=truth["roles"]["covariates"])
    fr_summary = "\n".join(line.render("fr") for line in result.summary_lines)
    assert "Essai randomisé contrôlé" in fr_summary and "Différence de moyennes" in fr_summary
    assert result.summary_text == "\n".join(result.summary_lines)


if __name__ == "__main__":
    test_generated_scripts_and_summaries_follow_language()
    test_same_keys_and_placeholders()
    test_every_static_key_in_code_exists()
    test_dynamic_key_families_exist()
    test_engine_messages_render_in_french()
    print("test_i18n_coverage: OK")
