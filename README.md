# Causal Lab

**Author:** Thierry Z. BARHAME · MSc Statistics and Data Analytics, ELTE · Live demo: https://causal-lab-a-virtual-laboratory-for-causal-research-busavtyebb.streamlit.app

**Project page:** https://esst-prog2.github.io/CAUSAL-LAB-A-Virtual-Laboratory-for-Causal-Research/ (the 30-second film and the slides are linked from it).

A small tool that lets someone with a panel dataset and a treatment date find out — with real numbers, not a guess — whether a difference-in-differences design is even appropriate for their data, and if so, run it correctly. It has since grown: it reads the research question first and considers eight designs. **The claim is the DiD bias study** (section 1); the question analysis is an extension. The professor set this in writing on 2026-11-09 and confirmed on issue #1, on 2026-11-22, that the study answers the one-method brief; see [the scope note](docs/SCOPE_CLARIFICATION.md).

**For the December defense:** [the guide](docs/defense/DEFENSE_GUIDE.md) and [an oral simulation](docs/defense/ORAL_DEFENSE.md). The DiD study behind the demo, in full: [docs/DEMO_DETAILS.md](docs/DEMO_DETAILS.md).

## 1. The demo

I open Causal Lab on the **Research Question** screen and type "Is smoking associated with lung cancer?": the analysis says the question is unclear, marks *smoking* and *lung cancer* "to confirm", and asks whether I want a causal effect instead of picking a method. I replace it with "What is the causal effect of receiving a scholarship on university enrollment among students whose entrance exam scores are near the scholarship eligibility cutoff?": it now reads a causal effect, quotes the treatment and the outcome, and labels the cutoff as an inference, not a fact. I click **Use what the question implies in the form**, then **Run Causal Diagnosis**, and the **Method Recommendation** screen answers Regression Discontinuity and says that difference-in-differences would estimate a different quantity. On the **Guided Demo** screen, the study stored in `causal_lab/data/demo_study/results.json` runs difference-in-differences on 1,000 simulated worlds per level, with a true effect of −0.50. With low diverging pre-trends, the bias is +0.236 (47% of the effect) and the 95% interval covers the truth in 31.3% of the worlds, which breaks my rule of at most 10% bias and at least 90% coverage, while the pre-trend test warns in only 14.2% of them. A supplement varies the effect across units instead, with one adoption date: the bias stays at −0.004, as with no threat, because unequal effects bias two-way fixed effects only when they meet staggered timing ([docs/DEMO_DETAILS.md](docs/DEMO_DETAILS.md)).

## 2. The shape

```
in            a panel CSV with five columns (unit, period, outcome Y,
              treatment indicator D, treated-group flag treated_unit) —
              real data or a synthetic dataset generated in-app with a
              known true effect
out           a diagnosis of whether parallel trends plausibly hold,
              a DiD coefficient with standard error, and a plot
on screen     upload or generate → see the pre/post trend plot and the
              diagnosis → run the estimator → see the result next to
              the true effect if the data was synthetic
```

### From the question to a method

The app helps a researcher choose and understand a causal design. **It does not establish causal identification**, and it does not replace careful research design: identification rests on assumptions about the world, which data can sometimes refute and never prove.

1. **Enter a research question** on the Research Question page.
2. **Its intent is read**: causal, predictive, descriptive or ambiguous.
3. **Variables and design clues are identified**: treatment, outcome, population, comparison, estimand, assignment, data, confounding.
4. **The app decides whether it must ask first**, and shows its follow-up questions.
5. **A framework is recommended**, once the form is answered and the question is causal, or none is if no design's conditions hold.
6. **The assumptions are explained**, with the identification strategy, internal and external validity, and why each competing method is less appropriate.
7. **Diagnostics and limits follow**: Break My Design, the robustness battery, and where available a Monte Carlo on a world with a known effect.

### The question analyser

**Why it exists.** A form alone answers the wrong question. On 2026-11-01 a question about students near a scholarship cutoff received DiD, because the form said "policy" and "panel". The analyser reads what is asked before any method is considered. It is an extension, not the project's claim: the front door that keeps the wrong method from being picked. It is careful but not yet complete: when it reads a question as causal it is right 18 times in 19 (precision 0.95), but it catches 18 of 30 causal questions (recall 0.60) against a target of 0.70 (`docs/evaluation/v2/REPORT.md`; [the scope note](docs/SCOPE_CLARIFICATION.md)).

**How it reads a question** (`causal_engine/question_reading.py`, `question_analysis.py`). It is local and deterministic: regular expressions in reusable families (verbs with their inflections, auxiliaries, connectors), in English and French. Each conclusion keeps the words that produced it, and no data leave the machine.

| Intent | When | What happens |
|---|---|---|
| Causal | The wording asks what a change does: "does X reduce Y", "effect of X on Y", "is X a cause of Y", "what happens to Y when X", "would Y differ without X" | The structure is laid out |
| Predictive | Explicit: "predict", "forecast" | No causal method; it says why |
| Descriptive | Explicit: "how many", "what share", "did Y rise in 2020" | No causal method; it says why |
| Ambiguous | An association, a comparison of groups, "why", or a wording it does not recognise | It abstains and asks |

Only explicit wording makes a question non-causal: a failed pattern is not a finding about the question. Causal *intent* is not causal *identifiability*: a plainly causal question can still be unanswerable.

**Uncertainty.** Each element is labelled **stated** (clear, quoted), **inferred** (reasoning given), **to confirm** (words extracted, role doubtful) or **unknown**. Doubtful readings are not quoted back as facts. A researcher can tick "My aim is to estimate a causal effect" when the wording misleads the analyser; this changes how the words are read, never the conditions a method must meet.

**Thresholds.** A number is not a regression discontinuity. The analyser separates:
- an assignment rule, explicit or implied ("eligibility at age 65", "students scoring above 70 receive tutoring"): a threshold assignment is inferred, and it asks whether the rule is sharp and can be manipulated;
- a number of unclear role ("a BMI over 30"): nothing is inferred, and it asks;
- an ordinary threshold ("a debt threshold above which growth falls"): nothing about assignment.

**When it asks.** No method is recommended if the question is not causal, if the treatment or outcome cannot be identified, if a threshold's role is unclear, if the question contradicts the form, or if the form is untouched. Without that last rule, any question would get DiD from defaults nobody gave. A box confirms that the defaults do describe the study.

**How well it works.** Evaluated once, on 56 published titles it was not developed on: see section 4. Pattern matching has limits: it reads wording and misses much of it.

### From the command line

```bash
# from the repository root, or anywhere once the package is installed (section 6)
python -c "
from causal_lab.causal_engine.diagnosis import ResearchDesignInput, diagnose
from causal_lab.causal_engine.recommendation import recommend, recommended
d = ResearchDesignInput(research_question='Does Medicare eligibility at age 65 change health care use?',
                        assignment_mechanism='threshold', data_structure='cross_section',
                        has_pre_treatment_periods=False, n_pre_periods=0)
diagnosis = diagnose(d)
print(diagnosis.analysis.intent, diagnosis.analysis.threshold, recommended(recommend(d, diagnosis)).method)"
# causal assignment Regression Discontinuity
```

### The eight methods in the recommendation

Derived from `METHOD_KEYS` in `causal_engine/recommendation.py`. A method is considered only if its conditions hold. Those that do are put in an argued order, with **no numerical score**: the hand-set credibility numbers used until 2026-11-05 suggested a precision nobody had established. The order holds under the stated conditions and concerns internal validity. No method is superior in every research context.

| Method | Needs | Rests on | Main threats and limits | Estimator here |
|---|---|---|---|---|
| Randomised trial | Random assignment | Randomisation carried out as described | Attrition, non-compliance, interference; external validity | Yes |
| Regression discontinuity | A real assignment cutoff | Continuity at the cutoff, no precise manipulation | Local to the cutoff | Yes (sharp, fuzzy) |
| Difference-in-differences | Treated and untreated, before and after | Parallel trends, untestable | Anticipation, spillovers, staggered timing with changing effects | Yes, with the full simulation study |
| Event study | As DiD, with at least 2 pre-periods | Parallel trends | A passed pre-test does not establish them | Yes |
| Synthetic control | One or a few treated units, donors, at least 5 pre-periods | Fit carries over to the post-period; no shock at the same date | A case study | Yes |
| Instrumental variables | An instrument the researcher can defend | Relevance, exclusion (untestable), monotonicity | Weak instruments; an effect for compliers only | Yes |
| Interrupted time series | A long series before and after | Trend continues; nothing else changes at that date | No comparison group | Yes (segmented regression, bootstrap-t interval) |
| Matching | All important confounders measured | Selection on observables, unverifiable | Hidden bias; common support | Yes |

RCT, RDD, IV and matching also need comparison units and more than one treated unit.

Double machine learning is also estimated on the Causal Methods page. It is not a separate design, so the recommendation does not list it.

## 3. The size

**Delivered:**
- Generate a synthetic panel dataset with a chosen, known treatment effect (the "virtual world"), with a Causal Threats Generator to add confounding, spillovers, serial correlation, staggered adoption, treatment-effect heterogeneity, diverging pre-trends, anticipation, and effects growing over time at a chosen intensity.
- Accept an uploaded CSV in the same panel shape, validated against the five required columns at upload time — a missing column is reported by name instead of failing later.
- Plot treated vs. untreated average outcomes over time, with the treatment date marked (Estimation page).
- Check pre-treatment trends and report a plain-language verdict ("plausible" / "questionable" / "violated") with the number behind it, as one of five checks in a "Break My Design" stress-test battery (parallel trends, anticipation, spillovers, serial correlation, heterogeneous effects) that also reports an overall Identification Strength score.
- Run a heterogeneity-robust DiD for staggered adoption (Callaway & Sant'Anna 2021), with an event study and analytic small-sample SEs (since 2026-10-31; a unit bootstrap before), shown next to TWFE and the true effect. On staggered worlds with growing effects, TWFE has a bias of +0.21 and 38% CI coverage, while Callaway & Sant'Anna has a bias of +0.006 and 93% coverage (60 Monte Carlo worlds).
- Run a two-way fixed-effects DiD estimator and report the coefficient, standard error, and p-value. It equals R `fixest` (`feols(Y ~ D | unit + period, cluster = ~unit)`) to 1e-13 on coefficient, clustered standard error, 95% interval and p-value, on five simulated worlds and on Card & Krueger, and so does the event study on its 12 coefficients (`spike/did_fixest_check.py`). As fixest does, units or periods observed only once are dropped before the fit; balanced panels have none. Against `linearmodels.PanelOLS` the coefficient is identical and the standard error within 2%, a difference of small-sample convention (`tests/test_did_reference.py`).
- Run an Event Study (leads-and-lags) estimator and plot dynamic, period-by-period treatment effects around the treatment date.
- Check eight candidate causal-identification methods (RCT, RDD, DiD, Event Study, Synthetic Control, IV, Interrupted Time Series, Matching) against the conditions each one needs, after reading the research question, and recommend a design or say that none is credible yet. No numerical score is attached (see section 2).
- Generate ready-to-run Python, R, and Stata scripts that reproduce the DiD analysis.
- Run in English or French, switchable from the sidebar at any time.
- When run on synthetic data, show the estimate next to the true effect that was used to generate it, including a Monte Carlo mode that reports bias, RMSE, and confidence-interval coverage across many replications.
- Run six more identification strategies as actual estimators on a "Causal Methods" page:
  - Randomized Controlled Trial: difference in means and covariate-adjusted ATE.
  - Matching: covariate (Mahalanobis) nearest-neighbour ATT with bias correction, plus IPW ATT.
  - Instrumental Variables: 2SLS with a first-stage F statistic.
  - Regression Discontinuity: sharp design, local linear with the Imbens–Kalyanaraman bandwidth.
  - Synthetic Control: placebo-in-space p-value.
  - Double Machine Learning: cross-fitted partially linear model.
  
  Each runs on its own virtual world, with a known true effect shown next to the estimate, or on an uploaded CSV whose columns you map to the method's roles.
- Build a theoretical model of interacting agents on a "Theoretical Model" page.
  - **Models.** Pick from a catalogue or write your own in a free editor (with safe parsing):
    - Public choice: median voter, probabilistic voting, Tullock rent-seeking, Niskanen bureaucracy, voluntary public-good provision.
    - Markets: Cournot, differentiated Bertrand.
  - **Equations and equilibrium.** The app shows each agent's utility, first-order condition and best response. It solves the pure-strategy Nash equilibrium (closed form, or numerically with a check that no agent gains from a unilateral deviation).
  - **Calibration.** Parameters are set from the data, as column statistics, filtered subgroups or regression coefficients. One equilibrium is solved per group or per period, depending on the detected data structure.
  - **Prediction.** A treatment is modelled as a parameter shift, and the predicted effect is compared with a causal estimate (verdict: consistent / magnitude differs / sign contradicts).

**Not this term:**
- ~~Fuzzy RD, robust bias-corrected RD inference, covariate-weighted synthetic control, and Monte Carlo / stress-test / code-generation support for the six additional methods (those pages remain DiD-only)~~. Built on 2026-10-25, see below.
- ~~Mixed-strategy equilibria, sequential (Stackelberg, bargaining) equilibria, multidimensional strategies, and structural estimation (MLE/GMM) of the theoretical models~~ (built on 2026-10-26, see below).
- ~~Report export (PDF/Word/LaTeX).~~ Built on 2026-10-25, see below.
- ~~Connectors to external data sources (DHS, ACLED, WorldPop, etc.).~~ Built on 2026-10-25, see below.
- ~~Project persistence / saved sessions.~~ Built on 2026-10-25, see below.

**Built anyway on 2026-10-25 (user decision).** The user chose to build the excluded features after all, knowing that this departs from the scope above and from the advice to stay on one method (issue #1). Each one is a separate pull request with its own OpenSpec change:
- **Saving and opening projects** (Settings page). A `.causallab` file is a zip of a JSON manifest and Parquet datasets. It holds the research design, the Virtual Lab settings and ground truth, the real data, and every Causal Methods dataset and mapping. Results are recomputed on opening, and the Theoretical Model page is not saved. The file never leaves the computer, and nothing in it is pickled.
- **Report export** (Report page): PDF, Word, LaTeX or Markdown, in the interface language. It contains:
  - the question and design, the diagnosis and recommendation, and the data;
  - DiD, the event study and, if staggered, Callaway & Sant'Anna, with the true effect for a Virtual World;
  - Break My Design and robustness;
  - the Causal Methods results already computed;
  - the Python, R and Stata code.

  Every number is recomputed by the engines, and the report has tables only, no charts. New dependencies: `python-docx` and `reportlab` (pure Python). The LaTeX output compiles with pdflatex, checked with MiKTeX.
- **Interrupted Time Series, a seventh Causal Method (2026-12-14)**: segmented regression of one series, with a Newey-West SE; the estimand is the average effect over the post-periods, with the level and slope changes beside it. It has a virtual world (AR(1) errors, a curvature threat), Break My Design checks (pre-trend linearity, autocorrelation, series length), a Monte Carlo and Python/R/Stata scripts. Its 95% interval takes a bootstrap-t critical value (AR(1) errors fitted by REML), not Student t: on 36 points with AR(1) errors of 0.3 the Student t interval covered 81%, the bootstrap-t one 93% (2026-12-14, `tests/test_its_bootstrap.py`); the Prais-Winsten interval is shown beside it.
- **Fisher's exact test for the RCT (2026-12-14)**: the sharp null of no effect for any unit, by the difference in means and in mean ranks, over all assignments (or 10,000 random ones beyond 200,000); checked on the course exercise and against `scipy.stats.permutation_test`. What the Causal Inference lectures cover and the app does not yet: [docs/reviews/course-coverage.md](docs/reviews/course-coverage.md).
- **Goodman-Bacon decomposition and Sun & Abraham (2026-12-14)**: the robust DiD tab splits the TWFE estimate into every 2x2 comparison with its weight (the weighted sum equals TWFE exactly; the course's three-group example gives its weights 0.365, 0.222, 0.278, 0.135) and shows the share coming from already-treated controls; Sun & Abraham's interaction-weighted estimator sits beside Callaway & Sant'Anna, its estimates and clustered SEs equal to R fixest's sunab().
- **AIPW for the ATE in DML (2026-12-14)**: with a binary treatment, DML also reports the ATE by cross-fitted AIPW (outcome forests by arm, propensity forest, clipping at 0.01), beside the partially linear theta. On the DML world with a varying effect, AIPW's bias was -0.017 and its coverage 95%, where the partially linear theta was off by -0.061 (60 data sets). The DML world gains a binary treatment and effect heterogeneity.
- **All estimates, side by side (2026-12-14)**: every Causal Method now shows a full estimation table (estimand, estimator, estimate, SE, 95% CI, p-value, N), also in the report. RCT: difference in means, ANCOVA, Lin for the ATE, ATT and ATC, Fisher tests. Matching: nearest-neighbour ATT, ATE and ATC (ties shared as in R Matching), IPW ATT and ATE, regression adjustment, parametric AIPW, raw difference. IV: 2SLS, LIML, Anderson-Rubin set, first stage, reduced form, OLS. RD: conventional and robust bias-corrected, h/2 and 2h, and for a fuzzy design both jumps. Synthetic control: placebo p-value and the equal-weight DiD. DML: partially linear, AIPW, OLS. ITS: Newey-West with bootstrap-t and Student t, REML, Prais-Winsten, level and slope. Staggered DiD: TWFE (with the wild bootstrap p-value when computed), Callaway & Sant'Anna, Sun & Abraham. New rows were checked against R (estimatr, Matching, AER, nlme) to 1e-9, or against an exact identity (`tests/test_full_estimates.py`).
- **Synthetic DiD (2026-12-14)**: the synthetic control table adds SDID (Arkhangelsky et al. 2021): regularized unit weights with an intercept, time weights, and the placebo standard error of their Algorithm 4. Its interval covered 95-96.5% on 800 synthetic control worlds, with a spread about a third of the equal-weight DiD's.
- **Balke-Pearl bounds (2026-12-16)**: on the IV page, sharp bounds on the ATE with a binary instrument (linear program over the 16 response types, equal to Balke & Pearl's closed form), with monotonicity, the natural and worst-case bounds, Pearl's instrumental inequality as a test of the instrument, and Imbens-Manski intervals; on the page's data when Y, D and Z are binary, and on a simulated world.
- **Matching choices (2026-12-17)**: on the Matching page, nearest-neighbour matching with M neighbours, calipers, Mahalanobis, propensity-score or genetic-weight distances and bias correction on or off (equal to R Matching to 1e-8), compared side by side, with equivalence tests of balance (Hartman & Hidalgo 2018) that show the balance test fallacy.
- **Who are the compliers (2026-12-17)**: on the IV page, the means of the covariates of the compliers, always-takers and never-takers (Marbach & Hangartner 2020, equal to Abadie's kappa weights), the share of each type, and the compliers' mean potential outcomes; the control function, linear (exactly 2SLS, with the Durbin-Wu-Hausman test of exogeneity) and probit, with bootstrap SEs of both stages; on the page's data and on a simulated world where the probit version fails with a heterogeneous effect or a skewed error.
- **Exact weights for the synthetic control without covariates (2026-12-31)**: found by the Replications page. The weights were fitted by SLSQP, which on the Proposition 99 data often stopped far from the optimum while reporting success (Alabama's placebo: pre-treatment MSPE 432 against 3.3 at the optimum), so placebo p-values, and once the estimate itself, changed with the package versions (CI on Linux gave −41.7 packs instead of −19.5). They now come from the exact simplex solver the covariate version already used (NNLS with the sum-to-one row); results are identical across the minimum and latest versions, and a test checks the optimality conditions on all 39 Proposition 99 fits.
- **Replications page (2026-12-31)**: a page after the Guided Demo recomputes published results from the authors' own data with the app's estimators, one tab per study, each value next to the published one with its table and page and whether they agree to the printed digits (`utils/replications.py`, `ui/replications_page.py`, `tests/test_replications.py`):
  - Card & Krueger (1994), Table 3: the Guided Demo's table, 17 of 18 cells to two decimals;
  - Dehejia & Wahba (1999), Table 3 (LaLonde 1986): the NSW experiment gives 1794.34 against the published 1,794; the standard errors and the covariate-adjusted estimate agree with the paper's own specification (textbook SE, additive regression), not with the app's defaults (HC2, Lin); with PSID-1 controls the raw difference agrees (−15,205), its SE is one dollar off, and the app's three matching-page estimators (376, 1,759, 2,058) are set beside the paper's 1,691 as comparisons, not replications;
  - Abadie, Diamond & Hainmueller (2010), Proposition 99: six of the seven Table 1 values and New Hampshire's MSPE (3437) agree; the effect is −19.5 packs on average (the paper: "almost 20"); the weights go to the same four main states but differ on Colorado, and the permutation p-value is 3/39 = 0.077 against 1/39, because the app fits all pre-1989 outcomes where the paper fits predictors with a matrix V (`spike/prop99_placebo_pool_check.py` rules out the placebo donor pool).
- **Version 1.0 (2026-12-26)**: the author confirmed as they stand every choice the agent had made and logged as "to be confirmed" in `PLANNING_LOG.md`, and released the app as version 1.0 (tag `v1.0`).
- **The do-calculus and the front door (2026-12-26)**: on the Matching page, after the DAG panel, Pearl's three rules checked on any sets of any graph, the lecture's derivation of the adjustment formula from rules 2 and 3, and, when no adjustment set exists, the front-door criterion with its seven-step derivation and the linear front-door estimator. Each rule was checked against interventions computed directly: in 1,440 random checks the two sides were equal in all 695 where the d-separation held and differed in all 745 where it failed. The general identification algorithm (Shpitser & Pearl 2006) is not implemented.
- **Run-time warnings (2026-12-25)**: before an estimate, a stress test or a Monte Carlo expected to take over a minute, the Causal Methods page says how long (DML at its maxima: about 5 min per estimate; synthetic control with 80 donors and 10 covariates: about 16 min), from power laws fitted to measured runs.
- **Exact partially pooled synthetic control (2026-12-25)**: the solver now ends with an active-set step that meets the optimality conditions exactly, whatever the starting point; before, it stopped at its iteration cap and the partially pooled ATT could move by up to 0.010. It is also faster (10.6 s to 1.4 s on the default world). Over 300 simulated panels, bias and RMSE are unchanged to three decimals.
- **The intermediate outcome test (2026-12-20)**: on the RCT page, why finding no effect of the treatment on a mediator does not rule it out as a mechanism (units moved up and down cancel), and when the product of the two effects is the mediation effect.
- **TWFE = VWATT + VWCT - ΔATT (2026-12-20)**: under the Bacon decomposition on the staggered DiD tab, a simulated panel with known untreated outcomes splits the TWFE coefficient into Goodman-Bacon's variance-weighted ATT, the trend violation and the change in the effect of already-treated controls, in the four textbook cases.
- **Stable balancing weights and the omnibus test (2026-12-19)**: on the Matching page, weights chosen to balance the covariates with the least dispersion (Zubizarreta 2015), against entropy balancing and IPW; on the RCT page, why Hotelling's T^2 and the SUR Wald test reject when effects cancel out, against a directional index.
- **Sampling designs (2026-12-19)**: on the RCT page, design-based inference for a finite population: simple random sampling with and without replacement, cluster sampling with the lecture's toy example of the ratio-mean bias, the exact design effect, how many clusters against how many units per cluster, and interval coverage from naive to wild cluster bootstrap-t.
- **Third coverage pass, method keywords (2026-12-19)**: on the IV page, the placebo check of exclusion in a group with a zero first stage, with the corrected 2SLS and the union of intervals for a bounded direct effect; on the RCT page, the parallel and crossover designs for mediation (and why two separate experiments fail), and Heckman's selection model with its series version for outcomes missing not at random.
- **Second coverage pass, slide bodies (2026-12-19)**: seven more notions from the lectures' text: on the RCT page, inference with few clusters (Moulton factor, CR2 with Bell-McCaffrey degrees of freedom, wild cluster bootstrap with Webb weights), extensive and intensive margins with covariate-tightened Lee bounds, Kwon & Roth's test of full mediation and double sampling of attriters; on the Matching page, why the naive bootstrap fails and what works; on the DML page, the regularization and overfitting biases that cross-fitted AIPW removes; on the Synthetic control page, demeaned and penalized weights and the sensitivity of the placebo p-value.
- **Attrition, administrative records, Lal's test, design refinements (2026-12-19)**: on the RCT page, baseline-outcome tests of attrition bias (Ghanem et al.), the bias of police records and its correction (Knox et al.), threshold blocking, matched tuples and matched pairs with noncompliance; on the staggered DiD tab, Lal's test of cohort homogeneity with the TWFE / imputation comparison, and the partially pooled synthetic control (Ben-Michael et al.).
- **Moderation (2026-12-18)**: on the RCT page, how the effect varies with a moderator: the linear interaction model, the binning estimator with a Wald test of linearity and the kernel estimator (Hainmueller, Mummolo & Xu 2019), with common support shown, on the page's data and on simulated worlds where the linear term misses an inverted U, the moderator is only a proxy, or the interaction stands in for a curve in D (Simonsohn 2024).
- **Contagion (2026-12-17)**: on the RCT page, Nickerson's placebo-controlled canvass of two-voter households: direct and secondary effects, why the placebo arm is needed, why a peer regression is not contagion, and a sensitivity analysis to other paths.
- **Boundary RD, factorial designs, spatial interference and MAR missing data (2026-12-17)**: on the RD page, a geographic discontinuity on a simulated map (boundary-point and distance-based estimators, Conley SEs, donut); on the RCT page, 2 x 2 factorial designs and the policy critique of Muralidharan et al., cluster-randomized matched pairs, the spatial AME(d) of Wang et al., and missing outcomes (IPW, imputation, AIPW) and missing covariates (Zhao & Ding).
- **Synthetic control prediction intervals and subsampling (2026-12-17)**: on the Synthetic control page, per-period prediction intervals that add the weights' estimation error to the post-period shock (Cattaneo, Feng & Titiunik 2021) and subsampling intervals for the average effect (Li 2020), next to the naive bootstrap and a noise-only interval.
- **Power of DiD designs (2026-12-17)**: on the DiD tab, the exact variance of the TWFE estimate with serially correlated errors, the minimum detectable effect, the power curve, a table by units and periods, and simulated size, power and coverage of clustered and block-bootstrap intervals (Burlig, Preonas & Woerman 2020; Weiss 2026).
- **Shift-share instruments (2026-12-17)**: on the IV page, a simulated shift-share world with 2SLS, location-level and exposure-robust SEs (Adão, Kolesár & Morales 2019), the shock-level view of Borusyak, Hull & Jaravel (2022) and the Rotemberg weights of Goldsmith-Pinkham, Sorkin & Swift (2020).
- **Extended TWFE, LP-DiD and matched DiD (2026-12-17)**: on the staggered tab, Wooldridge's extended TWFE (equal to the imputation estimator) and local-projections DiD of Dube et al. (variance-weighted and reweighted, the latter equal to Callaway & Sant'Anna with not-yet-treated controls), in the estimator table and as event studies; on the DiD tab, matched DiD on the page's data and on a world that shows regression to the mean when matching on pre-period outcomes (Daw & Hatfield 2018).
- **Bracketing and continuous doses in DiD (2026-12-17)**: on the DiD tab, bounds on the ATT from two control groups whose trends bracket the treated group's (Ye, Keele, Hasegawa & Small 2024), with a pre-period check, and DiD with a continuous dose (Callaway, Goodman-Bacon & Sant'Anna 2026): ATT(d | d) by bins and by spline, its average slope, and why TWFE and the slope are causal only under strong parallel trends; each on its own simulated world.
- **Sample or population effect (2026-12-17)**: on the RCT page, the SATE and the PATE, the design and sampling parts of the variance, the Neyman variance (= HC2) and the tighter variances valid for the SATE only (correlation 1; Aronow, Green & Lee 2014), on the page's data and on a simulated population sampled and randomized again and again.
- **Testing the LATE assumptions (2026-12-17)**: on the IV page, Kitagawa's (2015) variance-weighted test of the testable implications of a valid binary instrument and the Huber & Mellace (2015) moment inequalities on the means of always-takers and never-takers, on the page's data and on a simulated world with defiers or a direct effect of the instrument.
- **Judge designs (2026-12-17)**: on the IV page, 2SLS with one dummy per judge, the leave-one-out leniency (JIVE1, Angrist, Imbens & Krueger 1999) and UJIVE (Goldsmith-Pinkham, Hull & Kolesár 2025), with location effects, the first-stage F, a balance check of random assignment and a subgroup check of average monotonicity; on a judge column of the page's data or on a simulated court.
- **Discrete running variable (2026-12-16)**: on the RD page, the local linear RD estimate with EHW and clustered-by-value standard errors, honest intervals that add the exact worst-case bias for |f''| <= M (Kolesár & Rothe 2018; Armstrong & Kolesár 2020) at 0.5, 1 and 2 times M, and local randomization at the values nearest the cutoff (Fisher p-value and inverted interval); on the page's data when the running variable has at most 100 values, and on a simulated world.
- **Conformal inference (2026-12-16)**: on the Synthetic control page, the test of Chernozhukov, Wüthrich & Zhu (2021): p-values of 'no effect' with q = 1, 2, inf and moving-block or i.i.d. permutations, confidence sets for a constant effect and per period, with synthetic control and DiD counterfactuals. Exact level under exchangeable shocks (10.3-10.9% at 10%); per-period sets covered 96% in the app's world.
- **DAGs and the choice of controls (2026-12-16)**: an expander on the Matching page where the user draws a causal graph (or picks one of the models of Cinelli, Forney & Pearl 2024) and sees every path between treatment and outcome, whether it is open, Pearl's back-door criterion and the adjustment criterion, all valid, minimal and optimal adjustment sets, and the exact bias and asymptotic SD of each choice in a linear Gaussian model, with one simulated sample. Valid sets gave the total effect exactly on random graphs; their intervals covered 93.9-95.8%.
- **Interference (2026-12-15)**: simulated experiments on the RCT page where one unit's treatment affects others: on a known network, the direct, spillover and total effects by Horvitz-Thompson and Hajek with Aronow & Samii's conservative variance; with groups randomized at two saturations, Hudgens & Halloran's direct, indirect, total and overall effects. Horvitz-Thompson is exactly unbiased on an enumerated design; intervals covered 94.6-98.6% on a 300-unit network and 94-96% with 10 or 40 groups.
- **Summary indices (2026-12-15)**: with several outcomes, the RCT page adds one test for the whole family by four indices (sum score, Anderson's inverse-covariance weighting, a latent-outcome model equal to R lavaan, and the inverse regression of the treatment on the outcomes with a randomization p-value) and shows the weight each gives to each outcome. On simulated experiments the inverse regression was the most powerful and ICW the least, as in the lecture.
- **Blocked and matched-pair designs (2026-12-15)**: estimators for blocked experiments and matched pairs (Neyman by block, block fixed effects, the paired, Fogarty and Bai-Romano-Shaikh standard errors, equal to R estimatr where it has them) and, on the RCT page, a simulation of the lecture's example comparing complete randomization, blocks, quartets and pairs: pairs halve the spread of the estimate, the paired SE is conservative, and the corrected SEs bring coverage back to about 94%.
- **Mediation (2026-12-15)**: an expander on the RCT page decomposes a randomized treatment's effect into the ACME (indirect), the natural and controlled direct effects (sequential g-estimation, robust to a post-treatment confounder) and the Baron & Kenny product with its Sobel SE (equal to R lavaan), with bootstrap intervals and the rho sensitivity analysis of Imai et al. (2010). Simulated experiments show 94-97% coverage when sequential ignorability holds and the bias when it does not.
- **Regression kink design (2026-12-15)**: an expander on the RD page estimates the effect of a benefit from the change in slope at a kink of its schedule (Card, Lee, Pei & Weber 2015): known rule, fuzzy and reduced form, local linear and quadratic, robust bias-corrected intervals at rdrobust's MSE-optimal bandwidth (both equal to R rdrobust). The robust intervals covered 92-98% on simulated worlds.
- **Generalized synthetic control and matrix completion (2026-12-14)**: the synthetic control and staggered DiD tables add the factor-model estimators of lecture 15: Xu's (2017) generalized synthetic control (number of factors by leave-one-period-out cross-validation) and the nuclear-norm matrix completion of Athey et al. (2021) (penalty by cross-validation). Without factors they reduce exactly to DiD and to the imputation estimator. Their standard errors undercover when the treated units' factor loadings differ from the controls' (78-87% for gsynth on simulated worlds), which the app states.
- **Imputation and DID_M for staggered adoption (2026-12-14)**: the staggered tab and the report add the imputation estimator (Borusyak, Jaravel & Spiess 2024; fixed effects fitted on untreated observations, leave-out conservative SE) and de Chaisemartin & D'Haultfœuille's DID_M (effect in the period of switching, bootstrap SE). Imputation equals R fixest's saturated TWFE to 1e-10; DID_M equals Callaway & Sant'Anna's ATT(g, g) averaged by cohort size.
- **Triple differences (2026-12-14)**: the DiD tab has a worked example on its own simulated data (states, a targeted and an untargeted subgroup, a drift of the treated states and of the targeted subgroup set by the user): the DiD across states, the DiD within the treated states and the triple difference, clustered by state. Equal to R fixest to 1e-10; the triple difference covered 94.8% on 500 worlds whatever the drifts.
- **DiD under conditional parallel trends (2026-12-14)**: the DiD tab and the report add, for a single treatment date, the ATT by regression with X × Post, outcome regression, normalized IPW (Abadie 2005) and the doubly robust estimator (Sant'Anna & Zhao 2020) on the unit covariates, beside the unconditional DiD. Equal to R DRDID to 1e-10, estimates and SEs; with a confounded trend the unconditional DiD covered 46% and the conditional ones 93-96% on 500 worlds (`docs/reviews/course-coverage.md`).
- **Overlap weights, entropy balancing and CEM (2026-12-14)**: the matching table gains the effect on the overlap population (overlap weights, Li, Morgan & Zaslavsky 2018), the ATT by entropy balancing (Hainmueller 2012) and the ATT of the treated kept by coarsened exact matching (Iacus, King & Porro 2012; stratified variance), and the balance chart shows the balance after each. CEM equals R MatchIt to 1e-12; the two weightings balance the covariate means exactly; coverage 94%, 96% and 93% on 400 simulated worlds (`docs/reviews/course-coverage.md`).
- **Bounds when the effect is not point identified (2026-12-14)**: the matching page shows Manski's bounds on the ATE with no assumption, under monotone treatment response, monotone treatment selection and both; the RCT page shows Lee's trimming bounds when outcomes are missing (the RCT world gains monotone attrition). Each with the Imbens-Manski 95% interval, which covered the effect for the always-observed in at least 95% of 60 simulated trials.
- **Equivalence test of pre-trends (2026-12-14)**: the event study reports the smallest bound c within which every pre-treatment coefficient is shown to lie at the 5% level (the null reversed; intersection-union of one-sided t-tests, Hartman & Hidalgo 2018, Bilinski & Hatfield 2026), and its size relative to the DiD estimate. On a world with parallel trends and 200 units, it was 0.61 against an effect of 0.44: a pre-test that does not reject is not evidence of parallel trends.
- **Multiple outcomes (2026-12-14)**: an RCT can be given other outcomes; each gets its difference in means and p-values adjusted by Bonferroni, Holm, Romano-Wolf (permutations of the treatment, using the correlation between outcomes), Benjamini-Hochberg and Benjamini-Yekutieli. The adjustments reproduce the course's worked example and statsmodels; Romano-Wolf kept the family-wise error rate at 5% on 200 simulated null experiments.
- **Power and the minimum detectable effect (2026-12-14)**: the RCT page has a design panel: the MDE of the sample, the units needed for an effect the user chooses, the Neyman allocation, and the factors for covariates or blocks (R²), clusters (ICC) and noncompliance (LATE). It gives the course's example (784 units with the rounded 2.8; 785 with exact quantiles) and equals statsmodels; at the MDE, a simulated test rejected 80% of the time.
- **Wild cluster bootstrap for the main DiD (2026-12-14)**: with fewer than 30 clusters or fewer than 10 on one side, the DiD tab adds a wild cluster restricted bootstrap p-value (Webb weights, 9,999 draws).
- **Monte Carlo, Break My Design and code for the six Causal Methods**: three tabs under each result on the Causal Methods page.
  - *Monte Carlo* on the method's virtual world. On the default worlds (200 replications, 30 for DML) every method has 93–96% CI coverage and a bias below 0.03.
  - *Break My Design*, one set of checks per method:
    - RCT: joint balance test, arm size;
    - Matching: support, balance after matching, extreme scores, agreement with IPW;
    - IV: F ≥ 10, robust overidentification;
    - RDD: manipulation (since 2026-11-22 the Cattaneo–Jansson–Ma density test, see below), Hausman-type bandwidth comparison, placebo cutoffs;
    - Synthetic control: pre-fit, leave-one-out donor, in-time placebo;
    - DML: treatment predictability, stability across sample splits.

    Each check was calibrated before release (`spike/method_calibration_results.md`): false alarms are 0–13.5% on 200 default worlds. Four first-draft rules of thumb fired on 26–94% of clean worlds and were replaced by tests. Three limits remain:
    - the synthetic-control permutation test of the default world is itself anti-conservative (p = 1/21 occurs 9.5% of the time instead of 4.8%), so the in-time placebo uses p < 0.05;
    - the RCT balance test over-rejects with 40 observations (23%);
    - RDD curvature is detected on only 26.5% of worlds.
  - *Code* in Python, R and Stata with the reference packages, using the page's mapping. Every Python and R script was run, and its header states the measured agreement:
    - exact for RCT, Matching and IV in both languages, and for DML in Python;
    - RDD standard error within 0.01%;
    - synthetic control within 0.01% (pysyncon) or 0.1% (R Synth);
    - R DoubleML about 1.4 SE away (other forests and folds);
    - Stata not checked.
  - *Fixed on the way:* the DiD Python script printed statsmodels' default clustered SE, 1.91 on Card & Krueger instead of the app's 1.34. It now applies the same nested-fixed-effects correction.
- **Fuzzy RD and robust bias-corrected RD inference.** The RDD estimator now computes everything side by side, as rdrobust does (Calonico, Cattaneo & Titiunik 2014):
  - the conventional estimate and its HC1 SE, now equal to rdrobust to rounding (the old pooled HC1 differed by 2.6e-5);
  - the bias-corrected estimate and its robust SE, with b = h;
  - with a "treatment received" column, the fuzzy local Wald estimate, its delta-method SE, and the first-stage jump with its F statistic.

  Every one of these equals rdrobust to 1e-14, sharp and fuzzy (`tests/test_external_reference.py`). The Causal Methods page offers conventional or robust inference, and the RDD world gets a compliance setting. With the IK bandwidth both CIs cover 93–95% on the RDD worlds, the robust one being 45% longer. With a bandwidth set too wide by hand, the robust CI protects:

  | Bandwidth (curvature 5) | Conventional coverage | Robust coverage |
  |---|---|---|
  | h = 0.6 | 69% | 95% |
  | h = 0.9 | 0% | 85% |
- **Synthetic control with covariates** (Abadie, Diamond & Hainmueller 2010). The weights match the pre-treatment means of the covariates and of the outcome, and the predictor importance V is chosen to minimise the pre-treatment outcome error. The page shows the predictor balance. Choosing V is not convex and is a local search (Nelder-Mead from k + 1 starts): on 6 worlds the pre-treatment fit was better than pysyncon's in 4 and at most 9% worse in 2. In the default worlds the covariates do not reliably improve on the outcome-only synthetic control, since the outcome path already carries the information (Kaul et al. 2022). Generated scripts say they can differ for that reason.
- **External data connectors** (External Data page). Three sources:
  - DHS Program indicators, by country or region and survey year (public API);
  - WorldPop population by administrative unit and year (geoBoundaries polygons and WorldPop zonal statistics, both public);
  - ACLED conflict events and fatalities per unit and year or month (needs the researcher's ACLED account).

  A fetched dataset can be downloaded or sent to a Causal Methods page.

  **These are the only network requests Causal Lab makes, and they are off until turned on in Settings.** They carry query parameters only (country codes, indicator ids, boundaries, years, and the ACLED credentials, to ACLED alone and never stored); no dataset loaded in the app is sent.

  DHS and WorldPop were checked live on 2026-10-25. ACLED is written to its documented API but could not be run without an account, and the page says so. The tests replay recorded responses offline (`tests/connector_fixtures`); `CAUSAL_LAB_LIVE=1` adds a live check.

**Theory extensions (from 2026-10-26, user decision: a broad project, not limited to one method).**
- **Matrix games and mixed strategies** (Theory page, "Matrix game").
  - A catalogue of 7 games: prisoner's dilemma, matching pennies, battle of the sexes, hawk-dove, stag hunt, tax inspection, rock-paper-scissors. A payoff editor takes up to 6 × 6.
  - **Every Nash equilibrium, pure and mixed**, by vertex enumeration of the best-response polytopes (as Gambit's enummixed). It equals Gambit on 800 test games. nashpy disagreed with Gambit on 41 of 500 generic games, sometimes with an impossible even count, so Gambit is the reference.
  - The **logit quantal response equilibrium** path, by Newton continuation from random play, equal to Gambit to 1e-9 on generic games. In symmetric games (battle of the sexes, hawk-dove) the branch splits: Causal Lab follows the symmetric continuation, Gambit one side.
- **Sequential games** (Theory page, "Sequential (Stackelberg)" and "Bargaining").
  - **Stackelberg:** pick a leader in any multi-agent continuous model. The followers' Nash response is re-solved for each leader strategy, and the leader optimizes over it (subgame-perfect equilibrium). The result is shown next to the simultaneous game. It equals the closed forms of Cournot, Bertrand (sympy backward induction) and Tullock (Dixit 1987).
  - **Bargaining:** the generalized Nash bargaining solution with utility expressions, and Rubinstein's alternating offers. The finite-horizon path converges to (1 − δ2)/(1 − δ1δ2), and the Binmore, Rubinstein & Wolinsky link to the Nash solution is shown.
- **Multidimensional strategies** (Theory page, "Several strategy variables"). Each agent chooses up to 4 variables in a box. The catalogue has probabilistic voting on two issues, multimarket Cournot with a joint cost, and a contest over two prizes; the free editor takes any model written as expressions.
  - **Solver:** each best response is a grid over the agent's box refined by L-BFGS-B with the exact gradient; best responses are iterated from several starts, and the first-order (KKT) conditions are then solved by Newton. A profile is reported only if no agent gains by deviating anywhere in its box, so a non-concave agent's saddle point is rejected and a game with no pure equilibrium reports none.
  - **Checks:** the three catalogue closed forms (including a corner where firms leave a market) to 1e-7, an asymmetric game against sympy's exact solution to 1e-9, a KKT corner, and the scalar Tullock contest.
- **Structural estimation** (Theory page: tab "4 · Structural estimation", and "Estimate λ" under a matrix game).
  - **Logit QRE by maximum likelihood:** λ from observed choice counts, typed or counted in a dataset. Standard error, a 95% interval by inverting the likelihood-ratio test, fitted against observed frequencies, and a test against random play. It equals Gambit's `logit_estimate` to 1e-4 on 38 of 40 random games. On the other 2, every choice falls on a pure equilibrium, so the likelihood rises to 0 as λ grows: Causal Lab then reports only a lower bound, and Gambit stops somewhere on that plateau.
  - **GMM on first-order conditions:** each row of a dataset is one observed equilibrium (e.g. a market). Each agent's first-order condition times the instruments has mean zero at the true parameters. Each parameter is fixed, observed in a column, or estimated. The method is two-step efficient GMM with robust standard errors and Hansen's J test. When the conditions are linear in the parameters, it equals linearmodels' IV-GMM to 1e-8.
  - **Calibration** (`spike/estimation_calibration.py`, 1000 replications, coverage of the 95% intervals):
    - QRE, inspection game, 200 choices per player: LR 95.6% and Wald 95.3% at λ = 1; LR 94.8% and Wald 93.9% at λ = 3.
    - QRE, stag hunt at λ = 2: 37% of samples put every choice on one action, so λ has only a lower bound. The LR interval still covers 98.4%, but the Wald interval only 61.7%. The page therefore leads with the LR interval.
    - Nonlinear GMM (constant-elasticity Cournot, 300 markets): coverage 93.7–94.3%, slightly below 95% as expected for two-step GMM in small samples (Windmeijer 2005). The J test has size 4.9%.

**Added for researchers (2026-11-21 and 2026-11-22).** Each item is recorded in `PLANNING_LOG.md` with its validation:
- **Method Guide page** (EN/FR): for each of the eight designs and DML, the idea, the estimand, the assumptions, what Causal Lab does, the failure modes, and readings: reference books and journal articles, each checked against Crossref or its ISBN record.
- **Sensitivity to violations of parallel trends** (Estimation page, event study with one treatment date): the fixed-length interval of Rambachan & Roth (2023) under their smoothness restriction Δ^SD(M), with the breakdown value of M (`estimators/honest_did.py`). Worst-case coverage 95.0%; on worlds with linear diverging pre-trends, 94.9% where the DiD interval covers 31.3% and 0% (`spike/honest_did_validation.py`). One documented deviation from the paper: the weights are chosen with a working covariance, because choosing them on the estimated one under-covered (88.5%).
- **RD manipulation check**: the Cattaneo, Jansson & Ma (2020) density test through the authors' `rddensity` package, with the earlier binomial count test kept as a fallback. On 500 worlds per scenario: size 4.0%, power 35.2% and 93.4%, against 5.0%, 22.2% and 77.8% for the count test (`spike/rd_density_validation.py`).
- **Weak instruments**: with one instrument and 10 ≤ F < 104.7, the IV result points to the Anderson–Rubin set, since the 5% t-test keeps its size only above 104.7 (Lee, McCrary, Moreira & Porter 2022).
- **DML estimand**: the label says that θ of the partially linear model is a variance-weighted average of effects, not the ATE, when effects differ.
- **Equilibria by optimisation** (Theoretical Model page): continuous games by minimising the Nikaido–Isoda gap, next to best-response iteration; matrix games by the Mangasarian–Stone quadratic program, next to vertex enumeration; zero-sum games by linear programming.

**Added for teaching (2026-12-12).** **Draw the trends** (Virtual Lab, EN/FR): the student draws by hand, period by period, the mean outcome of the control group, of the treated group, and what the treated group would have done without the treatment. While the student draws, the app shows the true effect (the gap drawn), what difference-in-differences estimates on average, the bias, and as a dotted line the counterfactual difference-in-differences assumes, so the bias is seen as the gap between two lines. Five teaching cases can be loaded (parallel trends, trends that diverge, a violation hidden after the date, Ashenfelter's dip, an effect that grows), each with its lesson; a stroke can be undone. The app then generates a panel with the usual columns whose group means follow the drawing, so every page and the Monte Carlo work on it; the data's group means then appear on the drawing (`simulation_engine/drawn_world.py`, `ui/draw_trends.py`). Checked against the algebra of the design: with one adoption date on a balanced panel, two-way fixed effects equal the 2x2 difference of period means, and on near-noiseless drawn data the estimate equals it to 1e-5 (`tests/test_drawn_world.py`).

A person with a messy panel CSV and a treatment date can use this version alone: upload, see whether parallel trends look reasonable, get a DiD estimate. Nothing else needs to exist for that to be useful — everything above it is additional, not a prerequisite for it.

## 4. How we would know it works

- Given a synthetic dataset generated with a treatment effect of, say, 2.0, the DiD estimator reports a coefficient within a reasonable margin of 2.0.
- Given a panel CSV missing the treatment indicator column, the app reports an error naming that column instead of running.
- Given a synthetic dataset built with deliberately diverging pre-trends (violated parallel trends), the diagnosis panel flags it as "questionable" or "violated," not "plausible."
- Given any panel run through the event-study estimator, its coefficient for the period immediately before treatment (k = -1, the reference period) is exactly zero by construction.
- Given a research design declared with random assignment, the method recommendation ranks Randomized Controlled Trial above every other candidate method.
- Given a question that is explicitly predictive or descriptive, no causal method is recommended; given an ambiguous one, the app asks; given an untouched form, no method is recommended (`tests/test_question_reading.py`).
- Given panel data where control units adjacent to a treated unit shift after treatment (Virtual World with spillovers), the "Break My Design" Spillovers check reports WARNING with the number of adjacent controls, the estimated shift and its p-value, and the overall Identification Strength score is below 100. Adjacency alone, without a shift, does not trigger it (8% false alarms on threat-free worlds, see section 5).
- Given the same column names, the generated Python, R, and Stata scripts all fit the same two-way fixed-effects model with standard errors clustered on the same column.
- Switching the sidebar language toggle from EN to FR redraws every page's text in French, including messages produced by the engines (stress-test details, rationales, warnings, errors, model texts), falling back to English for any translation key that's missing. Checked by `tests/test_i18n_coverage.py`: 720 keys on 2026-10-25, identical in EN and FR. A scripted French render audit of every page also found no untranslated text outside code blocks. Generated scripts, the per-method technical log (labelled "English"), references, and the user's own column names stay as they are.

**Validation of every estimator (2026-10-31).** Each estimator already matches a reference package (section 3). This study checks its *statistical* behaviour on worlds where the truth is known: 23 scenarios, 1,000 worlds each (200 for DML, 500 for Callaway & Sant'Anna), with Monte Carlo standard errors (`spike/estimator_validation.py`; every replication is in `spike/estimator_validation_2026-10-31.json`). The scenarios are:
- each method's default world: bias, SE / SD, coverage of the 95% CI, power;
- the same world with a true effect of 0: the size of the test, which should be about 5%;
- a small sample;
- RDD with robust inference, IV with a weak instrument, and Callaway & Sant'Anna.

| Method | Coverage of the 95% CI | Size at 5% (true effect 0) | Finding |
|---|---|---|---|
| RCT (Lin, HC2) | 94.6% (0.7) | 5.8% (0.7) | calibrated, also at n = 60 (94.5%) |
| Matching (bias-corrected) | 95.1% (0.7) | 4.9% (0.7) | calibrated, also at n = 200 (95.5%) |
| IV (2SLS) | 96.1% (0.6) | 3.9% (0.6) | see the Anderson-Rubin set below |
| RDD, conventional | 94.3%; **91.6% at n = 400** | 5.7% (0.7) | under-covers in small samples |
| RDD, robust bias-corrected | 95.8%; 93.8% at n = 400 | — | **now the app's default** |
| Synthetic control (placebo test) | — | **7.2% (0.8)**; cannot reject with 8 donors | warning added |
| DML | 93.0% (1.8) | 5.5% (1.6) | calibrated; small bias +0.016 at θ = 0 (0.5 SE) |
| Callaway & Sant'Anna, unit bootstrap (before) | 91.4% (1.3) | 8.6% (1.3) | under-covers with cohorts of about 3 units |
| Callaway & Sant'Anna, analytic Welch-Satterthwaite (now) | **95.0% (0.7)** | **5.0% (0.7)** | **calibrated** |

What changed because of it:
- **RDD:** robust bias-corrected inference (Calonico et al., 2014) is now the app's default, because the conventional interval under-covers in small samples. `estimate_rdd` keeps its conventional default, the rdrobust row the reference tests compare.
- **IV:** the result now gives the **Anderson-Rubin confidence set** (Anderson & Rubin, 1949; Andrews et al., 2019), which is valid however weak the instrument. It is exact for one instrument (a quadratic inequality) and found by test inversion for several; it equals an independent statsmodels inversion to 1e-6. With a weak instrument (first-stage coefficient 0.15) and strong endogeneity:

  | Over 1,000 worlds | Coverage of the 95% CI | Size at 5% |
  |---|---|---|
  | 2SLS Wald interval | 90.1% | 9.9% |
  | Anderson-Rubin set | 95.3% | 4.7% |

  The weak-instrument warning now points to it. With one instrument 2SLS has no finite mean, which is why the mean bias at n = 200 (−0.13) is not a meaningful figure.
- **Synthetic control:** the placebo p-value cannot fall below 1 / (donors + 1). With fewer than 19 donors no effect can be significant at 5%, and the result now says so. The 7.2% size with 20 donors is reported as a limit: the placebo units are not exactly exchangeable with the treated unit.
- **Callaway & Sant'Anna:** with cohorts of about 3 units, the unit bootstrap gave intervals that were too short: coverage 91.4%, size 8.6%.
  - A jackknife was tried and was not significantly better (92.7% against 92.0% on 300 worlds).
  - The fix is **analytic inference**. Each aggregate is a sum of one contribution per unit; its variance sums n_s times the unbiased (n_s − 1) variance of the contributions within each adoption cohort and in the never-treated group. The interval uses a Student t with Welch–Satterthwaite degrees of freedom (Welch, 1947).
  - A one-unit cohort, which occurs in 15% of these worlds, borrows the variance of the same combination of outcome changes among the never-treated units.
  - On 1,000 worlds: coverage 95.0% (0.7), size 5.0% (0.7). It is also about 40 times faster than the bootstrap, which remains as a fallback only.
  - The result still reports its smallest cohort and its degrees of freedom; below 5 units, the page and the report say why the interval is wide.

### Evaluation of the question analyser

Each version was evaluated once, on its own set of published articles whose title is a question, selected from OpenAlex by a fixed rule and frozen by hash before the run. Protocols and full reports, failures included: [first](docs/evaluation/REPORT.md), [second](docs/evaluation/v2/REPORT.md), [third](docs/evaluation/v3/REPORT.md), [fourth](docs/evaluation/v4/REPORT.md). Criteria for review: [CRITERIA](docs/evaluation/CRITERIA.md).

| Criterion | Bar | Version 1, 56 titles | Version 2, 58 titles | Version 3, 58 titles | Version 3.1, 58 titles |
|---|---|---|---|---|---|
| Recall of causal questions | ≥ 0.70 | **0.64, fails** | **0.60, fails** | 0.83 (25/30) | 0.86 (24/28) |
| Precision of causal readings | ≥ 0.85 | 0.95 | 0.95 | 1.00 (25/25) | 0.96 (24/25) |
| Causal questions read as non-causal | ≤ 5% | 0 of 33 | 1 of 30 | 0 of 30 | 1 of 28 |
| Abstention on ambiguous questions | ≥ 0.70 | 0.92 | 0.87 | 0.94 | 0.91 |
| Recommendation from an untouched form | 0 | 0 | 0 | 0 | 0 |
| Wrong method given the form | ≤ 5% | 0 of 40 | 0 of 32 | 0 of 32 | 0 of 32 |
| Threshold false positives | ≤ 2 | 0 | 1 | **3, fails** | 0 |

**Read the last two columns with this:** the frozen version 2 reads 0.80 of the causal titles of the third set and 0.79 of the fourth. Versions 3 and 3.1 add one or two titles per set. So the rise from 0.60 is mostly the difference between sets of 30 titles, not the code: the current version passes every bar on new titles, but it is not shown to be better than version 2. On the fourth set the unchanged version 3 also has no threshold false positive: that set held no title of the kind that failed, so it does not test the 3.1 correction.

- **It is cautious, and it does not understand.** Its errors are mostly abstentions. Version 3 opened the verb class in English (a question with a subject, a verb and an object is read as causal, with roles to confirm, unless the verb only describes), which removes the limit named in the second report; the third set barely tested that rule (one title).
- **The form does the work.** A title gave a design clue in 12 of 136 cases. The "no wrong method" line shows that wording does not disturb a correct form; it cannot show that the app finds a design.
- **The code is version 3.1, evaluated on the fourth set.** On the third set the threshold reader made 3 false positives; two were bugs ("at" found inside "What", which also caused version 2's only one, and the noun "triggering"), corrected in 3.1 ([addendum](docs/evaluation/v3/REPORT.md)) and covered by tests on invented examples.
- **Limits.** Labels by a single rater who also wrote the analyser; **no second rating yet, so no kappa**. Bars proposed by the agent, not yet reviewed by the author. English titles of highly cited papers only: **French is not evaluated**. No implicit threshold in any set: **that behaviour is covered by development tests only**. No question written by a student yet.

## 5. What could stop this

- **Statistical correctness.**
  - **DiD, validated.** The DiD estimator is validated against `linearmodels.PanelOLS` on the same synthetic data, including staggered and serially correlated worlds. The coefficients agree to 1e-8 and the clustered SEs to within 2%.
  - **Other estimators, validated since 2026-10-25.** The six additional estimators are checked by Monte Carlo coverage on their virtual worlds (93–100%) and, by `tests/test_external_reference.py`, against an established implementation on committed datasets:

    | Estimator | Reference | Agreement |
    |---|---|---|
    | RCT (difference in means, Lin 2013), HC2 | R `estimatr` (`lm_robust`, `lm_lin`) | estimate and SE to rounding |
    | IV (2SLS), HC0 | R `estimatr` (`iv_robust`) | estimate and SE to rounding |
    | Sharp RDD, fixed bandwidth, triangular kernel, HC1 | `rdrobust` (conventional) | estimate to rounding, SE to 3e-5 |
    | Matching (ATT, bias-corrected, Abadie-Imbens SE) | R `Matching` (Sekhon) | estimate and SE to rounding (since 2026-10-25, see below) |
    | Synthetic control weights | `pysyncon` (custom V) | weights to 1e-5 |
    | DML (partially linear) | `DoubleML` (same folds and forests) | estimate and SE to rounding |
    | IV first-stage F (HC0) | R `estimatr` (`diagnostics = TRUE`) | to rounding |
    | Imbens-Kalyanaraman bandwidth | R `rdrobust` 0.80, `bwselect = "IK"` | 0.4% (tolerance 1%) |
    | Callaway & Sant'Anna, never- and not-yet-treated | R `did` (`base_period = "universal"`, `aggte`) | ATT and event study to rounding; SE 3.5% above did's, by design: unbiased (n − 1) within-cohort variances where did uses n |

    The reference values are stored in `tests/external_reference/expected.json`, so the tests need neither R nor these packages; `make_reference.py` there regenerates them. Eleven deliberately wrong versions of the estimators all make the test fail, for example:
    - HC1 instead of HC2;
    - a uniform kernel;
    - no bias correction;
    - the working-paper IK constant;
    - unweighted Callaway & Sant'Anna aggregation.

    On the IK bandwidth, R `rdd` 0.57 gives a different value (0.752 instead of 0.625). It follows the 2009 working paper (a regularization of 720 instead of 2160, pooled variance); a line-by-line port of it reproduces its value exactly, so the gap is that choice, not an error. Causal Lab follows the published 2012 version.
  - **Matching: aligned with R and Stata on 2026-10-25.** Causal Lab used to fit the bias-correction regression on all controls. R `Matching`, Stata `nnmatch` and Abadie & Imbens (2011) fit it on the matched controls, weighted by how often each is used. With identical matches, that was the only difference: 0.04 SE on the noisy test dataset.

    On 500 Matching worlds the two were equally good:

    | Bias regression | Bias | RMSE | Coverage |
    |---|---|---|---|
    | All controls (before) | −0.006 | 0.092 | 96.8% |
    | Matched controls, weighted by use (now) | −0.006 | 0.094 | 95.8% |

    The reference convention was adopted so that results can be reproduced exactly in R or Stata.
  - **Staggered timing is handled.** When adoption is staggered, the app warns that two-way fixed effects can be biased and offers the Callaway & Sant'Anna estimator, which is validated by Monte Carlo (see section 3) and, since 2026-10-25, against the R package `did` by its authors.
  - **Matching standard errors are calibrated.** Matching moved from the propensity score to the covariates, with bias correction. This brought CI coverage from a conservative 100% to 97%, and made the estimates more precise (95.8% on 500 worlds since the bias regression follows R and Stata).
- **Real data availability.**
  - *Original plan:* I don't yet have a real panel dataset I'm allowed to show in class. The demo will run on the synthetic "virtual world" generator by default; if I obtain a usable real dataset later (course data, a public panel dataset), I'll add it, but the project does not depend on it.
  - *Since hw5:* the app ships one public real dataset with documented provenance, Card & Krueger (1994), loaded from a button on the Virtual Lab page (`causal_lab/data/card_krueger_1994/SOURCE.md`). `tests/test_card_krueger.py` checks that the DiD reproduces the published +2.76 FTE effect.
- **Limitations found by using the app on real data** (hw5 real use, PLANNING_LOG 2026-10-09; hw6 review 1), **fixed in hw6 review 3** (`docs/reviews/hw6-review-03.md`):
  - With only two periods, Serial Correlation raised a false warning, and the parallel-trends and anticipation checks could not be computed but counted against the score (40/100 on Card & Krueger). Non-computable checks are now N/A and are left out of the score, which states how many checks it is based on.
  - The robust (Callaway & Sant'Anna) tab refused unbalanced panels. It now leaves out units missing a period and says how many (26 stores on Card & Krueger), as the R package `did` does by default.
  - The Spillovers check used unit-id adjacency on any data. It is now N/A outside the Virtual World.
  - The clustered DiD standard error counted the absorbed unit fixed effects in its small-sample correction: 1.91 on Card & Krueger. It now follows the Stata xtreg/reghdfe convention: 1.34. That is exactly the published SE for the same sample: Card & Krueger (1994), Table 3, p. 780, row 4 (balanced sample), 2.75 (1.34). The 1.36 printed in row 3 is for all available observations, a different sample (verified against the printed table on 2026-10-16).
  - Store id `SHEET` 407 is used by two different stores (a KFC in Pennsylvania, a Wendy's in New Jersey), which the loader merged into one unit. Each store is now its own unit. The DiD on Card & Krueger is now 2.75 (2.76 published).
- **Card & Krueger score, reviewed on 2026-10-20:** 100/100 rests on 1 of 5 checks. This is correct under the documented rules, not a bug:
  - Parallel Trends and Anticipation need two pre-treatment periods, and the data have one;
  - Serial Correlation needs three periods, and the data have two;
  - Spillovers is N/A on real data (user decision of 2026-10-16);
  - the computable check, Heterogeneous Effects, gives a variance ratio of 0.61 (New Jersey vs. Pennsylvania), so it passes.

  `tests/test_stress_not_applicable.py` pins each reason. The app states the 1-of-5 basis, but a single number remains easy to over-read.
- **Minimum dependency versions, tested on 2026-10-20 (Python 3.11):** installing exactly the minima of `requirements.txt` revealed two verified defects:
  - pip then resolves pyarrow 26, which needs NumPy ≥ 2.0, so `import pyarrow` fails with `numpy==1.26` and Streamlit's tables would break. With pyarrow 21 instead, 29 of the 30 test files pass at the minima;
  - the failing one, `test_app_flows.py`, shows that switching the language sends the user back to the dashboard with Streamlit 1.50 to 1.63. The page is kept only from 1.64 onwards: the language-dependent labels of the navigation widget change its identity in older versions.

  **Fixed on 2026-10-25 by raising the minima** (user decision): `streamlit>=1.64` and `numpy>=2.0`. NumPy 2 in turn needs the first NumPy-2 releases of pandas (2.2.2), scipy (1.13), statsmodels (0.14.2) and scikit-learn (1.4.2). In a fresh Python 3.11 environment with exactly these minima (pip resolved pyarrow 25.0.1), all 143 tests pass.

  **scipy raised again, to 1.15, later on 2026-10-25** (for the covariate synthetic control):
  - the NNLS of scipy 1.13 and 1.14 stalled on 11% of the inner weight problems ("Maximum number of iterations reached"), which the minimum-versions CI job caught;
  - scipy 1.15 rewrote NNLS;
  - a small ridge term makes those problems' solution unique, so scipy 1.15 and 1.17 now return identical weights.
- **Statistical convention of two checks:** Parallel Trends and Spillovers used statsmodels' default cluster correction, which counts the unit dummies. That is the convention hw6 review 3 replaced in the DiD estimator, and it made both checks somewhat conservative. **Aligned with the DiD on 2026-10-25** (user decision): they now use `estimators.did.nested_fe_factor`, and `tests/test_stress_hand_computed_regressions.py` pins the new hand values (cluster factor 28/15 instead of 14/3). Re-running the calibration spike on the same 1,200 worlds (`spike/stress_test_calibration_results_2026-10-25.md`):

  | Check | False alarm (clean), before → after | Detection (severe), before → after |
  |---|---|---|
  | Parallel Trends | 14% → **20%** | 100% → 100% |
  | Spillovers | 8% → 9% | 100% → 100% |
  | Anticipation, Serial Correlation, Heterogeneous Effects | unchanged (not affected) | unchanged |

  The clean-world score fell from 92.2 to 90.8. At a nominal 10% level, Parallel Trends raised a false alarm on 20% of clean worlds. The old convention had been hiding a known weakness: the clustered Wald test of a default world's 9 leads, with 100 clusters of which 30 are treated, over-rejects.
- **Parallel Trends: wild cluster bootstrap since 2026-10-25** (user decision). Diagnosis on the same clean worlds:

  | Variant of the joint lead test | False alarms at 10% |
  |---|---|
  | Classical F (the Virtual World noise is i.i.d.) | 10.5% |
  | Clustered, F(q, G − 1), the previous test | 18.4% (1,000 worlds) |
  | Hotelling F(q, G − q) | 14% |
  | CR2 + Hotelling | 14% |
  | Hotelling on the 30 treated clusters | 3% |
  | **Wild cluster restricted bootstrap (Rademacher)** | **10.4%** (1,000 worlds) |

  The check now uses the bootstrap (Cameron, Gelbach & Miller 2008; MacKinnon & Webb 2017): it enumerates all 2^G sign patterns up to 9 units, and otherwise uses 999 draws with a fixed seed. Constant small-sample factors cancel, so the dummy-count question no longer matters for this check.

  Because a Rademacher p-value is at least 2/2^G, the check is N/A with fewer than 5 units: it could never warn at 10%, and a PASS would be misleading. Power, from 500 worlds per `differential_trend` level:

  | Level | low | medium | high | severe |
  |---|---|---|---|---|
  | Previous test | 22% | 54% | 92% | 100% |
  | Bootstrap | 14% | 37% | 83% | 99.8% |

  The drop is power that came from over-rejection. Calibration spike (`spike/stress_test_calibration_results_2026-10-25_bootstrap.md`): Parallel Trends 10% false alarms and 100% detection, clean-world score 92.8. Validation:
  - the Wald statistic equals statsmodels' clustered Wald;
  - the p-value equals an independent first-difference enumeration (`tests/test_stress_hand_computed_regressions.py`);
  - 5 of 5 mutants are caught.

  Runtime: 0.06 s on a default world, 1.8 s on 2,000 units.
- **Scope creep, and it already happened.** The original version of this idea had ten modules and two languages; this README initially cut it to one estimator and one diagnosis specifically to avoid that. The tripwire fired anyway: event study, cross-method recommendation, the full stress-test battery, code generation, and the French interface were all built before the four core acceptance criteria above were validated against a known package. Section 3 now documents what was actually delivered instead of leaving this README stale about it — but the underlying risk is unchanged: the four original acceptance criteria are still the real bar, and nothing on the delivered list above substitutes for validating the estimator itself.
- **The "Break My Design" score — recalibrated on 2026-10-06.** The hw4 spike (`spike/stress_test_calibration_results.md`) found three of the five checks useless:
  - Spillovers fired on 100% of threat-free worlds;
  - Heterogeneous Effects fired on 94%;
  - Serial Correlation never fired.

  The clean-world score was stuck at 57.6/100. The checks now test what their names say:
  - Spillovers: a DiD of adjacent vs. other controls;
  - Serial Correlation: within-unit residual autocorrelation, corrected for the fixed-effects bias;
  - Heterogeneous Effects: a variance-ratio test of treated vs. control pre/post changes;
  - Anticipation: a first-difference test;
  - Parallel Trends: a full-rank lead test (with a wild cluster bootstrap p-value since 2026-10-25).

  Re-running the spike with a dedicated threat lever for every check (`spike/stress_test_calibration_results_after_fix.md`, 200 replications each):

  | Check | False alarm (clean) | Detection (severe) |
  |---|---|---|
  | Parallel Trends | 14% | 100% |
  | Anticipation | 8% | 97% |
  | Spillovers | 8% | 100% |
  | Serial Correlation | 0% | 100% |
  | Heterogeneous Effects | 10% | 100% |

  The clean-world score is now 92.2/100 (90.8 after the cluster convention was aligned, then 92.8 with the Parallel Trends bootstrap, both on 2026-10-25; see above). A severe threat lowers it to 56–76. The remaining false alarms are the expected cost of testing at the 10% level; the score is still a diagnostic heuristic, not a proof.

### Statistical review of 2026-11-07

Every estimator and diagnostic was reread and probed. Corrected, with tests in `tests/test_statistical_corrections.py`:

- The DiD crashed on an empty outcome cell.
- The event study's standard errors bypassed the DiD's correction: 0.402 against 0.284 on the same two-period model.
- Callaway & Sant'Anna failed on non-consecutive periods, accepted a treatment that switches off (it now refuses), and left out always-treated units in silence (it now counts them).
- The normal DiD interval covered 87.8% with 10 units. The interval is now Student t with G − 1 degrees of freedom (91.2%), and few clusters raise a warning, since with 4 treated units of 40 it still covers only about 85%.
- A non-binary treatment and a treatment that switches off now raise warnings on the DiD.
- A passed pre-trend test read "plausible". It now reads "not rejected", and says why.
- **Identification Strength was replaced by a qualitative summary**, after being measured against the true bias: 91.7 at a bias of 21%, 91.5 with no threat, 72.5 at 320% (`docs/IDENTIFICATION_STRENGTH.md`). Older passages of this README that quote that score are the record of what was done then.
- A DiD under self-selection now says why parallel trends are doubtful.

A second review on new examples (`tests/test_independent_examples.py`) then found and corrected:

- Assignment was inferred from words in the outcome: "labour force participation" read as self-selection, "tax compliance" as a tax policy. It is now read from the treatment.
- An RCT, RDD, IV or matching was recommended with no comparison units, or with one treated unit. They now need both.
- With no question and an untouched form, DiD was still recommended. Nothing is now.
- Diagnosis flags fired on ordinary words: "income" as an outcome raised heterogeneity, "region" raised spillovers, "demand" raised endogeneity.
- A causal aim, once ticked, survived a change of question; the Recommendation page did not say when the form had changed since the diagnosis; a pre-test that did not reject appeared in green as "plausible".

Checked by hand and left as they are: DiD on a 2 x 2 table, RCT against the Neyman variance, IV against the Wald ratio, RDD on an exact jump, matching on exact matches, synthetic control on an exact combination. Rejection under a null effect was 5.0% for an RCT with 40 units, 3.5% for IV with 100 and 3.5% for RDD with 300 (400 runs each). The formulas of matching, IV, RDD, synthetic control and DML were also read against the code and their reference tests. Known simplifications that remain: the RDD manipulation check is a binomial comparison of counts, not a density test; the event study is TWFE, so under staggered adoption the page points to Callaway & Sant'Anna.

## 6. Running it

```bash
cd causal_lab
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py             # opens http://localhost:8501
```

**As a Python library.** The estimators, simulated worlds, checks and theory models can be used from your own scripts, without the interface. Install the package from GitHub (`pyproject.toml`; the dependencies are those of `requirements.txt` without Streamlit, which only the interface needs):

```bash
pip install "git+https://github.com/esst-prog2/CAUSAL-LAB-A-Virtual-Laboratory-for-Causal-Research"           # library
pip install "causal-lab[app] @ git+https://github.com/esst-prog2/CAUSAL-LAB-A-Virtual-Laboratory-for-Causal-Research"  # with Streamlit
```

```python
from causal_lab.simulation_engine.dgp import VirtualWorldConfig, generate
from causal_lab.estimators.did import estimate_did

df, truth = generate(VirtualWorldConfig(seed=1))     # a world whose effect is known
res = estimate_did(df)                               # TWFE DiD, SEs clustered by unit
print(res.att, res.se, res.ci_low, res.ci_high, truth["true_att"])
```

Your own data work the same way: `estimate_did(my_df, outcome_col=..., treatment_col=..., unit_col=..., time_col=..., cluster_col=...)`. Every module imports the others as `causal_lab.…`; `tests/test_package.py` checks this, that the library imports without Streamlit, and that the version and dependencies agree with `requirements.txt`.

`causal_lab/.streamlit/config.toml` makes the server listen on this machine only and turns off Streamlit's usage statistics, as the app promises ("Your data remain local"; "no data is sent anywhere"). To share the app on a network on purpose: `streamlit run app.py --server.address 0.0.0.0`.

**Online demo (Streamlit Community Cloud).** The same code runs as a public demo:
- **Address:** https://causal-lab-a-virtual-laboratory-for-causal-research-busavtyebb.streamlit.app (deployed on 2026-10-28). It is deployed from the fork `thierryzbarhame/CAUSAL-LAB-A-Virtual-Laboratory-for-Causal-Research`, kept in sync with this repository (`gh repo sync thierryzbarhame/CAUSAL-LAB-A-Virtual-Laboratory-for-Causal-Research`).
- **Why a fork:** the `esst-prog2` organization restricts OAuth App access, so Community Cloud may not read its repositories until an organization owner approves Streamlit.
- **Checked online:** a browser crawl of every page in EN and FR found no console error, no exception and no cut label. The only requests to other hosts are Streamlit's own usage statistics (`data.streamlit.io`), which Community Cloud enables whatever the config says; the online Settings page says so.
- **After a merge:** see [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for the reboot and a checklist.
- **Deploying:** at share.streamlit.io, sign in with GitHub and create an app with:
  - repository `esst-prog2/CAUSAL-LAB-A-Virtual-Laboratory-for-Causal-Research`;
  - branch `main`;
  - main file `causal_lab/app.py`;
  - Python 3.11 (under Advanced settings).

  Community Cloud installs `causal_lab/requirements.txt`. It reads only the repository-root `.streamlit/config.toml`, which repeats the theme; `tests/test_streamlit_config.py` keeps the two theme copies the same.
- **What changes online:** the app detects that it is not on `localhost`, from the address the browser used. It then replaces "Your data remain local" with a note that uploaded files are processed on the hosting server, and warns that connector requests, ACLED credentials included, pass through that server. For confidential data, run it on your own computer as above.
- **Limits of the free tier:** the app sleeps after a period without visitors and wakes on the next visit, which takes a minute. Memory is limited, so a large Monte Carlo is better run locally.

GitHub Actions (`.github/workflows/tests.yml`) runs the whole suite on every push and pull request twice, on Python 3.11: once with the newest versions pip resolves, once with exactly the minima of `requirements.txt`. It also runs `openspec validate --specs`.

Each file in `causal_lab/tests/` runs as a plain script (`python tests/test_card_krueger.py`) and needs nothing beyond `requirements.txt`. With pytest installed, which is a test runner and not an app dependency, `python -m pytest` from the repository root runs them all. The AppTest files drive the whole app and take about two minutes.

The stress-test calibration (1,200 simulated worlds, about 6 minutes) must be given a new output file; a relative name is taken from the `spike/` folder:

```bash
python spike/stress_test_calibration.py results_2026-10-16.md              # creates spike/results_2026-10-16.md
python spike/stress_test_calibration.py results_2026-10-16.md --overwrite  # replaces it, only if you mean to
```

Without an output name, or if the file already exists, the script stops before simulating anything and changes no file; `--overwrite` is the only way to replace a file. `spike/stress_test_calibration_results.md` (hw4, 2026-10-03) and `spike/stress_test_calibration_results_after_fix.md` (2026-10-06) are historical records; do not overwrite them. These rules are tested by `causal_lab/tests/test_calibration_output.py`, which runs a copy of the script in a temporary folder.

## 7. References and citing

**Bibliography.** Every method, check and model rests on published work. All of it is in one bibliography, `causal_lab/utils/references.py`, which has 65 entries:
- **In the app:** each method shows its sources, as "References: Author (Year)".
- **In the report:** the exported report lists the works behind what it used, in APA 7 style, with DOIs.
- **For LaTeX:** `docs/references.bib` holds the same entries in BibTeX, generated from that file. A test keeps the two in sync: regenerate it with `cd causal_lab && python utils/references.py > ../docs/references.bib`.

**Checked against Crossref.** `spike/check_references.py` compares every entry that has a DOI with its Crossref record: title, year, first author, number of authors, volume, issue and pages. On 2026-10-28 all agreed but one, which is listed as an exception:
- Skyrms (2004): Crossref gives the online date (2003); APA cites the copyright year printed in the book (2004).
- The first run also caught a wrong DOI, for Andreozzi (2004). It is now fixed.

**Reproducibility.** The report ends with:
- the versions of Python and of the packages that computed its numbers;
- the seed of every random draw (each one is seeded);
- how to cite Causal Lab.

**License.** The code is under the MIT License (see `LICENSE`): anyone may use, change and share it, keeping the copyright notice. The bundled data keep the terms of their sources: the Card & Krueger (1994) files come from David Card's public replication archive (see `causal_lab/data/card_krueger_1994/SOURCE.md`); the NSW files of Dehejia & Wahba (`causal_lab/data/lalonde_nsw/`) are distributed for attributable non-commercial use (CC BY-NC); `smoking.dta` (`causal_lab/data/prop99/`) comes from the authors' Stata `synth` package; and data fetched through the DHS, WorldPop and ACLED connectors fall under those providers' terms.

**Citing Causal Lab.** `CITATION.cff` gives the citation in the Citation File Format; GitHub shows it as "Cite this repository":

> Barhame, T. Z. (2026). *Causal Lab: A virtual laboratory for causal research* (Version 1.0) [Computer software]. https://github.com/esst-prog2/CAUSAL-LAB-A-Virtual-Laboratory-for-Causal-Research
