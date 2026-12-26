# Course coverage: the Causal Inference lectures against Causal Lab

The 24 lecture PDFs of the Causal Inference course (ELTE, kept outside the
repository) were read on 2026-12-14: each lecture's notions were listed from
its slide titles and searched in the code, and the doubtful hits were opened.
This is a map of what the app does with each notion, not a check of every
derivation. Updated as notions are added; the author works on it after the
demo of 15 December 2026, for their own use.

Status: **done** (implemented and tested), **partial**, **absent**.

| Lecture | Notion | Status | Where |
|---|---|---|---|
| 1-2 | Potential outcomes | done | every virtual world draws Y0 and Y1 |
| 1-2, 6 | DAGs, d-separation, back-door criterion and adjustment criterion, all valid / minimal / optimal adjustment sets; colliders (M-bias), post-treatment and overcontrol bias, selection and case-control bias, bias amplification (catalogue of Cinelli, Forney & Pearl 2024), with exact bias and precision in linear models | **done 2026-12-16** | `estimators/dag.py`, `tests/test_course_dag.py`; expander on the Matching page. The Heckman selection model is in the lecture 23 row (`estimators/selection_model.py`, done 2026-12-19); the do-calculus in the next row |
| 2 | The do-calculus: Pearl's three rules checked on any sets of any graph (G with arrows into X and out of Z removed, Z(W) for rule 3); the lecture's derivation of the adjustment formula from rules 2 and 3 (slide 25); identification beyond adjustment by the front-door criterion and its seven-step derivation, with the linear front-door estimator (bootstrap SE). The general identification algorithm (Shpitser & Pearl 2006) is not implemented | **done 2026-12-26** | `estimators/do_calculus.py`, `tests/test_course_do_calculus.py`; expander on the Matching page |
| 3 | HC (Huber-Eicker-White) variance, agnostic regression | done | `estimators/rct.py` (HC2) |
| 4 | Cluster-robust SE, small-sample G - 1, wild cluster bootstrap | done | `estimators/did.py` |
| 4 | Moulton factor; CR2 (Bell-McCaffrey adjustment) with Bell-McCaffrey / Imbens-Kolesár degrees of freedom (Pustejovsky & Tipton 2018); wild cluster bootstrap-t with Rademacher and Webb weights, compared by coverage as G and the number of treated clusters fall | **done 2026-12-19** | `estimators/cluster_small_sample.py`, `tests/test_course_cluster_small_sample.py`; expander on the RCT page |
| 3-4 | Design-based inference for a finite population: SRSWOR and SRSWR variances; cluster sampling, the bias of the ratio mean (the lecture's toy example) and the Horvitz-Thompson mean; the exact design effect and the clusters / units trade-off (Kish 1965); naive, cluster (normal and t), pairs cluster bootstrap (percentile and bootstrap-t, asymptotic refinement) and wild cluster bootstrap-t intervals | **done 2026-12-19** | `estimators/sampling_design.py`, `tests/test_course_sampling_design.py`; expander on the RCT page |
| 5 | Neyman variance, Lin covariate adjustment | done | `estimators/rct.py` |
| 5 | Fisher exact test of the sharp null | **done 2026-12-14** | `estimators/rct.py`, `tests/test_course_fisher.py` |
| 5 | SATE vs PATE, design and sampling variance, sharp variance bounds | **done 2026-12-17** | `estimators/sate_pate.py`, `tests/test_course_sate_pate.py`; expander on the RCT page |
| 7 | Nearest-neighbour matching, IPW, balance, effective sample size | done | `estimators/matching.py` |
| 7 | Coarsened exact matching (exact matching when covariates are discrete), overlap weights (ATO), entropy balancing; balance after each | **done 2026-12-14** | `estimators/weighting.py`, `tests/test_course_weighting.py`; rows of the matching table |
| 7 | M > 1 neighbours, calipers, propensity-score and genetic-weight distances (GenMatch-style search), bias correction on or off, equivalence tests of balance (Hartman & Hidalgo 2018) and the balance test fallacy | **done 2026-12-17** | `estimators/match_options.py` (equal to R Matching 4.10.15), `tests/test_course_match_options.py`; expander on the Matching page, on the page's data |
| 7 | Inference for matching with replacement: why the naive bootstrap fails (Abadie & Imbens 2008), the analytical variance, a weighted bootstrap with the matches fixed (Otsu & Rai 2017) and subsampling (Politis & Romano 1994) | **done 2026-12-19** | `estimators/matching_inference.py`, `tests/test_course_matching_inference.py`; expander on the Matching page |
| 7 | Covariate balance as the objective, under limits on the dispersion of the weights: stable balancing weights (Zubizarreta 2015) against entropy balancing and IPW, bootstrap SEs (Chattopadhyay, Hase & Zubizarreta 2020) | **done 2026-12-19** | `estimators/stable_balancing.py`, `tests/test_course_stable_balancing.py`; expander on the Matching page |
| 8 | DML partially linear model with cross-fitting | done | `estimators/dml.py` |
| 8 | AIPW (Neyman-orthogonal score for the ATE), cross-fitted | **done 2026-12-14** | `estimators/dml.py`, `tests/test_course_aipw.py`; binary treatment only |
| 8 | Regularization bias of ML plug-ins (outcome regression, IPW) and overfitting bias without cross-fitting, against cross-fitted AIPW | **done 2026-12-19** | `estimators/dml_biases.py`, `tests/test_course_dml_biases.py`; expander on the DML page |
| 9 | 2SLS, first-stage F, Anderson-Rubin, LATE | done | `estimators/iv.py` |
| 9 | Complier characteristics (Marbach & Hangartner 2020 decomposition = Abadie 2003 kappa weights; always- and never-takers; shares; compliers' E[Y(1)], E[Y(0)]) and the control function (linear = 2SLS, Durbin-Wu-Hausman exogeneity test, probit with generalized residual) | **done 2026-12-17** | `estimators/iv_compliers.py`, `tests/test_course_iv_compliers.py`; expander on the IV page (on the page's data, and on a simulated world) |
| 10 | Overidentification test | done | Break My Design |
| 10 | Tests of the LATE assumptions (Kitagawa, Huber-Mellace), judge IV (leave-one-out, JIVE, UJIVE, balance, monotonicity) | **done 2026-12-17** | `estimators/late_tests.py`, `estimators/judge_iv.py`, `tests/test_course_late_judge.py`; two expanders on the IV page |
| 10 | Shift-share instruments: 2SLS with location-level and exposure-robust (Adão-Kolesár-Morales) SEs, the shock-level regression of Borusyak-Hull-Jaravel, Rotemberg weights (Goldsmith-Pinkham-Sorkin-Swift) | **done 2026-12-17** | `estimators/shift_share.py`, `tests/test_course_shift_share.py`; expander on the IV page, on a simulated world |
| 10 | Checking exclusion with a placebo: the reduced form in a group where the first stage should be zero; the 2SLS estimate corrected by that reduced form (van Kippersluis & Rietveld 2018) and the union of intervals for a bounded direct effect (Conley, Hansen & Rossi 2012) | **done 2026-12-19** | `estimators/iv_exclusion.py`, `tests/test_course_iv_exclusion.py`; expander on the IV page |
| 11, 23 | Manski bounds (no assumption, MTR, MTS, MTR + MTS) and Lee bounds, Imbens-Manski intervals | **done 2026-12-14** | `estimators/bounds.py`, `tests/test_course_bounds.py`; Manski on the matching page, Lee on the RCT page when outcomes are missing |
| 11 | Balke-Pearl IV bounds: sharp bounds by linear program and closed form, with monotonicity, natural and worst-case bounds, Pearl's instrumental inequality, Imbens-Manski intervals | **done 2026-12-16** | `estimators/iv_bounds.py`, `tests/test_course_balke_pearl.py`; expander on the IV page (on the page's data when Y, D, Z are binary, and on a simulated world) |
| 11 | Extensive and intensive margins of an outcome with a mass at zero (Staub 2014): Lee bounds on the always-positive's effect, and covariate-tightened bounds that allow the direction of monotonicity to differ across cells (Lee 2009; Semenova 2025; Samii, Wang & Zhou 2026) | **done 2026-12-19** | `estimators/intensive_margin.py`, `tests/test_course_intensive_margin.py`; expander on the RCT page |
| 12 | TWFE, event study, joint pre-trend F, pre-test fallacy, Rambachan-Roth | done | `estimators/did.py`, `event_study.py`, `honest_did.py` |
| 12 | Equivalence test of pre-trends (smallest bound shown at 5%) | **done 2026-12-14** | `estimators/event_study.py`, `tests/test_course_equivalence.py` |
| 12 | Conditional parallel trends: regression with X × Post, outcome regression, IPW (Abadie 2005), doubly robust (Sant'Anna & Zhao 2020) | **done 2026-12-14** | `estimators/conditional_did.py`, `tests/test_course_conditional_did.py`; DiD tab and report |
| 12 | Triple differences (worked example with its own simulated data) | **done 2026-12-14** | `estimators/triple_diff.py`, `tests/test_course_triple_diff.py`; DiD tab |
| 12 | Bracketing (Ye et al.), continuous treatment (ATT(d \| d), average slope, TWFE) | **done 2026-12-17** | `estimators/did_bracketing.py`, `estimators/did_continuous.py`, `tests/test_course_did_extensions.py`; DiD tab |
| 12 | Power of DiD designs: exact TWFE variance with AR(1) errors, MDE and power curve, design table by units and periods, simulated size, power and coverage (CR1 normal, CR1 t, block bootstrap) | **done 2026-12-17** | `estimators/did_power.py`, `tests/test_course_did_power.py`; DiD tab |
| 13 | Callaway & Sant'Anna | done | `estimators/staggered_did.py` |
| 13 | Goodman-Bacon decomposition | **done 2026-12-14** | `estimators/bacon.py`, `tests/test_course_staggered.py` |
| 13, 24 | TWFE = VWATT + VWCT - ΔATT (Goodman-Bacon 2021, eq. 15) | **done 2026-12-20** | `estimators/bacon_att.py`, `tests/test_course_bacon_att.py`; expander under the Bacon decomposition on the staggered DiD tab, on a simulated panel with known Y(0) |
| 13 | Sun & Abraham interaction-weighted estimator | **done 2026-12-14** | `estimators/sun_abraham.py` (equal to R fixest sunab) |
| 13 | Imputation (Borusyak, Jaravel & Spiess 2024), DID_M (de Chaisemartin & D'Haultfoeuille 2020) | **done 2026-12-14** | `estimators/imputation_did.py`, `tests/test_course_imputation.py`; staggered tab and report |
| 13 | LP-DiD (variance-weighted, reweighted, pooled), matched DiD, Wooldridge extended TWFE | **done 2026-12-17** | `estimators/did_lp_etwfe.py`, `estimators/matched_did.py`, `tests/test_course_did_lp_etwfe.py`; staggered and DiD tabs |
| 13 | Bias-variance trade-off: Lal's (2025) F-test of cohort-specific event-study deviations; Chiu, Lan, Liu & Xu (2026) reanalysis | **done 2026-12-19** | `cohort_homogeneity_test` in `estimators/did_lp_etwfe.py`, `tests/test_course_did_hte.py`; expander on the staggered DiD tab, with the TWFE / imputation comparison on the page's data |
| 14 | Synthetic control, placebo-in-space inference, RMSPE | done | `estimators/synthetic_control.py` |
| 14 | Conformal inference (Chernozhukov, Wüthrich & Zhu 2021): sharp-null tests with q = 1, 2, inf, moving-block and i.i.d. permutations, confidence sets for a constant effect and per period, with synthetic control and DiD counterfactuals | **done 2026-12-16** | `estimators/conformal.py`, `tests/test_course_conformal.py`; expander on the Synthetic control page |
| 14 | Prediction intervals (Cattaneo, Feng & Titiunik 2021: in-sample weight error by simulated refits, gaussian or empirical out-of-sample bound), subsampling for the average effect (Li 2020), with the naive bootstrap and a noise-only interval for comparison | **done 2026-12-17** | `estimators/sc_inference.py`, `tests/test_course_sc_inference.py`; expander on the Synthetic control page, on the page's data |
| 14 | Demeaned synthetic control for imperfect pre-treatment fit (Ferman & Pinto 2021), penalized synthetic control and non-unique weights (Abadie & L'Hour 2021), sensitivity of the placebo p-value (after Firpo & Possebom 2018; parametrisation to be confirmed) | **done 2026-12-19** | `estimators/sc_refinements.py`, `tests/test_course_sc_refinements.py`; expander on the Synthetic control page |
| 15 | Synthetic DiD (unit and time weights, placebo variance) | **done 2026-12-14** | `estimators/sdid.py`, `tests/test_course_sdid.py`; row of the synthetic control table |
| 15 | Generalized synthetic control (interactive fixed effects), matrix completion | **done 2026-12-14** | `estimators/factor_models.py`, `tests/test_course_factor_models.py`; rows of the synthetic control table (placebo SE) and of the staggered table (unit bootstrap SE) |
| 15 | Partially pooled synthetic control for staggered adoption (Ben-Michael, Feller & Rothstein 2022): separate and pooled fit, the nu trade-off, intercept shift | **done 2026-12-19** | `estimators/pooled_sc.py`, `tests/test_course_pooled_sc.py`; expander on the staggered DiD tab (page's panel and a simulated factor panel, computed on demand) |
| 16-17 | Sharp and fuzzy RD (rdrobust), CJM density test, bandwidth sensitivity | done | `estimators/rdd.py` |
| 17 | Regression kink design (sharp with known rule, fuzzy, reduced form; p = 1, 2) | **done 2026-12-15** | `estimators/rd_kink.py` (rdbwselect "mserd" port), `rd_fit(p, deriv)` in `estimators/rdd.py`, `tests/test_course_rd_kink.py`; expander on the RD page |
| 17 | Discrete running variable: EHW and clustered-by-value SEs (Lee & Card 2008), honest intervals with the exact worst-case bias for |f''| <= M (Kolesár & Rothe 2018; Armstrong & Kolesár 2020), local randomization (Cattaneo, Frandsen & Titiunik 2015) | **done 2026-12-16** | `estimators/rd_discrete.py`, `tests/test_course_rd_discrete.py`; expander on the RD page (on the page's data when the running variable has at most 100 values and the design is sharp, and on a simulated world) |
| 17 | Boundary (geographic) RD: bivariate local linear at boundary points and their density-weighted average, distance-based pooled RD with and without segment fixed effects, Conley spatial HAC SEs, donut | **done 2026-12-17** | `estimators/boundary_rd.py`, `tests/test_course_boundary_rd.py`; expander on the RD page, on a simulated map |
| 18-19 | Power, MDE and sample size; Neyman allocation; covariates or blocks (R²), clusters (ICC), noncompliance (LATE) | **done 2026-12-14** | `estimators/power.py`, `tests/test_course_power.py`; design panel on the RCT page |
| 18-19 | Blocked (Neyman by block, block fixed effects) and matched-pair estimators (paired, Fogarty 2018, Bai-Romano-Shaikh 2022 SEs), matched quartets | **done 2026-12-15** | `estimators/blocked.py`, `tests/test_course_blocked.py`; design simulation on the RCT page |
| 18-19 | Factorial designs (long and short models, interaction MDE, policy effect at the status quo, pre-test distortion, three-arm comparison; Muralidharan, Romero & Wüthrich 2025) and cluster-randomized matched pairs (size-weighted estimator, cluster-robust, paired and pairs-of-pairs SEs) | **done 2026-12-17** | `estimators/factorial.py`, `tests/test_course_factorial.py`; two expanders on the RCT page |
| 18-19 | Threshold blocking (Higgins, Sävje & Sekhon 2016); matched tuples for multi-arm and factorial designs (Bai, Liu & Tabord-Meehan 2024); matched pairs with imperfect compliance (Bai, Guo, Shaikh & Tabord-Meehan 2025) | **done 2026-12-19** | `estimators/design_extensions.py`, `tests/test_course_design_extensions.py`; expander on the RCT page (three simulations, on demand) |
| 20 | Moderation: linear interaction model with the delta-method CME, binning estimator with the Wald test of linearity, kernel estimator with cross-validated bandwidth and bootstrap intervals (Hainmueller, Mummolo & Xu 2019), common support, confounded moderators, Simonsohn's (2024) curve and the CME versus structural estimand | **done 2026-12-18** | `estimators/moderation.py`, `tests/test_course_moderation.py`; expander on the RCT page (on the page's data with a numeric covariate as moderator, and on four simulated worlds) |
| 20 | Mediation (ACME, ANDE, ACDE by sequential g-estimation, Baron-Kenny/Sobel, rho sensitivity) | **done 2026-12-15** | `estimators/mediation.py`, `tests/test_course_mediation.py`; expander on the RCT page |
| 20 | Testing the sharp null of full mediation with the instrument-validity inequalities, and sharp lower bounds on the share of never- and always-takers with a direct effect (Kwon & Roth 2026) | **done 2026-12-19** | `estimators/mechanism_tests.py`, `tests/test_course_mechanism_tests.py`; expander on the RCT page |
| 20 | Experimental designs for mechanisms: why two separate experiments do not identify the ACME, the parallel design (no interaction) and the crossover design (no carry-over) (Imai, Tingley & Yamamoto 2013; Imai, Keele, Tingley & Yamamoto 2011) | **done 2026-12-19** | `estimators/mediation_designs.py`, `tests/test_course_mediation_designs.py`; expander on the RCT page |
| 20, 24 | The intermediate outcome test: gamma = pi_up - pi_down, the stratum decomposition of the ACME, why gamma-hat = 0 does not rule out the mechanism, and the effect-homogeneity restriction behind ACME = gamma x beta | **done 2026-12-20** | `estimators/intermediate_outcome.py`, `tests/test_course_intermediate_outcome.py`; expander on the RCT page. Blackwell et al. (2024), cited in the lecture, is not on Crossref and is not cited |
| 21 | Interference: exposure mapping on a known network (Horvitz-Thompson, Hajek, Aronow-Samii variance), two-stage randomization (Hudgens-Halloran direct, indirect, total, overall effects) | **done 2026-12-15** | `estimators/interference.py`, `tests/test_course_interference.py`; simulated experiments on the RCT page. Spatial interference and contagion added 2026-12-17 (next rows) |
| 21 | Contagion in a placebo-controlled design (Nickerson 2008): direct and secondary effects, S / T, the no-placebo comparison, the naive peer regression (Manski 1993), sensitivity of the contagion effect to other paths (Imai & Jiang 2020) | **done 2026-12-17** | `estimators/contagion.py`, `tests/test_course_contagion.py`; expander on the RCT page |
| 21 | Spatial interference: AME(d) of Wang, Samii, Chang & Aronow (2025), Horvitz-Thompson and Hajek on circle averages, spatial HAC SEs, sharp-null band | **done 2026-12-17** | `estimators/spatial_interference.py`, `tests/test_course_spatial_missing.py`; expander on the RCT page |
| 22 | Bonferroni, Holm, Romano-Wolf (permutation), Benjamini-Hochberg, Benjamini-Yekutieli | **done 2026-12-14** | `estimators/multiple_testing.py`, `tests/test_course_multiple_testing.py`; RCT with other outcomes |
| 22 | The classical omnibus test: Hotelling's T^2 and the SUR Wald test of the joint significance of the effects, and why it is non-directional, against the directional index and Bonferroni (Hotelling 1931; Zellner 1962) | **done 2026-12-19** | `estimators/omnibus.py`, `tests/test_course_omnibus.py`; expander on the RCT page |
| 22 | Summary indices: sum score, ICW (Anderson 2008, with bootstrap), latent outcome (one-factor MIMIC by ML), inverse regression (Wald with HC2, randomization p-value) | **done 2026-12-15** | `estimators/summary_index.py`, `tests/test_course_summary_index.py`; table under the multiple-testing family on the RCT page |
| 23 | Missing data under MAR: complete case, regression, IPW, imputation, AIPW for missing outcomes (bootstrap SEs); missing covariates by the five strategies of Zhao & Ding (2024) | **done 2026-12-17** | `estimators/missing_data.py`, `tests/test_course_spatial_missing.py`; expander on the RCT page (bounds were already on the RCT and matching pages) |
| 23 | Testing attrition bias with baseline outcomes: IVal-R and IVal-P restrictions, mean and randomization tests, why the differential attrition rate test is neither necessary nor sufficient (Ghanem, Hirshleifer & Ortiz-Becerra 2026); selection into administrative data: naive bias and bounds as a function of the share of discriminatory stops (Knox, Lowe & Mummolo 2020) | **done 2026-12-19** | `estimators/attrition.py`, `estimators/admin_records.py`, `tests/test_course_attrition_admin.py`; two expanders on the RCT page |
| 23 | Double sampling of attriters combined with worst-case bounds (Coppock, Gerber, Green & Kern 2017) | **done 2026-12-19** | `estimators/double_sampling.py`, `tests/test_course_double_sampling.py`; expander on the RCT page |
| 23 | Selection modeling for outcomes missing not at random: Heckman's two-step with and without an exclusion restriction, series control function (Heckman 1979; Das, Newey & Vella 2003; Newey 2009; Puhani 2000) | **done 2026-12-19** | `estimators/selection_model.py`, `tests/test_course_selection_model.py`; expander on the RCT page |

Order chosen for the additions (agent's proposal, to be confirmed): Fisher
exact test; Goodman-Bacon decomposition and Sun & Abraham; AIPW in DML; Manski
and Lee bounds; equivalence test of pre-trends; Holm and Benjamini-Hochberg;
power and MDE.

## Validation notes

### Fifth coverage pass: single words, 2026-12-19

Words of six letters or more that recur in the lectures and appear nowhere in
the code, the texts or the docs (about 400, nearly all ordinary English or
garbled notation). The technical ones, read in context: matched quartets
(lecture 18), Z-bias (6), mean reversion in matched DiD (13), the TWFE weights
(13) and Hudgens-Halloran saturation (21) were already covered under other
words; two were not and were added.

**Stable balancing weights (lecture 7).** 200 draws of 1000 units, 100
bootstrap draws: bias / SD / coverage / effective sample size of the controls.

| World | IPW | Entropy | SBW, delta 0 | SBW, delta 0.02 | SBW, delta 0.1 |
|---|---|---|---|---|---|
| moderate overlap | 0.000 / 0.083 / 96.0% / 370 | -0.000 / 0.073 / 96.5% / 368 | -0.000 / 0.073 / 95.0% / 398 | +0.030 / 0.074 / 93.0% / 413 | +0.150 / 0.081 / 45.5% / 469 |
| poor overlap | 0.006 / 0.223 / 88.5% / 92 | -0.004 / 0.107 / 95.5% / 85 | 0.001 / 0.094 / 96.5% / 126 | +0.029 / 0.093 / 95.5% / 136 | +0.141 / 0.095 / 65.0% / 177 |
| outcome nonlinear in X1 | +0.023 / 0.187 / 91.5% / 197 | +0.021 / 0.109 / 92.0% / 191 | +0.138 / 0.093 / 68.5% / 242 | +0.174 / 0.094 / 58.5% / 255 | +0.315 / 0.099 / 8.0% / 309 |

In the nonlinear world only the means are balanced; entropy balancing stays
nearly unbiased because its weights have the form of the true logit
propensity (Zhao & Percival 2017), stable balancing weights do not.

**Omnibus test (lecture 22).** 1000 draws of 400 units, 4 outcomes
correlated at 0.5, effects of 0.15 SD, rejection at 5%:

| Effects | Hotelling | SUR Wald | ICW index | Bonferroni |
|---|---|---|---|---|
| none | 4.8% | 5.2% | 4.4% | 4.8% |
| all positive | 25.5% | 27.3% | 46.2% | 36.4% |
| opposite signs | 95.3% | 95.8% | 5.0% | 47.6% |
| one outcome, 0.3 | 89.1% | 89.6% | 14.4% | 70.8% |

### Sixth coverage pass: the lecture 24 review, 2026-12-20

The review lecture was read item by item against the app. Matrix completion,
Neyman allocation and the MDE, the convex hull of synthetic control, the Bacon
weights and the forbidden comparison, exposure mappings: all already there.
One item was not: the decomposition of the TWFE coefficient into VWATT, VWCT
and ΔATT. It needs Y(0), so it runs on a simulated panel (10 periods, never
treated, adoption at 4 and at 7, a third of the units each). Noise-free
values:

| Case | TWFE | VWATT | VWCT | ΔATT | true ATT |
|---|---|---|---|---|---|
| constant effect 1, parallel trends | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 |
| late cohort effect 3 | 2.091 | 2.091 | 0.000 | 0.000 | 1.727 |
| effect growing by 0.5 per period | 1.636 | 1.955 | 0.000 | 0.318 | 2.227 |
| early cohort trend +0.2 per period | 1.273 | 1.000 | 0.273 | 0.000 | 1.000 |

The identity holds to 1e-10 on every panel tested; TWFE equals an OLS
regression with unit and period dummies; ΔATT and VWCT equal their hand
derivations (3.5 x growth x the later-vs-earlier weight; trend x (5, 3, -3.5)
x the weights of the three affected 2x2s).

A second item was only touched on: the intermediate outcome test of lecture
20. It is now its own expander on the RCT page. 1000 draws of 2000 units per
experiment (T randomized; M randomized at T = 0):

| Case | gamma | true ACME | gamma x beta | test rejects gamma = 0 | product CI covers ACME |
|---|---|---|---|---|---|
| T moves M up for 30%, down for 30%, opposite M -> Y effects | 0 | 0.6 | 0 | 3.9% | 0.0% |
| same M -> Y effect for everyone | 0.3 | 0.3 | 0.3 | 100% | 95.1% |
| units moved up respond more (2 against 0.5) | 0.4 | 0.8 | 0.44 | 100% | 0.0% |
| T moves M, M does nothing | 0.3 | 0 | 0 | 100% | 95.0% |

The review's pen-and-paper exercises are tests now
(`tests/test_course_review_exercises.py`): the synthetic control toy of
lecture 14 (exact weights 1/2, 1/2, 0; none for the shifted unit) and the
4 x 3 completion of lecture 15 (GSynth with one factor fills in 12 and 4, the
rank-one answer; the additive model and matrix completion with its
cross-validated penalty give 8.25 and 5.25). Writing that test found a bug:
matrix completion crashed with a raw ValueError when no cross-validation fold
held out a cell (tiny panels). A fold now holds out one eligible cell, and the
estimator refuses with a message when none exists; results on larger panels
are unchanged (the extra draw happens only in that case).

### Fourth coverage pass: recurring phrases, 2026-12-19

Every two-word phrase repeated at least six times in the lectures and absent
from the code, the texts and the docs was listed (about 150, most of them
headers, notation or examples). Read in context, two named material the app
did not have: the first half of lecture 4 (cluster sampling of a finite
population) with lecture 3's sampling designs, and lecture 4's pairs cluster
bootstrap and asymptotic refinement. "Strict exogeneity" (lecture 15) is a
caution already stated with the factor models; "marginal causal effects"
(lecture 21) are the Hudgens-Halloran effects of `estimators/interference.py`;
"noise covariates" (lectures 7-8) is a figure from a cited simulation, not a
method.

One population of 200 clusters of 20 (intracluster correlation 0.2, skewed
cluster means), 500 SRSWOR samples of H clusters, 199 bootstrap draws,
coverage of the 95% interval for the population mean:

| H | naive | cluster, normal | cluster, t(H-1) | pairs percentile | pairs bootstrap-t | wild bootstrap-t |
|---|---|---|---|---|---|---|
| 5 | 74.6% | 85.2% | 92.8% | 79.0% | 92.2% | 91.0% |
| 10 | 75.6% | 89.6% | 93.4% | 87.0% | 92.0% | 92.6% |
| 30 | 77.4% | 94.4% | 95.2% | 94.4% | 95.4% | 96.4% |
| 10, unequal sizes | 64.4% | 80.2% | 83.6% | 82.0% | 86.8% | 88.6% |

With unequal sizes tied to the cluster means the ratio mean is biased by
-0.181 / -0.033 / -0.020 at H = 10 / 30 / 60, the Horvitz-Thompson mean by
-0.037 / +0.015 / +0.006 with a larger SD; in that population no interval
covers well (34-41% at H = 10, 51-76% at H = 30-60), a few large clusters
with extreme means holding much of the total.

### Third coverage pass: method keywords, 2026-12-19

The second pass searched for authors; this one searched the 24 lectures for
about 150 method keywords (from "Anderson-Rubin" to "wild bootstrap") and
listed those absent from the code and the texts. Six were left: "lasso" and
"stepped wedge" appear only in lists (DML nuisances; designs "for next
class", not covered there), "rerandomization" only in a list of further
topics; three named a method the lecture teaches and were added the same
day. The Monte Carlo settings were fixed before the runs and not tuned
afterwards.

**Exclusion placebo (lecture 10).** 500 draws of 2000 units, 30% in the
zero-first-stage group, pi = 0.5, beta = 1, delta = 0.3:

| Scenario | Placebo test rejects | 2SLS bias (coverage) | Corrected bias / RMSE (coverage) | Union covers |
|---|---|---|---|---|
| exclusion holds | 4.6% | -0.006 (95.4%) | -0.018 / 0.209 (95.8%) | 100% |
| direct effect 0.2 | 54.8% | +0.397 (0%) | -0.018 / 0.209 (95.8%) | 100% |
| direct effect 0.2 larger in the zero group | 98.8% | +0.397 (0%) | -0.421 / 0.473 (52.6%) | 100% |
| first stage 0.2 in the zero group | 98.8% | +0.397 (0%) | -0.421 / 0.473 (52.6%) | 100% |
| 10% in the zero group | 24.8% | +0.398 (0%) | -0.029 / 0.362 (95.2%) | 100% |

The first-stage check in the zero group rejects 92.8% when that first stage
is 0.2 and 4.0% when it is 0. The correction removes the bias when its two
conditions hold, at a cost in precision (RMSE 0.209 against 0.076).

**Mediation designs (lecture 20).** 500 draws of 2000 units per design (40%
compliers, 20% always, effect of T 0.5, of M 1): bias (coverage).

| Scenario | ACME(1), ACME(0) | Two experiments, vs ACME(0) | Parallel, vs ACME(1) / ACME(0) | Crossover, ACME(1) / ACME(0) |
|---|---|---|---|---|
| base | 0.4, 0.4 | -0.002 (94.6%) | -0.005 (94.8%) / same | -0.004 (95.8%) / -0.004 (93.8%) |
| M effect +1 among compliers, 15% defiers | 0.65, 0.65 | -0.301 (0%) | -0.005 (95.2%) / same | -0.005 (94.0%) / -0.006 (93.8%) |
| T x M interaction 1 | 0.8, 0.4 | -0.002 (94.6%) | -0.306 (39.8%) / +0.094 (88.6%) | -0.004 (95.6%) / -0.004 (93.8%) |
| carry-over 0.5 | 0.4, 0.4 | -0.002 (94.6%) | -0.005 (94.8%) / same | -0.004 (95.8%) / +0.496 (0%) |

**Selection models (lecture 23).** 200 draws of 2000 units, b = 1, rho =
0.6, 100 bootstrap draws: bias / SD (coverage).

| Scenario | Complete cases | Heckman with W | Heckman without W | Series (cubic) |
|---|---|---|---|---|
| normal errors | -0.080 / 0.056 (70.0%) | -0.000 / 0.058 (94.5%) | +0.007 / 0.193 (99.5%) | -0.000 / 0.058 (93.5%) |
| skewed errors | -0.084 / 0.065 (74.0%) | +0.006 / 0.067 (92.5%) | +0.096 / 0.222 (95.0%) | -0.003 / 0.067 (92.5%) |
| weak W (0.1) | -0.142 / 0.050 (23.0%) | +0.004 / 0.102 (96.0%) | +0.004 / 0.127 (94.5%) | +0.026 / 0.181 (99.0%) |
| no selection (rho = 0) | -0.001 / 0.059 (94.5%) | -0.002 / 0.060 (94.0%) | +0.015 / 0.213 (96.5%) | -0.002 / 0.060 (94.0%) |

On 5 samples of 200,000 units with skewed errors the biases are +0.006
(Heckman), -0.002 (series) and +0.088 (Heckman without W): in this world the
exclusion restriction matters more than normality.

### Second coverage pass: the lectures' text, 2026-12-19

The first pass read slide titles. This one listed every author cited in the
body of the 24 lectures and searched the code, the texts and the bibliography
for each; of the 65 (lecture, name) pairs not found, the ones that name a method (not an
example, a date or a dataset) were read in context. Seven notions were
missing and were added the same day. Each check below is a Monte Carlo on
simulated data, run once with the settings stated; none was tuned afterwards.

**Few clusters (lecture 4).** CR1 and the homoskedastic SE equal statsmodels'
to 1e-8; the exact expectation of CR2 under i.i.d. errors equals the true
variance (0.020173 both); Bell-McCaffrey df = G - 2 in a balanced design.
Coverage of 95% intervals, 500 draws per G (clusters of 30, ICC 0.2):

| Design | G | homoskedastic | CR1 normal | CR1 t(G-1) | CR2 + BM df | WCR Rademacher | WCR Webb | mean BM df |
|---|---|---|---|---|---|---|---|---|
| half treated | 6 | 53.2% | 84.2% | 91.8% | 95.6% | 93.2% | 91.2% | 4.0 |
| half treated | 10 | 52.0% | 91.2% | 94.2% | 94.8% | 95.0% | 94.4% | 8.0 |
| half treated | 50 | 50.4% | 93.0% | 93.8% | 93.8% | 92.8% | 94.8% | 48.0 |
| 20% treated, unequal sizes, treated SD x2 | 6 | 44.8% | 60.0% | 73.0% | 93.6% | 90.4% | 91.8% | 2.0 |
| same | 10 | 36.8% | 54.2% | 60.6% | 96.2% | 89.8% | 92.4% | 1.6 |
| same | 50 | 30.2% | 82.4% | 82.6% | 94.4% | 94.2% | 94.0% | 7.2 |

The simulated variance over the homoskedastic one was 6.8 to 7.7 against a
Moulton factor of 6.8. What matters is the number of treated clusters.

**Inference for matching (lecture 7).** Abadie & Imbens' (2008) design, 500
draws, mean SE over the simulated SD (coverage):

| N1, controls per treated | Abadie-Imbens | naive bootstrap | weighted bootstrap | subsampling |
|---|---|---|---|---|
| 100, 0.5 | 0.98 (93.6%) | 0.96 (93.4%) | 0.97 (94.6%) | 0.92 (93.2%) |
| 100, 4 | 1.02 (95.4%) | 1.18 (98.2%) | 1.01 (96.0%) | 0.99 (94.6%) |
| 400, 0.5 | 0.96 (94.2%) | 0.93 (93.2%) | 0.95 (94.2%) | 0.91 (92.4%) |
| 400, 4 | 0.92 (92.4%) | 1.06 (95.2%) | 0.92 (93.0%) | 0.90 (91.2%) |

The naive bootstrap's SE sits 14-16% above the analytical one with four
controls per treated at both sizes: its error does not vanish with N.

**ML plug-ins and cross-fitting (lecture 8).** 150 draws of 1000 units, true
ATE 1 (bias / SD / RMSE): outcome-regression plug-in 0.097 / 0.081 / 0.126;
IPW plug-in 0.254 / 0.060 / 0.261; AIPW with in-sample forests 0.079 / 0.081 /
0.113 with a mean SE of 0.046, coverage 56.7%; cross-fitted AIPW -0.053 /
0.112 / 0.123, mean SE 0.126, coverage 97.3%. Cross-fitting makes the interval
valid; at this size a bias of -0.053 remains and the RMSE is no better than
the plug-in's.

**Intensive margin (lecture 11).** 500 draws of 2000 units. With monotonicity,
Lee bounds contain tau_P in 98.4% (width 0.774) and the within-cell bounds in
93.2% (width 0.597), intervals 100%; the naive comparison is biased by -0.173.
With the treatment lowering participation in one cell, the pooled bounds
contain tau_P in 45.8% only, the within-cell bounds in 100%.

**Synthetic control refinements (lecture 14).** 15 donors, 20 pre-periods.
Treated level outside the donors' range (500 draws): bias / RMSE -0.152 / 0.690
for the SC, 0.006 / 0.216 demeaned, -0.162 / 0.701 penalized. Treated unit
inside the hull with 5 pre-periods (200 draws): exact SC solutions differ by
0.136 on average; RMSE 0.094 for an exact solution against 0.193 penalized,
so the penalty buys uniqueness at a cost when there is no interpolation bias.
Placebo test at 10% (16 units): 5.8% rejections when the treated unit is
drawn like the donors (exact 6.25%), 53% without effect when it fits better
than the donors.

**Full mediation (lecture 20).** 500 draws of 2000 units. Under full
mediation the Kitagawa test rejects in 0%, while the regression direct effect
is wrongly significant in 35% (M endogenous). Direct effect 0.3 on
never-takers: rejection 68.8% (99.8% with 8000 units), mean lower bound 0.105
against a true share of 0.227. A direct effect on always-takers only: 3.4%.

**Double sampling (lecture 23).** 500 draws of 1000 units; complete cases
biased by +0.065. Manski bounds 0.40 wide without follow-up, 0.08 with any
follow-up share at 80% response; Imbens-Manski coverage 98.6-99.8%; with full
response, point identification and 95.0-95.6% coverage.

### Coverage gaps found on 2026-12-19 (lectures 13, 15, 18-19, 23)

A pass over every slide title of the 24 lectures found six notions the table
had not listed (the earlier rows for lectures 13, 15, 18-19 and 23 were
incomplete). They were added as "absent" rows the same day and then
implemented. References checked on Crossref: Ghanem, Hirshleifer &
Ortiz-Becerra (2026), JHR 61(2) 690-731 (the slides say 2023, the working
paper); Knox, Lowe & Mummolo (2020), APSR 114(3) 619-637; Chiu, Lan, Liu &
Xu (2026), APSR 120(1) 245-266; Ben-Michael, Feller & Rothstein (2022),
JRSS-B 84(2) 351-381 (the slides say 2021, the working paper); Higgins,
Sävje & Sekhon (2016), PNAS 113(27) 7369-7376 (the slides cite "Sävje
(2015)"); Bai, Liu & Tabord-Meehan (2024), QE 15(2) 279-330; Bai, Guo,
Shaikh & Tabord-Meehan (2025), JBES 43(3) 627-642 (the slides say 2024).
Lal (2025) was not found on Crossref: the test is implemented from the
slide's description and not cited in the bibliography.

Attrition tests (500 experiments of 2000 units per scenario, rejection at 5%):

| Scenario | Rate test | IVal-R mean / KS | IVal-P mean / KS | Estimate covers ATE-R / ATE |
|---|---|---|---|---|
| Ignorable, equal rates | 4.8% | 5.6 / 4.4% | 7.0 / 4.8% | 93.8 / 93.6% |
| Different rates, response unrelated to outcomes | 100% | 5.6 / 4.2% | 4.6 / 3.8% | 95.0 / 95.0% |
| Same selection in both arms | 3.4% | 5.4 / 4.0% | 100 / 100% | 93.0 / 75.0% |
| Selection in one arm, equal rates | 4.8% | 100 / 100% | 100 / 100% | 0.6 / 0.2% |

Administrative records (1000 populations of 100,000 encounters, rho = 1/3):
naive bias -0.099 for the effect among recorded minority stops (truth
0.080), coverage 0%; corrected estimate at the true rho bias +0.001,
coverage 95.3%; with rho from benchmark stop rates 92.3%; bounds contained
the white-stop and all-stop effects in 100%. Agent's choice, to be
confirmed: the point identification of the minority-stop effect given rho
and the bounds are derived in the module from the stated assumptions, not
copied from Knox et al.'s propositions.

Lal's test (400 panels of 300 units, 8 periods, two cohorts): size 4.0%;
power 27.5 / 88 / 100% for a cohort gap of 0.25 / 0.5 / 1. Static TWFE
bias 0.000 (h = 0), +0.063 (0.5), +0.125 (1); imputation unbiased with SEs
about 6% larger. With identical cohorts and an effect growing 0.2 per
period, the test rejects 4% while static TWFE is biased by -0.139. Agent's
choice, to be confirmed: post-treatment horizons only, ETWFE cells with
CR1 SEs, F with (q, G - 1) degrees of freedom.

Partially pooled SCM (300 panels, 10 treated units, truth 1.2): with
parallel trends all unbiased, RMSE 0.43 separate / 0.41 partial / 0.41
pooled / 0.59 DiD, jackknife coverage 91-94%; with treated loadings shifted
on a trending factor, bias +0.46 / +0.40 / +0.45 / +0.91 and coverage
78 / 82 / 80 / 57%: partial pooling best, none unbiased. Agent's choices, to
be confirmed: normalization by the separate solution's imbalances, default
nu = q_pool / q_sep, donors untreated through each unit's last horizon,
jackknife SEs over treated units (not the paper's inference).

Design refinements: see the `dx.validation` text (threshold blocks cut the
largest within-block distance from 3.19 to 0.61 and the SD from 0.204 to
0.186 against greedy pairs; tuples cut the interaction SD from 0.357 to
0.208; the pairs-of-pairs LATE SE covered 95.5%). Agent's choices, to be
confirmed: greedy pairing as the fixed-pair comparator; the spread of block
differences as the threshold-block SE (conservative, 99-99.8%); the K-unit
pairs-of-tuples variance and the matrix pairs-of-pairs LATE variance are
derived here as generalizations of Bai, Romano & Shaikh (exact for K = 2),
not copied from Bai, Liu & Tabord-Meehan or Bai, Guo, Shaikh &
Tabord-Meehan.

### Moderation (lecture 20), 2026-12-18

References checked on Crossref: Hainmueller, Mummolo & Xu (2019), Political
Analysis 27(2) 163-192 (the slides say 2018, the online date); Simonsohn
(2024), AMPPS 7(1) 25152459231207787; Callen et al. (2025), EDCC 73(3)
1439-1474 (the slides' figure, cited as 2018). The lecture's "Hainmueller et
al. (2025)" on the CME estimand was not found on Crossref and is not cited;
the point is explained in the section's text. Population check: in
Simonsohn's world the linear interaction coefficient is 2 rho / (1 + rho^2)
(0.94 for rho = 0.7, 2 million draws), not the CME slope 2 rho.

| World (400 experiments, n = 1000) | Linear CME coverage (w = -1, 0, 1) | Binning | Kernel | Wald rejects | Other |
|---|---|---|---|---|---|
| Linear | 91.8 / 91.5 / 93.0% (94.0 / 95.1 / 94.8% on 4000) | 91.8 / 95.2 / 93.0% | 90.0 / 91.0 / 93.5% | 6.5% | D x W rejects 100% |
| Inverted U | 36.8 / 0 / 39.2% | 89.0 / 91.5 / 92.0% | 89.2 / 59.2 / 89.5% (bias -0.12 at 0) | 100% | D x W rejects 5.2% |
| Confounded (rho 0.7) | 95.2 / 94.8 / 95.2% | 96.2 / 95.5 / 95.2% | 94.8 / 92.0 / 94.0% | 4.5% | with D x Z, D x W covers 0: 95.5% |
| Simonsohn (rho 0.7) | 0.2 / 94.0 / 1.2% | 92.8 / 95.5 / 90.5% | 81.8 / 95.2 / 85.5% | 100% | with D^2, D x W covers 0: 95.8% |
| Linear, skewed W | 92.8 / 92.2 / 93.0% | 92.2 / 94.8 / 93.2% | 90.8 / 89.0 / 93.2% | 7.2% | |

Binning coverage is against the CME at each bin median; kernel intervals are
pointwise percentile bootstrap intervals (100 draws) with the bandwidth held
at its cross-validated value, so they cover the smoothed effect and
undercover where the effect bends sharply. Agent's choices, to be confirmed:
Gaussian kernel, bandwidth grid 0.1-2 SD by 5-fold CV, grid from the 5th to
the 95th percentile, points with an effective n under 5 per arm left empty,
HC1 throughout, no cluster bootstrap and no uniform bands.

### Contagion (lecture 21), 2026-12-17

References checked on Crossref: Nickerson (2008), APSR 102(1) 49-57; Imai &
Jiang (2020), JRSS-A 183(4) 1637-1657 (the slides say 2019, the online
date); Manski (1993), REStud 60(3) 531-542. Simulation (1000 experiments,
3000 two-voter households per arm, 30% answer, answering households 15
points more likely to vote): T unbiased, coverage 94.8%; S unbiased, 95.3%;
S / T 97.1%; without the placebo arm bias +0.106 (0%); naive regression of
y2 on y1 0.83 for a contagion parameter of 0.6 and 0.33 with none. With
another path of the message to person 2 (zeta 0.019) the interval for S
covered the contagion effect 86.5% of the time. Agent's choice, to be
confirmed: the sensitivity analysis is on the size of the other path
(delta = S - zeta), not Imai & Jiang's parameterization.

### Boundary RD, factorial designs, spatial interference, MAR missing data (lectures 17-23), 2026-12-17

References checked on Crossref: Keele & Titiunik (2015), Political Analysis
23(1); Dell (2010), Econometrica 78(6); Cattaneo, Titiunik & Yu (2026),
Journal of Econometrics 256, 106266 (the distance-based methods paper; the
slides cite a 2026 review by the same authors); Conley (1999), Journal of
Econometrics 92(1); Kelly (2019), SSRN 10.2139/ssrn.3398303 (published as
Conley & Kelly 2025, Journal of International Economics 153); Muralidharan,
Romero & Wüthrich (2025), REStat 107(3); Imai, King & Nall (2009),
Statistical Science 24(1); Bai, Liu, Shaikh & Tabord-Meehan (2024), Journal
of Econometrics 245(1-2); Wang, Samii, Chang & Aronow (2025), AOAS 19(1);
Zhao & Ding (2024), JASA 119(545); Robins, Rotnitzky & Zhao (1994), JASA
89(427), and (1995), JASA 90(429). Exact checks are in the four test files;
the figures below are in the expanders' validation captions.

Boundary RD (200 maps, 3000 locations, h = 0.15, truth 1.0):

| Scenario | Location average | Pooled, FE, HC1 | Pooled, FE, Conley | Pooled, no FE |
|---|---|---|---|---|
| independent noise: coverage | 94.0% | 94.5% | 94.0% | 95.5% |
| spatial noise, range 0.1 | 87.0% | 88.5% | 91.5% | 92.0% |
| spatial noise, range 0.05 | 71.0% | 75.0% | 89.5% | 79.5% |
| spillover +1 within 0.03: bias | -0.495 | -0.498 | -0.498 | -0.491 |
| curved boundary (0.25): coverage | 92.5% | 95.0% | 91.5% | 94.0% |

Donut bias under the spillover, donuts 0 / 0.01 / 0.02 / 0.05: -0.498,
-0.279, -0.104, -0.003. Not reproduced: the Keele-Titiunik bias of pooling
without segment effects (none in this world).

Factorial (2000 experiments, N = 960, A and B 0.2, interaction -0.2,
status quo without B): coverage of the policy effect of A by the long model
95.0%, short model 65.6% (bias -0.100), pre-test 74.8%, three-arm trial
95.4% (power 72.1% vs 58.2% for the long model). Interaction -0.4: short
12.6%, pre-test 85.6%.

Cluster matched pairs (2000 experiments, 40 clusters, log-size SD 0.8, ICC
0.1): SD 0.279 unmatched vs 0.191 matched; coverage unmatched CR 88.5%,
matched CR 98.8%, paired 89.65%, pairs of pairs 88.15%; with 400 clusters
95.2%, 100%, 94.9%, 93.8%. Agent's choice, to be confirmed: the BRS
pairs-of-pairs formula on size-adjusted contrasts as a stand-in for the
BLSTM estimator.

Spatial interference (200 experiments, 100 points, Bernoulli 0.5, HAC
cutoff 2): HT unbiased, coverage 93-94%; Hajek SD about half of HT's but
bias about -0.06 at every distance (finite-sample normalization effect,
-beta 2 pi / (N - 1)), coverage 86.5-91.5%; under the sharp null the band
rejects 3.5-6.5%.

MAR missing data (300 experiments, N = 1000, 70% observed): complete case
+0.67; imputation, IPW, AIPW unbiased (93.7-95.0%). Outcome model wrong:
imputation -0.207, AIPW -0.017. Response model wrong: IPW -0.126, AIPW
-0.005. Both wrong: all biased. MNAR on the treated: all biased (+0.14 to
+0.17). Missing covariate: complete case -0.208 (21.4%); SDs unadjusted
0.129, complete covariate 0.104, single imputation 0.089, indicator and
pattern methods 0.073. Agent's choices, to be confirmed: a logistic response
model with D x X interactions, nonparametric bootstrap within arms (200
draws), one partly missing covariate in the covariate world.

### Synthetic control prediction intervals and subsampling (lecture 14), 2026-12-17

References checked on Crossref: Cattaneo, Feng & Titiunik (2021), JASA
116(536) 1865-1880; Li (2020), JASA 115(532) 2068-2083. Checks
(`tests/test_course_sc_inference.py`): the weights are the synthetic control
estimator's simplex weights; the interval arithmetic (gap minus in-sample
and out-of-sample bounds); no in-sample error when the treated unit is an
exact convex combination; reproducibility; a 60-panel coverage check.

Monte Carlo (400 panels per scenario, 90% level; 10 donors from a two-factor
model with stationary AR(1) factors and donor-specific levels; treated unit =
0.5, 0.3, 0.2 of three donors plus noise SD 0.5; effect 1). Per-period
columns: coverage of the effect in each post period. Average columns:
coverage of the average effect.

| Pre / post periods | PI gaussian | PI empirical | naive gap +- z sigma | Subsampling | Naive bootstrap | Noise only |
|---|---|---|---|---|---|---|
| 30 / 10 | 97.0% | 94.3% | 85.1% | 85.8% | 82.5% | 78.0% |
| 15 / 10 | 95.8% | 90.1% | 82.3% | 87.0% | 84.0% | 73.0% |
| 100 / 10 | 97.4% | 96.6% | 88.8% | 90.0% | 90.2% | 89.0% |
| 30 / 50 | 97.1% | 94.4% | 85.6% | 85.5% | 82.0% | 64.5% |
| 100 / 50 | 97.2% | 96.1% | 88.6% | 88.5% | 86.0% | 81.2% |

Reading: the prediction intervals are conservative, as Bonferroni bounds
should be. For the average effect, the weight error matters most when the
post period is long (the post-period noise averages out, the weight error
does not); subsampling beats the naive bootstrap and the noise-only interval
but reaches the nominal level only with a long pre-period, as Li's theory
requires. Two fixes were found by this simulation and kept: the residual
variance is divided by T0 minus the free weights (in-sample residuals
under-state the noise: 0.46 for a true 0.50 with 30 pre-periods), and the
subsampling draws are rescaled by sqrt(m / (T0 - m)) (a finite-population
correction; with sqrt(m / T0) the draws captured about 70% of the weight
error's SD). An earlier world with random-walk factors (non-stationary,
outside Li's setting) gave 82% for subsampling at 100 pre-periods; the
stationary world is the one documented. Agent's choices, to be confirmed:
the constraint set centred at the estimated weights without CFT's
localization, m = T0^(2/3), the finite-population correction, alpha/4 tails
for each bound.

### Power of DiD designs (lecture 12), 2026-12-17

References checked on Crossref: Burlig, Preonas & Woerman (2020), Journal of
Development Economics 144, 102458; Weiss, "How much should we trust modern
difference-in-differences estimates?", OSF preprint 10.31219/osf.io/bqmws,
posted 2026-08-11 (the slides cite it as Weiss 2024; the posted version is
dated 2026). Exact checks (`tests/test_course_did_power.py`): in a balanced
single-event panel the TWFE coefficient equals the difference of the units'
post-minus-pre means and its unit-clustered CR1 SE, computed from those
contrasts, equals statsmodels' (1e-12, two panels); the AR(1) contrast
variance matches 200,000 simulated draws (2%); at the MDE the analytic power
is 80%.

Simulation (2000 panels per scenario, half treated, 5 + 5 periods, SD 1,
effect 0.3 unless stated): rejection rate with no effect (size), rejection
rate with the effect (power) and coverage.

| Scenario | Analytic SE | SD of estimates | Analytic power | CR1 normal: size / power / coverage | CR1 t(N-1) | Block bootstrap |
|---|---|---|---|---|---|---|
| 50 units, rho 0.5 | 0.243 | 0.243 | 23.4% | 4.0% / 21.2% / 95.2% | 3.7% / 19.9% / 96.0% | 5.6% / 25.0% / 93.4% |
| 10 units, rho 0.5 | 0.544 | 0.548 | 8.6% | 6.4% / 11.0% / 92.8% | 4.4% / 7.6% / 95.2% | 11.1% / 16.7% / 88.0% |
| 20 units, rho 0.5 | 0.385 | 0.383 | 12.2% | 5.3% / 11.0% / 94.4% | 4.2% / 9.0% / 95.7% | 8.2% / 15.5% / 92.0% |
| 50 units, rho 0.9 | 0.199 | 0.200 | 32.5% | 4.0% / 28.9% / 95.6% | 3.8% / 27.2% / 96.0% | 5.6% / 34.2% / 93.8% |
| 50 units, rho 0 | 0.179 | 0.178 | 38.9% | 3.6% / 34.2% / 96.2% | 3.1% / 32.9% / 96.8% | 5.6% / 40.6% / 93.7% |
| 200 units, rho 0.5, effect 0.15 | 0.122 | 0.117 | 23.4% | 4.8% / 21.7% / 97.0% | 4.6% / 21.1% / 97.0% | 5.8% / 26.1% / 95.8% |

Reading: with homogeneous effects in a balanced design the clustered SE is
close to exact and t(N-1) critical values fix the small over-rejection with
10 units; the block bootstrap's extra power is over-rejection (11% size with
10 units). Weiss's simulations, where the block bootstrap helps, study other
estimators and data, which this simulation does not reproduce. Assuming
independence over time gives an MDE of 0.501 instead of 0.682 with 10
periods, but 1.121 instead of 0.792 with 2 periods (rho 0.5, 50 units): the
error goes either way. Agent's choice, to be confirmed: AR(1) errors and a
single event, where the variance is exact; staggered adoption is left to the
simulation-based tools of the staggered tab.

### Shift-share instruments (lecture 10), 2026-12-17

References checked on Crossref: Autor, Dorn & Hanson (2013), AER 103(6);
Borusyak, Hull & Jaravel (2022), REStud 89(1); Adão, Kolesár & Morales
(2019), QJE 134(4); Goldsmith-Pinkham, Sorkin & Swift (2020), AER 110(8).
Exact checks (`tests/test_course_shift_share.py`): the 2SLS estimate equals
the closed-form IV and the BHJ shock-level regression (1e-10, three worlds);
the exposure-robust SE equals the AKM formula; the Rotemberg weights sum to
one and recombine the just-identified industry estimates into the 2SLS
estimate (1e-10).

Monte Carlo (400 draws of the shocks and the local noise; shares and industry
unobservables held fixed by the design seed, the AKM/BHJ thought experiment;
300 locations, effect -1; OLS averaged about +0.22):

| Scenario | 2SLS median | 2SLS SD | Location-robust coverage | Exposure-robust coverage |
|---|---|---|---|---|
| default (40 industries, industry unobservables SD 1) | -1.009 | 0.475 | 86.5% | 90.0% |
| no industry unobservables | -1.033 | 0.347 | 95.8% | 91.8% |
| industry unobservables SD 2 | -1.039 | 0.730 | 69.0% | 88.8% |
| 150 industries | -1.052 | | 94.8% | 95.2% |
| shocks correlated with the unobservables (0.5) | -0.291 | | 27.5% | 37.8% |

Reading: the location-level SE ignores the correlation among locations with
similar shares and under-covers as industry unobservables grow; the
exposure-robust SE fixes most of it but needs many small shocks: with 40
industries of uneven size it still under-covers (about 90%), with 150 it is
at nominal. When the shocks are not as good as random, no SE helps.
Agent's choice, to be confirmed: the default world keeps 40 industries so
that the remaining under-coverage is visible.

### Extended TWFE, LP-DiD and matched DiD (lecture 13), 2026-12-17

References checked on Crossref: Wooldridge (2025), Empirical Economics 69(5);
Dube, Girardi, Jordà & Taylor (2025), Journal of Applied Econometrics 40(7);
Daw & Hatfield (2018), Health Services Research 53(6). Exact checks
(`tests/test_course_did_lp_etwfe.py`): the extended TWFE cell effects equal
the imputation estimator's (1e-10, three worlds) and the unit-fixed-effects
regression's; the reweighted LP-DiD equals Callaway & Sant'Anna with
not-yet-treated controls at every horizon (1e-10); an LP-DiD horizon equals
OLS on the clean sample built by hand; every estimator recovers a constant
effect exactly in a noiseless panel; the matched event study is the mean
within-pair DiD.

Staggered virtual worlds (200 seeds, 100 units, 30 treated in cohorts 10-15,
constant ATT -0.5): bias, RMSE and 95% coverage of the overall effect.

| Estimator | Bias | RMSE | Coverage |
|---|---|---|---|
| extended TWFE (CR1) | -0.002 | 0.101 | 92.0% |
| imputation (BJS conservative SE) | -0.002 | 0.101 | 94.0% |
| LP-DiD pooled 0-4, variance-weighted | -0.015 | 0.211 | 90.5% |
| LP-DiD pooled 0-4, reweighted | -0.016 | 0.212 | 89.5% |
| Callaway & Sant'Anna, not-yet-treated | -0.012 | 0.217 | 93.0% |

The CR1 SEs averaged 0.093 (ETWFE) and 0.189 (reweighted LP-DiD) for
sampling SDs of 0.101 and 0.211: 8-10% too small with 30 treated clusters.
ETWFE and imputation share their point estimates; LP-DiD, which uses only the
period before treatment as baseline, is about twice as variable.

Matched DiD, 300 worlds per scenario (100 treated, 400 never-treated, 8
periods, event at period 4, effect 1). Cells: bias, coverage, mean placebo
coefficient at t* - 2.

| Scenario | No matching | Matched on X | Matched on pre-outcome | Matched on both |
|---|---|---|---|---|
| trends depend on X | +0.750, 0.0%, -0.298 | +0.072, 91.0%, -0.033 | +0.803, 0.7%, +0.140 | +0.418, 9.3%, +0.146 |
| parallel trends, level gap 1 | +0.000, 96.7%, +0.002 | +0.001, 95.7%, -0.005 | +0.373, 14.0%, +0.243 | +0.321, 27.3%, +0.195 |
| same, rho 0.9 | -0.000, 95.3%, +0.000 | +0.002, 95.7%, -0.002 | +0.109, 67.7%, +0.046 | +0.096, 74.7%, +0.035 |
| parallel trends, no level gap | +0.000, 96.7%, +0.002 | +0.001, 95.7%, -0.005 | -0.002, 96.3%, +0.004 | -0.008, 95.0%, +0.001 |

Reading: matching on the covariate that drives trends removes most of the
bias (greedy one-to-one matching leaves +0.072); matching on a pre-period
outcome creates bias when populations differ in level, through regression to
the mean, and the placebo coefficient before the event shows it.

### Bracketing and continuous-dose DiD (lecture 12), 2026-12-17

The lecture cites "Ye et al. (2021)", the working-paper version; the article
is Ye, Keele, Hasegawa & Small (2024), JASA 119(547), and Callaway,
Goodman-Bacon & Sant'Anna appeared in the AER (2026, 116(12)); both checked on
Crossref. No R package (contdid) is installed, so the checks are identities
and simulations (`tests/test_course_did_extensions.py`).

Bracketing, 300 worlds of 100 units per group, 6 periods, treatment from
period 4, exposures to the common shock: treated 0.3, a 1.0, b -0.5.

| World | Estimated bounds contain the ATT | Interval covers the ATT | Interval covers the identified set | Median width of the bounds | Pre-period check passes |
|---|---|---|---|---|---|
| bracket holds | 95.3% | 100% | 94.3% | 1.53 | 67.3% |
| bracket fails (treated exposure 1.5) | 5.7% | 27.0% | 94.3% | 1.53 | 0.0% |
| no common shock (parallel trends hold) | 35.3% | 99.0% | 99.0% | 0.09 | 6.0% |
| 20 units per group | 88.3% | 100% | 94.7% | 1.45 | 39.0% |
| treated exposure equal to a's | 55.3% | 97.0% | 94.3% | 1.53 | 10.7% |

Reading: the union interval covers the identified set at about the nominal
rate (94.3% for at least 95%, within simulation error) and is conservative
for the ATT. The pre-period check catches a clear failure but also rejects
worlds where the bracket holds with trends close together: opposite signs of
the placebo DiDs are a weak signal, and the bracket must rest on the argument
about exposures.

Continuous dose, 200 worlds of 2,000 units per scenario (30% untreated,
log-normal doses with mean 2, gains with SD 0.5), 199 bootstrap draws. Cells:
bias and coverage of ATT^o; true average slope of ATT(d | d); true average
causal response; bias and coverage of the estimated average slope; coverage
of the causal response by the same interval; mean TWFE coefficient; pointwise
coverage of ATT(d | d) between the 10th and 90th dose percentiles.

| Scenario | ATT^o | Slope of ATT(d \| d) | Causal response | Slope estimate | Covers causal | TWFE | Band |
|---|---|---|---|---|---|---|---|
| linear | -0.000, 98.0% | 1.000 | 1.000 | +0.004, 96.0% | 96.0% | 1.000 | 94.3% |
| concave | -0.001, 94.0% | 0.388 | 0.388 | +0.004, 95.0% | 95.0% | 0.510 | 94.6% |
| convex | -0.001, 98.5% | 2.055 | 2.055 | +0.006, 96.0% | 96.0% | 2.004 | 94.0% |
| concave, selection 0.8 | -0.001, 98.5% | 0.971 | 0.350 | -0.000, 96.0% | 0.0% | 0.824 | 95.2% |
| concave, selection -0.5 | -0.001, 94.5% | 0.024 | 0.413 | +0.004, 93.0% | 0.0% | 0.313 | 95.7% |

Reading: parallel trends with the untreated is enough for ATT(d | d) and
ATT^o, which are estimated without bias. The slope across doses is causal only
without selection on gains; with selection it can be far above or below the
causal response. TWFE matches the average response only for a linear effect.

### SATE and PATE (lecture 5), 2026-12-17

The lecture cites "Samii & Aronow (2013)"; Crossref dates the article 2012
(Statistics & Probability Letters 82(2)), and that is the reference used.
Exact checks (`tests/test_course_sate_pate.py`): the Neyman variance equals
statsmodels' HC2 variance of the difference in means; Lin's estimate and HC2
SE equal statsmodels' interacted regression; the comonotone covariance equals
the sorted pairing when the arms have the same size and is unchanged when
units are replicated, which checks the quantile merging for unequal arms.

Monte Carlo, a fixed population of 10,000 (unless stated), samples of 200,
half treated, 4,000 draws of a sample and of an assignment within it. Each
variance cell: formula / simulated. Each estimator cell: mean variance
estimate, coverage of the SATE / of the PATE by the 95% normal interval.

| Scenario | Design | Sampling | Total | Neyman | Correlation 1 | Aronow-Green-Lee | Lin, HC2 |
|---|---|---|---|---|---|---|---|
| constant effect | 0.0399 / 0.0400 | 0.0000 / 0.0000 | 0.0399 / 0.0400 | 0.0399, 94.6% / 94.6% | 0.0398, 94.6% / 94.6% | 0.0394, 94.5% / 94.5% | 0.0202, 94.7% / 94.7% |
| heterogeneous (SD 1), rho 0 | 0.0445 / 0.0447 | 0.0049 / 0.0047 | 0.0494 / 0.0493 | 0.0495, 96.2% / 95.3% | 0.0489, 96.0% / 95.1% | 0.0485, 95.8% / 95.0% | 0.0300, 95.9% / 94.8% |
| rho +0.8 | 0.0672 / 0.0675 | 0.0048 / 0.0049 | 0.0720 / 0.0726 | 0.0721, 95.8% / 94.9% | 0.0681, 95.3% / 94.3% | 0.0676, 95.2% / 94.2% | 0.0383, 94.9% / 94.0% |
| SD 1.5, rho -0.8 | 0.0171 / 0.0171 | 0.0112 / 0.0105 | 0.0283 / 0.0274 | 0.0285, 98.9% / 95.4% | 0.0272, 98.6% / 94.8% | 0.0270, 98.6% / 94.7% | 0.0185, 98.9% / 93.3% |
| skewed effects, SD 3 | 0.0869 / 0.0904 | 0.0463 / 0.0443 | 0.1334 / 0.1344 | 0.1331, 97.7% / 94.8% | 0.1136, 97.0% / 92.8% | 0.1106, 96.7% / 92.5% | 0.1141, 98.0% / 94.1% |
| population 400 | 0.0396 / 0.0403 | 0.0024 / 0.0025 | 0.0421 / 0.0423 | 0.0445, 96.0% / 95.8% | 0.0441, 95.9% / 95.7% | 0.0437, 95.9% / 95.7% | 0.0298, 96.4% / 95.7% |
| population = sample (200) | 0.0389 / 0.0387 | 0.0000 / 0.0000 | 0.0389 / 0.0387 | 0.0440, 96.0% / 96.0% | 0.0434, 95.8% / 95.8% | 0.0430, 95.7% / 95.7% | 0.0320, 96.3% / 96.3% |
| N = 40, 30% treated | 0.2915 / 0.2937 | 0.0251 / 0.0241 | 0.3179 / 0.3161 | 0.3169, 94.2% / 93.7% | 0.3108, 94.2% / 93.5% | 0.3000, 93.7% / 92.8% | 0.2140, 94.4% / 92.7% |

Reading: the Neyman variance matches the total variance of an infinite
population whatever the effects, so it is the right one for the PATE; for the
SATE it is conservative, most when the effect falls with Y(0). The tighter
SATE variances gain little with normal outcomes and are not valid for the
PATE when effects are skewed. Lin's adjustment halves the variance here
because X explains half of Y(0). With N = 40 all intervals lose about a point
(normal critical values).

### LATE tests and judge designs (lecture 10), 2026-12-17

No R or Stata implementation is installed, so the checks are exact identities
(`tests/test_course_late_judge.py`). Kitagawa: the interval probabilities equal
a brute-force count, and the statistic equals a loop over every pair of grid
points (rel 1e-12). Huber-Mellace: the four moments equal the trimmed means
computed by hand, and the joint p-value is four times the smallest. Judges:
with judges nested in locations the closed-form projections give the same
2SLS estimate and robust SE as linearmodels' IV2SLS on the judge dummies
(1e-14), the same first-stage F as the dense regressions, the same JIVE1 as the
dense leave-one-out fit, and the same UJIVE. An app call with 500 judges takes
under a second instead of 35-60 s with the dense regressions.

LATE tests, 300 worlds of 2,000 observations per row, 199 bootstrap draws
(the app uses 300). Types differ in Y(0): never-takers -1, compliers 0,
always-takers 1, defiers -2.5; effect 1.

| World | Kitagawa rejects | Huber-Mellace rejects |
|---|---|---|
| no compliers (least favourable null), 30% always-takers | 5.7% | 0.0% (154 runs; the others had a negative complier share) |
| valid: 50% compliers, 20% always-takers | 0.0% | 0.0% |
| direct effect of Z on Y = 1 | 0.0% | 0.0% |
| direct effect of Z on Y = 2 | 99.7% | 79.3% |
| 10% defiers (40% compliers) | 100% | 44.0% |
| 20% defiers (40% compliers) | 100% | 100% |

Reading: both tests hold their size (Kitagawa's is exact only at the least
favourable null and conservative elsewhere). They detect a violation only when
it makes an implied complier density negative: a direct effect of 1 standard
deviation went unnoticed every time, so passing the tests is weak evidence for
the instrument. Kitagawa's test, which uses the whole distribution, is more
powerful than the four mean inequalities.

Judge designs, 300 worlds of 5,000 cases per row (true effect 1, endogeneity
1; medians and coverage of 95% intervals):

| World | OLS | 2SLS, judge dummies | Leave-one-out (= JIVE1) | UJIVE | Balance, either covariate rejects | Negative subgroup first stage |
|---|---|---|---|---|---|---|
| 50 judges | 2.997, 0.0% | 1.175, 75.3% | 0.987, 96.0% | 0.991, 95.3% | 10.3% | 0.0% |
| 500 judges | 2.990, 0.0% | 2.025, 0.0% | 1.006, 94.3% | 1.010, 94.3% | 8.3% | 0.0% |
| 500 judges in 50 locations | 3.014, 0.0% | 2.044, 0.0% | 0.775, 87.7% | 1.019, 93.0% | 15.7% | 0.0% |
| 50 judges, rank reversal 0.75 | 3.066, 0.0% | 2.293, 7.3% | 0.953, 95.3% | 0.998, 95.0% | 9.7% | 99.0% |

Reading: with ten cases per judge, 2SLS on the dummies is two thirds of the way
to OLS; the leave-one-out leniency removes that bias but not the one many
location effects create, which UJIVE removes. Two balance tests at 5% should
reject together about 9.8% of the time; 15.7% with 50 locations suggests the
HC1 SEs are a little small there. With a constant effect non-monotone judges do
not bias the estimators (the estimand changes only when effects differ); the
subgroup check flagged them in 99% of the worlds and never in monotone ones.

### Matching choices (lecture 7), 2026-12-17

Reference: R 4.6.1, Matching 4.10.15, `Match(estimand = "ATT", ties = TRUE,
replace = TRUE, Var.calc = 1)` on two matching worlds (n = 300 and 500), 18
configurations (`tests/test_course_match_options.py`): M = 1, 2, 3, 4;
calipers 0.1, 0.25, 0.5; Mahalanobis, the logit propensity score, and a
weight matrix; bias correction on and off. Estimates and the number of treated
dropped are equal to 1e-8 in every case, standard errors to 1e-8 without a
caliper. Reproducing R needed three of its conventions, read in its source:
ties judged on squared distances; a caliper in population SDs that restricts
the candidates, a treated unit being dropped when fewer than M controls lie
within it; and, for sigma², the sample variance of the unit and all its tied
nearest neighbours. With a caliper R divides the SE by the number of all
treated units, the dropped ones included, each adding est² (Rmatch: `iot.t`,
`YCAUS = 0`). The app keeps the Abadie-Imbens SE of the treated kept;
`R_CALIPER_SE = True` reproduces R exactly for one matching variable and to
about 1e-3 with several covariates (a further difference in R's C code was not
traced).

The genetic weights are not GenMatch's: a diagonal weight per covariate on the
Mahalanobis coordinates, chosen by scipy's differential evolution (12
generations of 6 per weight) to minimize the largest absolute standardized
difference, where GenMatch maximizes the smallest p-value of t and KS tests.

Monte Carlo, 150 matching worlds of 1,000 units per row (true ATT of the
treated kept for the caliper):

| Confounding | Variant | Bias | RMSE | Coverage | Mean largest abs. std. diff. | All equivalent (δ = 0.2) | All t-tests p > 0.05 | Treated dropped |
|---|---|---|---|---|---|---|---|---|
| 1 | M = 1, bias corrected | +0.006 | 0.096 | 96.0% | 0.058 | 100% | 0% | 0% |
| 1 | M = 1, no correction | +0.110 | 0.146 | 82.7% | 0.058 | 100% | 0% | 0% |
| 1 | M = 4, bias corrected | +0.008 | 0.086 | 95.3% | 0.090 | 100% | 0% | 0% |
| 1 | caliper 0.25, bias corrected | +0.002 | 0.108 | 94.0% | 0.015 | 100% | 67% | 39.4% |
| 1 | propensity score | +0.006 | 0.104 | 98.7% | 0.077 | 73% | 83% | 0% |
| 1 | genetic weights | +0.006 | 0.096 | 96.7% | 0.033 | 100% | 2% | 0% |
| 2 | M = 1, bias corrected | +0.019 | 0.142 | 92.7% | 0.145 | 87% | 0% | 0% |
| 2 | M = 1, no correction | +0.505 | 0.528 | 12.7% | 0.145 | 87% | 0% | 0% |
| 2 | M = 4, bias corrected | +0.014 | 0.119 | 92.7% | 0.212 | 9% | 0% | 0% |
| 2 | caliper 0.25, bias corrected | +0.011 | 0.115 | 97.3% | 0.024 | 100% | 23% | 50.9% |
| 2 | propensity score | +0.007 | 0.174 | 98.7% | 0.145 | 34% | 41% | 0% |
| 2 | genetic weights | +0.018 | 0.141 | 95.3% | 0.089 | 100% | 0% | 0% |

Reading: the bias correction matters most; more neighbours trade balance for
variance; the caliper buys balance with half the treated; the t-tests "fail"
the best-balanced matchings and "pass" the noisier propensity-score matching,
which is the balance test fallacy the equivalence test avoids.

### Complier characteristics and the control function (lecture 9), 2026-12-17

The lecture cites "Marbach and Hainmueller (2020)"; Crossref lists the
article as Marbach & Hangartner (2020), Political Analysis 28(3), and that is
the reference used. No R package (ivdesc) is installed. Exact checks
(`tests/test_course_iv_compliers.py`): the decomposition equals Abadie's
kappa-weighted means in every sample (largest gap 1e-15 on 50 worlds); the
type means weighted by the shares give back the sample mean; the compliers'
E[Y(1)] - E[Y(0)] is the Wald estimate; the linear control function equals
2SLS from linearmodels (3e-14) with 0, 1 or 2 controls, and its exogeneity
test equals the regression Durbin-Wu-Hausman test computed with statsmodels.

Coverage of the population values (computed on 2,000,000 units), 300 worlds
of 2,000 observations per scenario, 199 bootstrap draws:

| Scenario | LATE / ATE | Complier share | Compliers' X, W | E[Y(1)], E[Y(0)] of compliers | LATE (Wald) | 2SLS | Linear CF | Probit CF: mean, coverage of LATE / ATE | Exogeneity test rejects |
|---|---|---|---|---|---|---|---|---|---|
| default (normal, constant effect) | 1.000 / 1.000 | 95.3% | 96.3%, 97.0% | 95.7%, 95.0% | 93.3% | 94.3% | 94.3% | 1.003, 95.0% / 95.0% | 100% |
| heterogeneous effect (0.5 X) | 0.943 / 1.000 | 95.3% | 96.3%, 97.0% | 96.3%, 95.0% | 93.3% | 94.7% | 96.0% | 0.802, 91.0% / 84.7% | 100% |
| skewed first-stage error | 1.000 / 1.000 | 96.0% | 95.0%, 95.0% | 97.3%, 94.7% | 95.3% | 96.3% | 96.3% | 0.826, 81.7% / 81.7% | 100% |
| no endogeneity | 1.000 / 1.000 | 95.3% | 96.3%, 97.0% | 94.3%, 96.3% | 95.3% | 94.3% | 94.7% | 1.000, 94.7% / 94.7% | 4.3% |

Reading: the probit control function is right only when its first stage and
the joint normality hold and the effect is constant; it then gains precision.
As the lecture says, it is more sensitive to misspecification than 2SLS.

### Discrete running variable (lecture 17), 2026-12-16

No R package is installed (RDHonest, rdlocrand). Exact checks
(`tests/test_course_rd_discrete.py`): the point estimate and EHW standard
error equal those of `rd_fit` on the RD page (300 fits, largest gap 4e-15);
the worst-case bias B(M), computed as M times the integral of the absolute
weight function, is attained by the least-favourable function whose second
derivative is the sign of that function (200 random designs, relative gap
1e-7), and is on average 0.51 times the simple bound (M/2) Σ|w|(x - c)².

Coverage of the true effect (0.5), 500 worlds of 1,000 observations per row,
slope 0.5, noise SD 1, bandwidth 0.6 unless stated; median CI length in
brackets. "Honest, true M" uses M = |f''| of the world; "rule of thumb" the
global-quartic M of Armstrong & Kolesár (2020).

| Values per side | f'' | h | EHW | Clustered by value | Honest, true M | Honest, rule of thumb | Local randomization (k = 1) |
|---|---|---|---|---|---|---|---|
| 5 | 0 | 0.6 | 96.0% (0.95) | 15.0% (0.08) | 96.0% (0.95) | 100.0% (4.51) | 88.2% (0.55) |
| 5 | 2 | 0.6 | 93.8% (0.95) | 16.8% (0.09) | 95.6% (1.01) | 100.0% (4.49) | 92.6% (0.55) |
| 10 | 0 | 0.6 | 96.2% (0.74) | 67.2% (0.38) | 96.2% (0.74) | 100.0% (2.86) | 93.6% (0.79) |
| 10 | 2 | 0.6 | 95.6% (0.74) | 69.2% (0.39) | 96.6% (0.80) | 100.0% (2.86) | 94.2% (0.79) |
| 25 | 0 | 0.6 | 96.0% (0.70) | 86.4% (0.57) | 96.0% (0.70) | 100.0% (2.74) | 95.2% (1.26) |
| 25 | 2 | 0.6 | 95.2% (0.70) | 85.8% (0.57) | 96.8% (0.76) | 100.0% (2.71) | 95.2% (1.26) |
| 10 | 8 | 0.6 | 87.4% (0.75) | 66.8% (0.49) | 99.2% (1.24) | 100.0% (2.94) | |
| 10 | 8 | 1.0 | 63.0% (0.57) | 90.6% (0.91) | 100.0% (2.11) | 100.0% (6.69) | |
| 25 | 8 | 1.0 | 89.6% (0.56) | 96.2% (0.74) | 100.0% (2.08) | 100.0% (6.82) | |

Reading: clustering by value under-covers badly with few values (with two
values on a side the local line runs through both cell means and that side's
clustered variance is zero, a test checks it), as Kolesár & Rothe (2018)
warn; EHW intervals fail when the curvature is large relative to the
bandwidth; honest intervals with the true M always cover. The rule-of-thumb
M was far above the truth (median 30 for f'' = 8, and large for f'' = 0
because the quartic's second derivative is noisy at the ends of the support),
so its intervals over-cover and are 3 to 6 times longer. The local
randomization difference in means is biased by the slope between the two
values (mean bias +0.105 for a predicted +0.100 with 5 values per side), so
its coverage drops when the values are far apart.

### Balke-Pearl bounds (lecture 11), 2026-12-16

No R package (causaloptim, bpbounds) is installed. Exact checks
(`tests/test_course_balke_pearl.py`): on 500 random distributions of the 16
response types the closed form of Balke & Pearl (1997) equalled the linear
program (1e-6), every true ATE lay inside its bounds and the lower bound was
attained by a type distribution reproducing the data; on 600 random
distributions of (Y, D) given Z the program was infeasible exactly when
Pearl's instrumental inequality failed; without defiers, monotonicity never
narrowed the bounds and the Wald estimate equalled the compliers' LATE. The
sharp bounds were narrower than the natural (mean-independence) bounds for
only 2.4% of 2,000 random type distributions, by at most 0.17; in the app's
simulated worlds the two coincide.

Bootstrap (200 draws) coverage of the population bounds by estimate ± 1.96
SE, 300 worlds per row (population bounds computed from the type shares):

| World | Population bounds | Lower covered | Upper covered |
|---|---|---|---|
| default, n = 2,000 | [0.060, 0.660] | 93.0% | 95.3% |
| default, n = 500 | [0.060, 0.660] | 93.3% | 92.0% |
| compliers 0.1, n = 2,000 | [-0.060, 0.840] | 92.0% | 94.7% |

The Imbens-Manski interval covered the true ATE (inside the set) in 100% of
worlds in every scenario, as expected when the ATE is not near a bound.

### Conformal inference (lecture 14), 2026-12-16

No implementation is installed (the authors' R code is not on CRAN). Exact
checks (`tests/test_course_conformal.py`): the moving-block p-value is the
rank among the T cyclic shifts; without noise the true effect has p = 1; the
DiD residuals ignore unit levels and common shocks; the bounds of each
confidence set are accepted and points just outside are rejected.

Size at alpha = 0.1, two-way fixed-effects panels (30 periods, 10 after, 10
donors), 1,000 panels, null true:

| Shocks | Model | Moving block, q = 1 | i.i.d., q = 1 |
|---|---|---|---|
| i.i.d. | DiD | 10.5% | 10.9% |
| | synthetic control | 10.7% | 10.3% |
| AR(1), rho = 0.6 | DiD | 10.9% | 15.5% |
| | synthetic control | 11.6% | 16.3% |

With q = inf no test rejected: the p-value cannot fall below about T*/T =
1/3, the chance that the largest residual falls in the post block (stated
in the app).

The app's synthetic control world (factor model, 20 donors, 20 + 10
periods, effect -2), 200 worlds, 95% sets:

| Model | Constant effect: coverage, median length | Per period: coverage, median length | Rejects "no effect" (moving block / i.i.d., q = 1) |
|---|---|---|---|
| synthetic control | 94.5%, 8.29 | 96.0%, 1.87 | 22.5% / 54.0% |
| DiD (misspecified) | 92.5%, 3.73 | 81.5%, 1.95 | 55.0% / 88.0% |

The moving-block test has little power for a long post period: shifts that
overlap most of the post block give nearly the same statistic, so the
constant-effect set is wide. The per-period sets (T* = 1) are short.

### DAGs and the choice of controls (lectures 2 and 6), 2026-12-16

No R graph package (dagitty, pcalg) is installed. Exact checks
(`tests/test_course_dag.py`):

- d-separation computed two ways, from the list of paths and from the moral
  graph of the ancestors, agreed on 900 random queries (150 random DAGs of 7
  nodes with latent nodes).
- The adjustment criterion computed two ways (paths; d-separation in the
  proper back-door graph) agreed on every subset of observed nodes of 200
  random DAGs.
- In linear Gaussian models with random coefficients (|b| in [0.3, 1]), every
  valid set gave the total effect exactly (1e-9) and every invalid set did not
  (more than 1e-8 away): 3,585 graph-set pairs in a first run, every subset of
  200 graphs in the test.
- The optimal set O = pa(cn) - forb never had a larger asymptotic variance
  than another valid set (Henckel, Perkovic & Maathuis 2022, theorem 3.10).
- Every back-door set was also a valid adjustment set; Model 14 shows the
  converse fails.
- The catalogue's verdicts are those of Cinelli, Forney & Pearl (2024), whose
  edges were read from the covariances of their appendix; Model 10 amplified
  the bias for 50 random coefficient draws, as their appendix proves. Model 15
  (selection on W) is left out.

Coverage of the 95% OLS interval (HC2) by adjustment set, every edge
coefficient 0.7, 2,000 samples per row:

| Graph | Set | n = 200 bias, coverage | n = 1,000 bias, coverage |
|---|---|---|---|
| Model 1 | {} (invalid) | +0.333, 0.1% | +0.330, 0.0% |
| | {Z} | +0.003, 94.0% | +0.001, 94.5% |
| Model 7 | {} | -0.003, 93.9% | 0.000, 95.1% |
| | {Z} (invalid) | -0.092, 74.2% | -0.088, 20.3% |
| Model 8 | {} | +0.001, 95.8% | 0.000, 95.4% |
| | {Z} (SD 0.069 against 0.084) | 0.000, 95.0% | 0.000, 95.0% |
| Model 9 | {} | +0.003, 94.1% | +0.001, 94.5% |
| | {Z} (SD 0.073 against 0.059) | +0.003, 94.0% | +0.001, 94.5% |
| Model 18 | {} | 0.000, 95.0% | 0.000, 95.0% |
| | {Z} (invalid) | -0.230, 4.8% | -0.230, 0.0% |
| App's own DAG | {X, W} (optimal) | -0.001, 94.7% | -0.001, 94.8% |
| | every observed covariate (invalid) | -0.819, 0.0% | -0.818, 0.0% |

The mean HC2 SE matched the Monte Carlo SD and the exact asymptotic SD to
within 0.002 in every row.

### Interference (lecture 21), 2026-12-15

No R package for these estimators is installed. Exact checks: on a
9-unit network every assignment of 4 treated units is enumerated, so the
exposure probabilities are exact; the Horvitz-Thompson direct, spillover
and total effects are then unbiased to 1e-12 and the mean of Aronow &
Samii's variance estimator exceeds the true variance. This test found a
defect, fixed before release: an effect was skipped when an exposure had
no observed unit, although its HT total (zero) is defined and needed for
unbiasedness. The lecture's three-unit exercise gives the expected
exposure probabilities. Two-stage estimators are checked by hand.

Design-based simulation (fixed potential outcomes, new randomization each
time), random geometric network, direct effect 1, spillover 0.5:

| Network | Estimator | Direct coverage | Spillover coverage | Total coverage |
|---|---|---|---|---|
| 80 units, 30 treated (1,000 draws) | Horvitz-Thompson | 90.3% | 98.1% | 99.5% |
| | Hajek | 85.5% | 85.2% | 92.9% |
| 300 units, 100 treated (500 draws) | Horvitz-Thompson | 96.0% | 96.4% | 98.6% |
| | Hajek | 97.2% | 94.6% | 97.0% |

With few units per exposure the normal approximation fails; with 300 units
the intervals are conservative, as the variance estimator is designed to be.
The joint exposure probabilities (10,000 draws of the design) are computed
by matrix products: 1.2 s for 300 units.

Two-stage randomization (groups of 20, saturations 0.25 and 0.75, 2,000
worlds): with normal intervals, coverage was 94-95% with 40 groups but
87-92% with 10; with Student t (C - 1 degrees of freedom, Welch for
contrasts across saturations), 95.2-95.5% with 40 groups and 94.0-96.4%
with 10.

### Summary indices (lecture 22), 2026-12-15

The latent-outcome model equals R lavaan (`eta =~ Y1 + ... + Y4; eta ~ D`,
ML, expected information) to 2e-7 on the effect (lavaan's own optimizer
tolerance), 1e-8 on its SE and 1e-6 on the loadings
(`tests/data/latent_reference.csv`); the likelihood gradient is analytic and
checked numerically. The inverse-regression Wald statistic equals
statsmodels' HC2. The two recent papers the lecture cites for the latent
index (Fu & Green 2026) and the inverse regression (Zhang, Li & Ding 2025)
were not found on Crossref, so they are not in the bibliography; the
methods follow the lecture's slides.

Rejection rates of each index test at 5%, 500 RCT worlds per cell, four
outcomes (Y with the effect, Y3 with a third of it, Y2 and Y4 without),
correlated through a shared factor:

| ATE | n | Sum score | ICW | ICW bootstrap | Latent | Inverse regression (randomization) | Inverse regression (chi-square) |
|---|---|---|---|---|---|---|---|
| 0 | 50 | 4.6% | 5.8% | 2.0% | 5.8% | 5.2% | 17.6% |
| 0 | 100 | 5.4% | 5.6% | 4.8% | 5.4% | 5.6% | 12.2% |
| 0 | 300 | 5.2% | 5.0% | 4.8% | 4.0% | 4.8% | 6.4% |
| 0.2 | 300 | 7.6% | 5.4% | 5.6% | 16.0% | 19.0% | 22.4% |
| 0.4 | 50 | 8.6% | 7.4% | 2.2% | 14.6% | 13.8% | 31.8% |
| 0.4 | 100 | 8.6% | 6.2% | 4.8% | 20.4% | 20.4% | 32.4% |
| 0.4 | 300 | 20.6% | 6.4% | 5.4% | 47.8% | 60.2% | 63.8% |

As in the lecture, the inverse regression is the most powerful and ICW the
least (it up-weights the null outcomes). The chi-square p-value of the
inverse regression over-rejects in small samples, so the app reports the
randomization p-value (1,000 re-randomizations); the ICW bootstrap is
conservative at n = 50.

### Blocked and matched-pair designs (lectures 18-19), 2026-12-15

R reference: estimatr (difference_in_means with blocks; lm_robust with block
fixed effects and HC2) on `tests/data/blocked_reference.csv`: the blocked
estimate and Neyman SE, the paired SE and the fixed-effects SE agree to
1e-10. Fogarty's SE with an intercept only is the paired SE; the
pairs-of-pairs formula is checked by hand. Simulation of the lecture's
example (X ~ N(0, 1), Y(0) = X + e, Y(1) = Y(0) + 0.5 + gamma X), 2,000
samples of 200 units, each assigned four ways:

| Design | SE | gamma = 1.5: SD around SATE | Mean SE | Coverage SATE | Coverage tau | gamma = 0: coverage |
|---|---|---|---|---|---|---|
| Complete | Neyman | 0.286 | 0.304 | 96.3% | 95.0% | 95.6% |
| Blocks (quartiles) | Neyman by block | 0.170 | 0.174 | 95.3% | 91.2% | 95.0% |
| Blocks (quartiles) | Block FE, HC2 | 0.170 | 0.200 | 98.0% | 95.0% | 94.9% |
| Quartets | Neyman by block | 0.143 | 0.142 | 94.2% | 88.2% | 94.3% |
| Quartets | Block FE, HC2 | 0.143 | 0.187 | 98.8% | 95.8% | 94.8% |
| Pairs | Paired | 0.146 | 0.206 | 99.0% | 97.8% | 93.6% |
| Pairs | Fogarty | 0.146 | 0.142 | 93.6% | 87.9% | 93.7% |
| Pairs | Bai, Romano & Shaikh | 0.146 | 0.176 | 98.0% | 94.3% | 93.2% |

The design-based variances (Neyman by block, Fogarty) refer to the sample
average effect and undercover tau when effects vary with X, because the
sample average itself varies across samples; Bai, Romano & Shaikh's refers
to tau. The paired SE is conservative for both, as the lecture shows.

### Mediation (lecture 20), 2026-12-15

R reference: lavaan (`M ~ a*T + X; Y ~ b*M + T + X; ab := a*b`) gives the
same a x b (1e-10) and, with ML variances, the same delta-method SE
(`tests/data/mediation_reference.csv`). The R package mediation is not
installed. Identities: total = ACME(1) + ANDE(0) = ACME(0) + ANDE(1);
ACME(rho = 0) = a x b; ACME(rho~) = 0. True values in the simulations are
sample averages of the potential outcomes Y(t, M(t')).

300 simulated experiments per scenario (n = 1,000, a = 1, b = 0.5, direct
0.5), percentile bootstrap intervals (1,000 draws):

| Scenario | Total | ACME(1) | ACME(0) | ANDE(1) | ANDE(0) | ACDE |
|---|---|---|---|---|---|---|
| Sequential ignorability holds | 97.0% | 95.7% | 94.3% | 95.0% | 94.0% | 95.0% |
| T x M interaction 0.4 | 97.0% | 95.0% | 94.3% | 95.3% | 95.0% | 95.0% |
| Binary mediator, interaction 0.4 | 97.0% | 95.7% | 95.3% | 96.0% | 95.7% | 97.0% |
| M and Y errors correlated 0.5 | 96.3% | 0% (bias +0.50) | 0% | 0% (bias -0.50) | 0% | 0% (bias -0.50) |
| Post-treatment confounder Z | 95.7% | 2.0% (bias +0.30) | 2.0% | 9.3% (bias -0.30) | 11.3% | 94.7% |

With correlated errors, the sensitivity curve evaluated at the true rho
(0.5) covered the ACME 94.7% (bias +0.001). The Baron & Kenny product a x b
with its Sobel interval covered 95.0% without interaction, 2.0% with one
(it then targets neither ACME).

### Regression kink design (lecture 17), 2026-12-15

`rd_fit` now takes the polynomial order p and the derivative (rdrobust's
`deriv`); the kink is the change in the first derivative. Against R 4.6.1
rdrobust (vce = "hc1") on `tests/data/kink_reference.csv`: conventional and
robust bias-corrected estimates and SEs at h = 0.5 (sharp p = 1, 2; fuzzy
p = 2) to 1e-9, and the ported "mserd" bandwidths h and b of rdbwselect
(p = 1, 2; level and slope; sharp and fuzzy) to 1e-8 relative. The R data:

    set.seed(7); n <- 3000
    x <- runif(n, -1, 1); b <- 0.5 + 0.8*pmin(x,0) + 0.2*pmax(x,0) + rnorm(n,0,0.05)
    y <- 1 + 0.5*x + 0.4*x^2 + 1.5*b + rnorm(n,0,0.3)

Coverage of the 95% intervals on 500 kink worlds per row (effect 1.5,
benefit slopes 0.8 then 0.2, curvature 0.4, noise SD 0.3), each row at its
own mserd bandwidth:

| Benefit noise | n | Estimator | p | Bias | SD | Robust CI | Conventional CI |
|---|---|---|---|---|---|---|---|
| 0 | 3,000 | known rule | 1 | -0.30 | 0.87 | 96.0% | 91.4% |
| 0 | 3,000 | known rule | 2 | -0.13 | 1.61 | 95.4% | 94.8% |
| 0 | 10,000 | known rule | 1 | -0.17 | 0.55 | 94.4% | 86.6% |
| 0 | 10,000 | known rule | 2 | +0.09 | 1.02 | 92.4% | 92.2% |
| 0.05 | 3,000 | fuzzy | 1 | -0.26 | 0.74 | 96.0% | 94.4% |
| 0.05 | 3,000 | fuzzy | 2 | -0.04 | 1.75 | 98.4% | 98.8% |
| 0.05 | 10,000 | fuzzy | 1 | -0.26 | 0.41 | 96.0% | 86.4% |
| 0.05 | 10,000 | fuzzy | 2 | -0.02 | 0.86 | 95.2% | 97.0% |

The reduced-form rows have the same coverage as the known-rule rows (they
differ by a constant factor). Local linear fits are biased by the curvature
and their conventional intervals undercover as n grows; the robust ones do
not (CCT 2014). Kinks are estimated far less precisely than jumps.

### Generalized synthetic control and matrix completion (lecture 15), 2026-12-14

No R reference (gsynth and MCPanel are not installed). Checks: with r = 0
the generalized synthetic control is DiD (1e-10), and matrix completion with
an infinite penalty is DiD with one treated unit and the BJS imputation
estimator on a staggered panel (1e-7, i.e. R fixest's -0.9169235397); the
control-unit fit is the rank-r least-squares fit (Bai 2009); the
leave-one-out shortcut equals explicit refits; the matrix completion
solution meets the KKT conditions of the nuclear-norm problem; without noise
gsynth recovers the effect exactly (one treated unit and staggered), while
matrix completion keeps a shrinkage bias (1.68 for 2 in the staggered test,
against 0.99 for the TWFE imputation).

One treated unit, placebo SE (200 draws, r and lambda fixed at their
cross-validated values), 200 worlds per row, effect -2:

| World | Estimator | Bias | SD | Mean SE | Coverage |
|---|---|---|---|---|---|
| App world (treated inside the donors' loadings) | gsynth | -0.02 | 0.27 | 0.43 | 95.5% |
| | matrix completion | -0.03 | 0.32 | 0.46 | 99.0% |
| | synthetic DiD | -0.02 | 0.30 | 0.39 | 98.5% |
| | DiD | -0.08 | 0.74 | | |
| Treated loadings outside the donors' range | gsynth | -0.02 | 0.35 | 0.25 | 87.0% |
| | matrix completion | +0.05 | 1.49 | 0.43 | 39.5% |
| | synthetic DiD | +0.02 | 1.10 | 0.35 | 61.0% |
| | DiD | +0.07 | 3.58 | | |

Staggered panel (100 units, 30 treated adopting in periods 10-15, 20
periods, two random-walk factors, treated units loading 0.7 more on them,
effect growing with exposure), unit bootstrap SE (200 draws), 200 worlds:

| Estimator | Bias | SD | Mean SE | Coverage |
|---|---|---|---|---|
| gsynth | -0.02 | 0.34 | 0.19 | 78.0% |
| matrix completion | -0.01 | 0.87 | 0.11 | 20.5% |
| BJS imputation | -0.01 | 1.17 | 0.13 | 17.0% |

Reading: the factor models cut the error of DiD and imputation (SD 0.34
against 1.17), but neither the placebo nor the unit bootstrap measures the
error of the factor structure itself, so their intervals undercover when the
treated units differ from the controls in their loadings. Both shortfalls are
stated in the app. Matrix completion's penalty shrinks large loadings, which
is why it does worst when the treated unit is extreme. The cross-validation
path stops three grid points past the minimum of the held-out error; a run
of the same 400 one-treated-unit worlds with the full grid gave the same
table and the same distribution of chosen ranks.

### Synthetic DiD (lecture 15), 2026-12-14

No R reference (synthdid is not installed). The unit and time weight problems
of Algorithm 1 are solved exactly (active-set NNLS, then the KKT equations on
the support) and reach the SLSQP minimum on test problems; with a huge penalty
the weights are equal (plain DiD); without noise SDID recovers the effect
exactly through the time weights even when the unit weights are off. Placebo
variance (Algorithm 4, 200 draws) on 800 synthetic control worlds (20 donors,
30 periods, effect -2):

| Noise SD | SDID bias | SD | Mean SE | Coverage | Equal-weight DiD SD |
|---|---|---|---|---|---|
| 0.3 | -0.03 | 0.32 | 0.37 | 96.0-96.5% | 0.85 |
| 1.0 | -0.02 | 0.72 | 0.82 | 95.0-95.5% | 0.89 |

### Imputation and DID_M (lecture 13), 2026-12-14

The imputation ATT equals the average coefficient of a TWFE regression with a
dummy per treated observation (R fixest 0.14.2, three worlds, 1e-10), equals
TWFE with one treatment date, and recovers a constant effect exactly without
noise. DID_M equals the cohort-size-weighted Callaway & Sant'Anna ATT(g, g)
with not-yet-treated controls (1e-12). No R reference for the standard errors:
the packages didimputation and DIDmultiplegtDYN are not installed (installing
them was not authorized in this session).

Staggered worlds (100 units, 20 periods), 200 per row; target: the sample ATT
for imputation, the mean effect in the period of switching for DID_M:

| Effects | Imputation bias, SD, mean SE, coverage | DID_M bias, SD, mean SE, coverage |
|---|---|---|
| equal across units, constant in time | 0.000, 0.106, 0.109, 94.0% | +0.026, 0.261, 0.268, 92.5% |
| unequal, constant | +0.008, 0.095, 0.180, 100% | -0.012, 0.234, 0.291, 97.0% |
| unequal, growing | +0.011, 0.107, 0.262, 100% | +0.041, 0.262, 0.296, 96.5% |

The first version subtracted each treated observation's cohort x period mean
effect in the variance and covered 89.5% with equal effects (cells of a few
units absorb part of the noise); the leave-out version of BJS (the cell mean
without the observation itself, the cohort mean when it is alone in its cell)
covers 94.0%. With unequal effects the variance is conservative by design: it
counts the spread of unit effects inside a cell, which the sample ATT does not
have.

### Triple differences (lecture 12), 2026-12-14

Equal to R fixest 0.14.2 (feols, clustered by state) on three worlds, the two
simple DiDs and the triple difference, estimates and SEs to 1e-10; equal to the
lecture's saturated regression Y ~ G * S * Post on the panel. On 500 worlds per
row (40 states, half treated, true effect 1):

| State drift, group drift | DiD across states | DiD within treated states | Triple difference |
|---|---|---|---|
| 0, 0 | bias -0.004, 94.2% | 0.000, 95.0% | 0.000, 94.8% |
| 0.1, 0 | +0.496, 0.4% | 0.000, 95.0% | 0.000, 94.8% |
| 0, 0.1 | -0.004, 94.2% | +0.500, 0% | 0.000, 94.8% |
| 0.1, -0.1 | +0.496, 0.4% | -0.500, 0% | 0.000, 94.8% |

The triple difference is less precise (SD 0.126 against 0.09-0.10): it spends
data on removing both drifts.

### Conditional DiD (lecture 12), 2026-12-14

The panel is reduced to each unit's mean outcome before and after the
treatment date. Outcome regression, normalized IPW and the doubly robust
estimator equal R DRDID 1.3.0 (reg_did_panel, std_ipw_did_panel, drdid_panel)
on three worlds, estimates and standard errors to 1e-10 (DRDID 1.3 divides the
influence function's squares by n, so does Causal Lab). Without covariates the
estimate equals TWFE; with X x Post it equals TWFE with that term (1e-10).

500 DiD worlds per row (100 units, 20 periods, true ATT -0.5; the confounder X1
drives selection and the untreated trend), nominal 95%:

| Confounding | Unconditional bias / coverage | X x Post | Outcome regression | IPW | Doubly robust |
|---|---|---|---|---|---|
| none | 0.000 / 94.2% | 94.6% | 94.4% | 94.2% | 94.2% |
| high | +0.097 / 84.0% | 94.4% | 94.2% | 94.2% | 94.6% |
| severe | +0.235 / 45.6% | 95.6% | 94.4% | 93.4% | 94.2% |

Double robustness, 20,000 units, true effect 1: with a trend in x², outcome
regression 1.51, IPW 1.02, doubly robust 1.02; with a misspecified logit, IPW
1.43, outcome regression 1.00, doubly robust 1.00.

### Overlap weights, entropy balancing, CEM (lecture 7), 2026-12-14

Checks against identities and R:

- overlap weights with the logit propensity balance every covariate mean
  exactly (gap below 1e-16; Li, Morgan & Zaslavsky 2018);
- entropy weights balance the means exactly and match a general-purpose
  optimizer (SLSQP) of the same divergence;
- CEM equals the exact matching formula of slide 8 with discrete covariates,
  and R MatchIt 4.8.1 (`method = "cem"`, ATT, default Sturges cutpoints) on three
  matching worlds: same strata, same treated and controls kept, same
  estimate to 1e-12.

Coverage on 400 matching worlds (default settings: n = 1,000, effect varying
with X1), nominal 95%:

| Estimator | Target | Bias | Empirical SD | Mean SE | Coverage |
|---|---|---|---|---|---|
| Overlap weights, bootstrap SE (200) | true ATO | -0.005 | 0.076 | 0.073 | 93.8% |
| Entropy balancing, bootstrap SE (200) | true ATT | -0.005 | 0.080 | 0.082 | 96.0% |
| CEM, stratified SE | ATT of the treated kept | +0.039 | 0.102 | 0.100 | 92.7% |

The CEM bias is the one the lecture warns about (slide 11): within a bin the
covariates still differ, and the outcome depends strongly on them here. Sturges
bins on three continuous covariates drop about a third of the treated units.

In one of the 400 worlds, entropy balancing first failed to converge although
the balance problem was feasible (checked by linear programming): Armijo's
backtracking rejected the last Newton steps because the decrease was below
floating-point resolution. The search now tolerates that resolution; all 400
converge.

### AIPW (lecture 8), 2026-12-14

DML world with a binary treatment, n = 1,000, 10 covariates, 60 data sets per
setting; true ATE 0.5.

| Setting | AIPW bias | AIPW coverage | Partially linear bias | Partially linear coverage |
|---|---|---|---|---|
| Constant effect | -0.001 | 95% | -0.006 | 95% |
| Effect varying with X2 (heterogeneity 1) | -0.017 | 95% | -0.061 | 92% |

The first version used scikit-learn's classifier default for the propensity
forest (sqrt(p) covariates per split): AIPW was biased by +0.05 and covered 88%.
Comparing seven nuisance set-ups on 40 data sets showed the cause; the
propensity forest now considers every covariate, as the regression forests do.

R DoubleML (DoubleMLIRM, ranger, 5 folds, trimming 0.01) on 10 of these data
sets: mean 0.63 with ranger's default mtry = sqrt(p), the same upward bias;
0.44 with mtry = p; Causal Lab 0.51. The forests differ, so single data sets
differ by up to about 0.2 and there is no exact reference.
