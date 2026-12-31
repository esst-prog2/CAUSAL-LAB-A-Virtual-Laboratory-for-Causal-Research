"""
The bibliography of Causal Lab: every work the app's methods, checks and
models rest on, in one place.

Each entry is cited in the interface as "Author (Year)" and listed in full in
the report and in docs/references.bib (generated from this file; a test keeps
the two in sync). Journal articles carry their DOI; the DOIs, titles, years,
volumes and pages were checked against Crossref on 2026-10-28
(spike/check_references.py).

Style: APA 7th edition, author-year.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Reference:
    key: str
    kind: str                         # "article", "book", "chapter", "unpublished"
    authors: tuple[str, ...]          # "Surname, I. I."
    year: int
    title: str
    venue: str = ""                   # journal, publisher, or "In Editors (Eds.), Book" for chapters
    volume: str = ""
    issue: str = ""
    pages: str = ""
    doi: str = ""
    url: str = ""
    note: str = ""
    cited_as: str = field(default="", compare=False)   # in-text form when the default would be ambiguous

    # ------------------------------------------------------------------
    def surnames(self) -> list[str]:
        return [a.split(",")[0] for a in self.authors]

    def citation(self) -> str:
        """In-text citation: Author (Year), Author & Author (Year), Author et al. (Year)."""
        if self.cited_as:
            return self.cited_as
        names = self.surnames()
        if len(names) == 1:
            who = names[0]
        elif len(names) == 2:
            who = f"{names[0]} & {names[1]}"
        else:
            who = f"{names[0]} et al."
        return f"{who} ({self.year})"

    def full(self) -> str:
        """APA-style reference list entry (plain text)."""
        authors = self.authors
        if len(authors) == 1:
            who = authors[0]
        elif len(authors) <= 20:
            who = ", ".join(authors[:-1]) + ", & " + authors[-1]
        else:
            who = ", ".join(authors[:19]) + ", ... " + authors[-1]
        end = "" if self.title.endswith(("?", "!")) else "."          # APA: no period after ? or !
        parts = [f"{who} ({self.year}). {self.title}{end}"]
        if self.kind == "article":
            vol = self.volume + (f"({self.issue})" if self.issue else "")
            parts.append(f" {self.venue}, {vol}, {self.pages}." if self.pages else f" {self.venue}, {vol}.")
        elif self.kind in ("book", "chapter"):
            parts.append(f" {self.venue}.")
        elif self.venue:
            parts.append(f" {self.venue}.")
        if self.doi:
            parts.append(f" https://doi.org/{self.doi}")
        elif self.url:
            parts.append(f" {self.url}")
        if self.note:
            parts.append(f" {self.note}")
        return "".join(parts)


def _a(key, authors, year, title, venue, volume, issue, pages, doi="", **kw) -> Reference:
    return Reference(key, "article", tuple(authors), year, title, venue, str(volume), str(issue), pages, doi, **kw)


def _b(key, authors, year, title, publisher, **kw) -> Reference:
    return Reference(key, "book", tuple(authors), year, title, publisher, **kw)


_ENTRIES = [
    # ---------------------------------------------------------------- data
    _a("card_krueger_1994", ["Card, D.", "Krueger, A. B."], 1994,
       "Minimum wages and employment: A case study of the fast-food industry in New Jersey and Pennsylvania",
       "American Economic Review", 84, 4, "772–793", url="https://www.jstor.org/stable/2118030"),
    _a("lalonde_1986", ["LaLonde, R. J."], 1986,
       "Evaluating the econometric evaluations of training programs with experimental data",
       "American Economic Review", 76, 4, "604–620", url="https://www.jstor.org/stable/1806062"),
    _a("dehejia_wahba_1999", ["Dehejia, R. H.", "Wahba, S."], 1999,
       "Causal effects in nonexperimental studies: Reevaluating the evaluation of training programs",
       "Journal of the American Statistical Association", 94, 448, "1053–1062", "10.1080/01621459.1999.10473858"),
    # ------------------------------------------------- difference-in-differences
    _b("angrist_pischke_2009", ["Angrist, J. D.", "Pischke, J.-S."], 2009,
       "Mostly harmless econometrics: An empiricist's companion", "Princeton University Press",
       note="ISBN 978-0-691-12035-5."),
    _a("bertrand_duflo_mullainathan_2004", ["Bertrand, M.", "Duflo, E.", "Mullainathan, S."], 2004,
       "How much should we trust differences-in-differences estimates?", "Quarterly Journal of Economics",
       119, 1, "249–275", "10.1162/003355304772839588"),
    _a("callaway_santanna_2021", ["Callaway, B.", "Sant'Anna, P. H. C."], 2021,
       "Difference-in-differences with multiple time periods", "Journal of Econometrics", 225, 2, "200–230",
       "10.1016/j.jeconom.2020.12.001"),
    _a("goodman_bacon_2021", ["Goodman-Bacon, A."], 2021,
       "Difference-in-differences with variation in treatment timing", "Journal of Econometrics", 225, 2,
       "254–277", "10.1016/j.jeconom.2021.03.014"),
    _a("dechaisemartin_dhaultfoeuille_2020", ["de Chaisemartin, C.", "D'Haultfœuille, X."], 2020,
       "Two-way fixed effects estimators with heterogeneous treatment effects", "American Economic Review",
       110, 9, "2964–2996", "10.1257/aer.20181169"),
    _a("cameron_gelbach_miller_2008", ["Cameron, A. C.", "Gelbach, J. B.", "Miller, D. L."], 2008,
       "Bootstrap-based improvements for inference with clustered errors", "Review of Economics and Statistics",
       90, 3, "414–427", "10.1162/rest.90.3.414"),
    _a("mackinnon_webb_2017", ["MacKinnon, J. G.", "Webb, M. D."], 2017,
       "Wild bootstrap inference for wildly different cluster sizes", "Journal of Applied Econometrics",
       32, 2, "233–254", "10.1002/jae.2508"),
    _a("roodman_et_al_2019", ["Roodman, D.", "Nielsen, M. Ø.", "MacKinnon, J. G.", "Webb, M. D."], 2019,
       "Fast and wild: Bootstrap inference in Stata using boottest", "The Stata Journal", 19, 1, "4–60",
       "10.1177/1536867X19830877"),
    _a("satterthwaite_1946", ["Satterthwaite, F. E."], 1946, "An approximate distribution of estimates of variance components",
       "Biometrics Bulletin", 2, 6, "110–114", "10.2307/3002019"),
    _a("welch_1947", ["Welch, B. L."], 1947,
       "The generalization of 'Student's' problem when several different population variances are involved",
       "Biometrika", 34, "1–2", "28–35", "10.1093/biomet/34.1-2.28"),
    _a("durbin_watson_1950", ["Durbin, J.", "Watson, G. S."], 1950,
       "Testing for serial correlation in least squares regression: I", "Biometrika", 37, "3/4", "409–428",
       "10.1093/biomet/37.3-4.409"),
    _a("roth_2022", ["Roth, J."], 2022,
       "Pretest with caution: Event-study estimates after testing for parallel trends",
       "American Economic Review: Insights", 4, 3, "305–322", "10.1257/aeri.20210236"),
    _a("morris_white_crowther_2019", ["Morris, T. P.", "White, I. R.", "Crowther, M. J."], 2019,
       "Using simulation studies to evaluate statistical methods", "Statistics in Medicine", 38, 11, "2074–2102",
       "10.1002/sim.8086"),
    _b("wooldridge_2010", ["Wooldridge, J. M."], 2010,
       "Econometric analysis of cross section and panel data (2nd ed.)", "MIT Press",
       note="ISBN 978-0-262-23258-6."),
    # ----------------------------------------------------------------- RCT
    _a("lin_2013", ["Lin, W."], 2013,
       "Agnostic notes on regression adjustments to experimental data: Reexamining Freedman's critique",
       "Annals of Applied Statistics", 7, 1, "295–318", "10.1214/12-AOAS583"),
    _a("mackinnon_white_1985", ["MacKinnon, J. G.", "White, H."], 1985,
       "Some heteroskedasticity-consistent covariance matrix estimators with improved finite sample properties",
       "Journal of Econometrics", 29, 3, "305–325", "10.1016/0304-4076(85)90158-7"),
    # ------------------------------------------------------------ matching
    _a("rosenbaum_rubin_1983", ["Rosenbaum, P. R.", "Rubin, D. B."], 1983,
       "The central role of the propensity score in observational studies for causal effects", "Biometrika",
       70, 1, "41–55", "10.1093/biomet/70.1.41"),
    _a("abadie_imbens_2006", ["Abadie, A.", "Imbens, G. W."], 2006,
       "Large sample properties of matching estimators for average treatment effects", "Econometrica",
       74, 1, "235–267", "10.1111/j.1468-0262.2006.00655.x"),
    _a("abadie_imbens_2008", ["Abadie, A.", "Imbens, G. W."], 2008,
       "On the failure of the bootstrap for matching estimators", "Econometrica", 76, 6, "1537–1557",
       "10.3982/ECTA6474"),
    _a("abadie_imbens_2011", ["Abadie, A.", "Imbens, G. W."], 2011,
       "Bias-corrected matching estimators for average treatment effects", "Journal of Business & Economic Statistics",
       29, 1, "1–11", "10.1198/jbes.2009.07333"),
    _a("abadie_imbens_2016", ["Abadie, A.", "Imbens, G. W."], 2016,
       "Matching on the estimated propensity score", "Econometrica", 84, 2, "781–807", "10.3982/ECTA11293"),
    # --------------------------------------------------------------- IV
    _a("imbens_angrist_1994", ["Imbens, G. W.", "Angrist, J. D."], 1994,
       "Identification and estimation of local average treatment effects", "Econometrica", 62, 2, "467–475",
       "10.2307/2951620"),
    _a("anderson_rubin_1949", ["Anderson, T. W.", "Rubin, H."], 1949,
       "Estimation of the parameters of a single equation in a complete system of stochastic equations",
       "Annals of Mathematical Statistics", 20, 1, "46–63", "10.1214/aoms/1177730090"),
    _a("andrews_stock_sun_2019", ["Andrews, I.", "Stock, J. H.", "Sun, L."], 2019,
       "Weak instruments in instrumental variables regression: Theory and practice", "Annual Review of Economics",
       11, 1, "727–753", "10.1146/annurev-economics-080218-025643"),
    _a("lee_mccrary_moreira_porter_2022", ["Lee, D. S.", "McCrary, J.", "Moreira, M. J.", "Porter, J."], 2022,
       "Valid t-ratio inference for IV", "American Economic Review", 112, 10, "3260–3290",
       "10.1257/aer.20211063"),
    _a("staiger_stock_1997", ["Staiger, D.", "Stock, J. H."], 1997,
       "Instrumental variables regression with weak instruments", "Econometrica", 65, 3, "557–586",
       "10.2307/2171753"),
    # --------------------------------------------------------------- RDD
    _a("hahn_todd_vanderklaauw_2001", ["Hahn, J.", "Todd, P.", "Van der Klaauw, W."], 2001,
       "Identification and estimation of treatment effects with a regression-discontinuity design", "Econometrica",
       69, 1, "201–209", "10.1111/1468-0262.00183"),
    _a("imbens_kalyanaraman_2012", ["Imbens, G. W.", "Kalyanaraman, K."], 2012,
       "Optimal bandwidth choice for the regression discontinuity estimator", "Review of Economic Studies",
       79, 3, "933–959", "10.1093/restud/rdr043"),
    _a("calonico_cattaneo_titiunik_2014", ["Calonico, S.", "Cattaneo, M. D.", "Titiunik, R."], 2014,
       "Robust nonparametric confidence intervals for regression-discontinuity designs", "Econometrica",
       82, 6, "2295–2326", "10.3982/ECTA11757"),
    _a("kolesar_rothe_2018", ["Kolesár, M.", "Rothe, C."], 2018,
       "Inference in regression discontinuity designs with a discrete running variable", "American Economic Review",
       108, 8, "2277–2304", "10.1257/aer.20160945"),
    _a("armstrong_kolesar_2020", ["Armstrong, T. B.", "Kolesár, M."], 2020,
       "Simple and honest confidence intervals in nonparametric regression", "Quantitative Economics",
       11, 1, "1–39", "10.3982/QE1199"),
    _a("lee_card_2008", ["Lee, D. S.", "Card, D."], 2008, "Regression discontinuity inference with specification error",
       "Journal of Econometrics", 142, 2, "655–674", "10.1016/j.jeconom.2007.05.003"),
    _a("cattaneo_frandsen_titiunik_2015", ["Cattaneo, M. D.", "Frandsen, B. R.", "Titiunik, R."], 2015,
       "Randomization inference in the regression discontinuity design: An application to party advantages in the "
       "U.S. Senate", "Journal of Causal Inference", 3, 1, "1–24", "10.1515/jci-2013-0010"),
    _a("abadie_2003", ["Abadie, A."], 2003, "Semiparametric instrumental variable estimation of treatment response models",
       "Journal of Econometrics", 113, 2, "231–263", "10.1016/S0304-4076(02)00201-4"),
    _a("marbach_hangartner_2020", ["Marbach, M.", "Hangartner, D."], 2020,
       "Profiling compliers and noncompliers for instrumental-variable analysis", "Political Analysis", 28, 3,
       "435–444", "10.1017/pan.2019.48"),
    _a("imbens_rubin_1997", ["Imbens, G. W.", "Rubin, D. B."], 1997,
       "Estimating outcome distributions for compliers in instrumental variables models", "Review of Economic Studies",
       64, 4, "555–574", "10.2307/2971731"),
    _a("wooldridge_2015", ["Wooldridge, J. M."], 2015, "Control function methods in applied econometrics",
       "Journal of Human Resources", 50, 2, "420–445", "10.3368/jhr.50.2.420"),
    _a("hausman_1978", ["Hausman, J. A."], 1978, "Specification tests in econometrics", "Econometrica", 46, 6,
       "1251–1271", "10.2307/1913827"),
    _a("diamond_sekhon_2013", ["Diamond, A.", "Sekhon, J. S."], 2013,
       "Genetic matching for estimating causal effects: A general multivariate matching method for achieving balance "
       "in observational studies", "Review of Economics and Statistics", 95, 3, "932–945", "10.1162/REST_a_00318"),
    _a("imai_king_stuart_2008", ["Imai, K.", "King, G.", "Stuart, E. A."], 2008,
       "Misunderstandings between experimentalists and observationalists about causal inference",
       "Journal of the Royal Statistical Society: Series A", 171, 2, "481–502", "10.1111/j.1467-985X.2007.00527.x"),
    _a("samii_aronow_2012", ["Samii, C.", "Aronow, P. M."], 2012,
       "On equivalencies between design-based and regression-based variance estimators for randomized experiments",
       "Statistics & Probability Letters", 82, 2, "365–370", "10.1016/j.spl.2011.10.024"),
    _a("freedman_2008", ["Freedman, D. A."], 2008, "On regression adjustments to experimental data",
       "Advances in Applied Mathematics", 40, 2, "180–193", "10.1016/j.aam.2006.12.003"),
    _a("aronow_green_lee_2014", ["Aronow, P. M.", "Green, D. P.", "Lee, D. K. K."], 2014,
       "Sharp bounds on the variance in randomized experiments", "Annals of Statistics", 42, 3, "850–871",
       "10.1214/13-AOS1200"),
    _a("ye_keele_hasegawa_small_2024", ["Ye, T.", "Keele, L.", "Hasegawa, R.", "Small, D. S."], 2024,
       "A negative correlation strategy for bracketing in difference-in-differences",
       "Journal of the American Statistical Association", 119, 547, "2256–2268", "10.1080/01621459.2023.2252576"),
    _a("callaway_goodman_bacon_santanna_2026", ["Callaway, B.", "Goodman-Bacon, A.", "Sant'Anna, P. H. C."], 2026,
       "Difference-in-differences with a continuous treatment", "American Economic Review", 116, 12, "4437–4483",
       "10.1257/aer.20240137"),
    _a("wooldridge_2025", ["Wooldridge, J. M."], 2025,
       "Two-way fixed effects, the two-way Mundlak regression, and difference-in-differences estimators",
       "Empirical Economics", 69, 5, "2545–2587", "10.1007/s00181-025-02807-z"),
    _a("dube_girardi_jorda_taylor_2025", ["Dube, A.", "Girardi, D.", "Jordà, Ò.", "Taylor, A. M."], 2025,
       "A local projections approach to difference-in-differences", "Journal of Applied Econometrics", 40, 7,
       "741–758", "10.1002/jae.70000"),
    _a("daw_hatfield_2018", ["Daw, J. R.", "Hatfield, L. A."], 2018,
       "Matching and regression to the mean in difference-in-differences analysis", "Health Services Research",
       53, 6, "4138–4156", "10.1111/1475-6773.12993"),
    _a("autor_dorn_hanson_2013", ["Autor, D. H.", "Dorn, D.", "Hanson, G. H."], 2013,
       "The China syndrome: Local labor market effects of import competition in the United States",
       "American Economic Review", 103, 6, "2121–2168", "10.1257/aer.103.6.2121"),
    _a("borusyak_hull_jaravel_2022", ["Borusyak, K.", "Hull, P.", "Jaravel, X."], 2022,
       "Quasi-experimental shift-share research designs", "Review of Economic Studies", 89, 1, "181–213",
       "10.1093/restud/rdab030"),
    _a("adao_kolesar_morales_2019", ["Adão, R.", "Kolesár, M.", "Morales, E."], 2019,
       "Shift-share designs: Theory and inference", "Quarterly Journal of Economics", 134, 4, "1949–2010",
       "10.1093/qje/qjz025"),
    _a("goldsmith_pinkham_sorkin_swift_2020", ["Goldsmith-Pinkham, P.", "Sorkin, I.", "Swift, H."], 2020,
       "Bartik instruments: What, when, why, and how", "American Economic Review", 110, 8, "2586–2624",
       "10.1257/aer.20181047"),
    _a("burlig_preonas_woerman_2020", ["Burlig, F.", "Preonas, L.", "Woerman, M."], 2020,
       "Panel data and experimental design", "Journal of Development Economics", 144, "", "102458",
       "10.1016/j.jdeveco.2020.102458"),
    Reference("weiss_2026", "unpublished", ("Weiss, A.",), 2026,
              "How much should we trust modern difference-in-differences estimates?", "OSF Preprints",
              doi="10.31219/osf.io/bqmws",
              note="Preprint posted 2026-08-11; the course slides cite it as Weiss (2024)."),
    _a("cattaneo_feng_titiunik_2021", ["Cattaneo, M. D.", "Feng, Y.", "Titiunik, R."], 2021,
       "Prediction intervals for synthetic control methods", "Journal of the American Statistical Association",
       116, 536, "1865–1880", "10.1080/01621459.2021.1979561"),
    _a("li_2020", ["Li, K. T."], 2020,
       "Statistical inference for average treatment effects estimated by synthetic control methods",
       "Journal of the American Statistical Association", 115, 532, "2068–2083", "10.1080/01621459.2019.1686986"),
    _a("keele_titiunik_2015", ["Keele, L. J.", "Titiunik, R."], 2015,
       "Geographic boundaries as regression discontinuities", "Political Analysis", 23, 1, "127–155",
       "10.1093/pan/mpu014"),
    _a("dell_2010", ["Dell, M."], 2010, "The persistent effects of Peru's mining mita", "Econometrica", 78, 6,
       "1863–1903", "10.3982/ECTA8121"),
    _a("cattaneo_titiunik_yu_2026", ["Cattaneo, M. D.", "Titiunik, R.", "Yu, R. R."], 2026,
       "Estimation and inference in boundary discontinuity designs: Distance-based methods",
       "Journal of Econometrics", 256, "", "106266", "10.1016/j.jeconom.2026.106266"),
    _a("conley_1999", ["Conley, T. G."], 1999, "GMM estimation with cross sectional dependence",
       "Journal of Econometrics", 92, 1, "1–45", "10.1016/S0304-4076(98)00084-0"),
    Reference("kelly_2019", "unpublished", ("Kelly, M.",), 2019, "The standard errors of persistence",
              "SSRN working paper", doi="10.2139/ssrn.3398303",
              note="Published as Conley & Kelly (2025), Journal of International Economics 153, 104027."),
    _a("muralidharan_romero_wuthrich_2025", ["Muralidharan, K.", "Romero, M.", "Wüthrich, K."], 2025,
       "Factorial designs, model selection, and (incorrect) inference in randomized experiments",
       "Review of Economics and Statistics", 107, 3, "589–604", "10.1162/rest_a_01317"),
    _a("imai_king_nall_2009", ["Imai, K.", "King, G.", "Nall, C."], 2009,
       "The essential role of pair matching in cluster-randomized experiments, with application to the Mexican "
       "universal health insurance evaluation", "Statistical Science", 24, 1, "29–53", "10.1214/08-STS274"),
    _a("bai_liu_shaikh_tabord_meehan_2024", ["Bai, Y.", "Liu, J.", "Shaikh, A. M.", "Tabord-Meehan, M."], 2024,
       "Inference in cluster randomized trials with matched pairs", "Journal of Econometrics", 245, "1–2",
       "105873", "10.1016/j.jeconom.2024.105873"),
    _a("wang_samii_chang_aronow_2025", ["Wang, Y.", "Samii, C.", "Chang, H.", "Aronow, P. M."], 2025,
       "Design-based inference for spatial experiments under unknown interference", "Annals of Applied Statistics",
       19, 1, "744–768", "10.1214/24-AOAS1986"),
    _a("higgins_savje_sekhon_2016", ["Higgins, M. J.", "Sävje, F.", "Sekhon, J. S."], 2016,
       "Improving massive experiments with threshold blocking",
       "Proceedings of the National Academy of Sciences", 113, 27, "7369–7376", "10.1073/pnas.1510504113"),
    _a("bai_liu_tabord_meehan_2024", ["Bai, Y.", "Liu, J.", "Tabord-Meehan, M."], 2024,
       "Inference for matched tuples and fully blocked factorial designs", "Quantitative Economics", 15, 2,
       "279–330", "10.3982/QE2354"),
    _a("bai_guo_shaikh_tabord_meehan_2025", ["Bai, Y.", "Guo, H.", "Shaikh, A. M.", "Tabord-Meehan, M."], 2025,
       "Inference in experiments with matched pairs and imperfect compliance",
       "Journal of Business & Economic Statistics", 43, 3, "627–642", "10.1080/07350015.2024.2416972"),
    _a("ben_michael_feller_rothstein_2022", ["Ben-Michael, E.", "Feller, A.", "Rothstein, J."], 2022,
       "Synthetic controls with staggered adoption",
       "Journal of the Royal Statistical Society Series B: Statistical Methodology", 84, 2, "351–381",
       "10.1111/rssb.12448"),
    _a("moulton_1986", ["Moulton, B. R."], 1986, "Random group effects and the precision of regression estimates",
       "Journal of Econometrics", 32, 3, "385–397", "10.1016/0304-4076(86)90021-7"),
    _a("imbens_kolesar_2016", ["Imbens, G. W.", "Kolesár, M."], 2016,
       "Robust standard errors in small samples: Some practical advice", "Review of Economics and Statistics",
       98, 4, "701–712", "10.1162/REST_a_00552"),
    _a("pustejovsky_tipton_2018", ["Pustejovsky, J. E.", "Tipton, E."], 2018,
       "Small-sample methods for cluster-robust variance estimation and hypothesis testing in fixed effects models",
       "Journal of Business & Economic Statistics", 36, 4, "672–683", "10.1080/07350015.2016.1247004"),
    _a("staub_2014", ["Staub, K. E."], 2014,
       "A causal interpretation of extensive and intensive margin effects in generalized Tobit models",
       "Review of Economics and Statistics", 96, 2, "371–375", "10.1162/REST_a_00350"),
    _a("semenova_2025", ["Semenova, V."], 2025, "Generalized Lee bounds", "Journal of Econometrics", 251, "",
       "106055", "10.1016/j.jeconom.2025.106055"),
    _a("samii_wang_zhou_2026", ["Samii, C.", "Wang, Y.", "Zhou, J. A."], 2026,
       "Generalizing trimming bounds for endogenously missing outcome data using random forests",
       "Political Analysis", 34, 1, "23–37", "10.1017/pan.2025.10001"),
    _a("otsu_rai_2017", ["Otsu, T.", "Rai, Y."], 2017,
       "Bootstrap inference of matching estimators for average treatment effects",
       "Journal of the American Statistical Association", 112, 520, "1720–1732", "10.1080/01621459.2016.1231613"),
    _a("politis_romano_1994", ["Politis, D. N.", "Romano, J. P."], 1994,
       "Large sample confidence regions based on subsamples under minimal assumptions", "The Annals of Statistics",
       22, 4, "2031–2050", "10.1214/aos/1176325770"),
    # online in the Review of Economic Studies before its issue: no volume or pages yet (Crossref, 2026-12-19)
    Reference("kwon_roth_2026", "unpublished", ("Kwon, S.", "Roth, J."), 2026, "Testing mechanisms",
              "Review of Economic Studies", doi="10.1093/restud/rdag028", note="Advance online publication."),
    _a("coppock_gerber_green_kern_2017", ["Coppock, A.", "Gerber, A. S.", "Green, D. P.", "Kern, H. L."], 2017,
       "Combining double sampling and bounds to address nonignorable missing outcomes in randomized experiments",
       "Political Analysis", 25, 2, "188–206", "10.1017/pan.2016.6"),
    _a("van_kippersluis_rietveld_2018", ["van Kippersluis, H.", "Rietveld, C. A."], 2018, "Beyond plausibly exogenous",
       "The Econometrics Journal", 21, 3, "316–331", "10.1111/ectj.12113"),
    _a("conley_hansen_rossi_2012", ["Conley, T. G.", "Hansen, C. B.", "Rossi, P. E."], 2012, "Plausibly exogenous",
       "Review of Economics and Statistics", 94, 1, "260–272", "10.1162/REST_a_00139"),
    _a("imai_tingley_yamamoto_2013", ["Imai, K.", "Tingley, D.", "Yamamoto, T."], 2013,
       "Experimental designs for identifying causal mechanisms",
       "Journal of the Royal Statistical Society Series A: Statistics in Society", 176, 1, "5–51",
       "10.1111/j.1467-985X.2012.01032.x"),
    _a("imai_keele_tingley_yamamoto_2011", ["Imai, K.", "Keele, L.", "Tingley, D.", "Yamamoto, T."], 2011,
       "Unpacking the black box of causality: Learning about causal mechanisms from experimental and "
       "observational studies", "American Political Science Review", 105, 4, "765–789",
       "10.1017/S0003055411000414"),
    _a("zubizarreta_2015", ["Zubizarreta, J. R."], 2015,
       "Stable weights that balance covariates for estimation with incomplete outcome data",
       "Journal of the American Statistical Association", 110, 511, "910–922", "10.1080/01621459.2015.1023805"),
    _a("chattopadhyay_hase_zubizarreta_2020", ["Chattopadhyay, A.", "Hase, C. H.", "Zubizarreta, J. R."], 2020,
       "Balancing vs modeling approaches to weighting in practice", "Statistics in Medicine", 39, 24, "3227–3254",
       "10.1002/sim.8659"),
    _a("zhao_percival_2017", ["Zhao, Q.", "Percival, D."], 2017, "Entropy balancing is doubly robust",
       "Journal of Causal Inference", 5, 1, "20160010", "10.1515/jci-2016-0010"),
    _a("hotelling_1931", ["Hotelling, H."], 1931, "The generalization of Student's ratio",
       "The Annals of Mathematical Statistics", 2, 3, "360–378", "10.1214/aoms/1177732979"),
    _a("zellner_1962", ["Zellner, A."], 1962,
       "An efficient method of estimating seemingly unrelated regressions and tests for aggregation bias",
       "Journal of the American Statistical Association", 57, 298, "348–368", "10.1080/01621459.1962.10480664"),
    _b("davidson_mackinnon_2004", ["Davidson, R.", "MacKinnon, J. G."], 2004, "Econometric theory and methods",
       "Oxford University Press"),
    _a("horvitz_thompson_1952", ["Horvitz, D. G.", "Thompson, D. J."], 1952,
       "A generalization of sampling without replacement from a finite universe",
       "Journal of the American Statistical Association", 47, 260, "663–685", "10.1080/01621459.1952.10483446"),
    _a("abadie_athey_imbens_wooldridge_2023", ["Abadie, A.", "Athey, S.", "Imbens, G. W.", "Wooldridge, J. M."], 2023,
       "When should you adjust standard errors for clustering?", "Quarterly Journal of Economics", 138, 1,
       "1–35", "10.1093/qje/qjac038"),
    _b("hall_1992", ["Hall, P."], 1992, "The bootstrap and Edgeworth expansion", "Springer",
       doi="10.1007/978-1-4612-4384-7"),
    _b("kish_1965", ["Kish, L."], 1965, "Survey sampling", "Wiley"),
    _a("heckman_1979", ["Heckman, J. J."], 1979, "Sample selection bias as a specification error", "Econometrica",
       47, 1, "153–161", "10.2307/1912352"),
    _a("das_newey_vella_2003", ["Das, M.", "Newey, W. K.", "Vella, F."], 2003,
       "Nonparametric estimation of sample selection models", "Review of Economic Studies", 70, 1, "33–58",
       "10.1111/1467-937X.00236"),
    _a("newey_2009", ["Newey, W. K."], 2009, "Two-step series estimation of sample selection models",
       "The Econometrics Journal", 12, "", "S217–S229", "10.1111/j.1368-423X.2008.00263.x"),
    _a("puhani_2000", ["Puhani, P."], 2000, "The Heckman correction for sample selection and its critique",
       "Journal of Economic Surveys", 14, 1, "53–68", "10.1111/1467-6419.00104"),
    _a("ferman_pinto_2021", ["Ferman, B.", "Pinto, C."], 2021,
       "Synthetic controls with imperfect pretreatment fit", "Quantitative Economics", 12, 4, "1197–1221",
       "10.3982/qe1596"),
    _a("abadie_lhour_2021", ["Abadie, A.", "L'Hour, J."], 2021,
       "A penalized synthetic control estimator for disaggregated data",
       "Journal of the American Statistical Association", 116, 536, "1817–1834",
       "10.1080/01621459.2021.1971535"),
    _a("firpo_possebom_2018", ["Firpo, S.", "Possebom, V."], 2018,
       "Synthetic control method: Inference, sensitivity analysis and confidence sets",
       "Journal of Causal Inference", 6, 2, "20160026", "10.1515/jci-2016-0026"),
    _a("chiu_lan_liu_xu_2026", ["Chiu, A.", "Lan, X.", "Liu, Z.", "Xu, Y."], 2026,
       "Causal panel analysis under parallel trends: Lessons from a large reanalysis study",
       "American Political Science Review", 120, 1, "245–266", "10.1017/S0003055425000243"),
    _a("ghanem_hirshleifer_ortiz_becerra_2026", ["Ghanem, D.", "Hirshleifer, S.", "Ortiz-Becerra, K."], 2026,
       "Testing attrition bias in field experiments", "Journal of Human Resources", 61, 2, "690–731",
       "10.3368/jhr.0920-11190r2"),
    _a("knox_lowe_mummolo_2020", ["Knox, D.", "Lowe, W.", "Mummolo, J."], 2020,
       "Administrative records mask racially biased policing", "American Political Science Review", 114, 3,
       "619–637", "10.1017/S0003055420000039"),
    _a("zhao_ding_2024", ["Zhao, A.", "Ding, P."], 2024,
       "To adjust or not to adjust? Estimating the average treatment effect in randomized experiments with "
       "missing covariates", "Journal of the American Statistical Association", 119, 545, "450–460",
       "10.1080/01621459.2022.2123814"),
    _a("robins_rotnitzky_zhao_1994", ["Robins, J. M.", "Rotnitzky, A.", "Zhao, L. P."], 1994,
       "Estimation of regression coefficients when some regressors are not always observed",
       "Journal of the American Statistical Association", 89, 427, "846–866", "10.1080/01621459.1994.10476818"),
    _a("robins_rotnitzky_zhao_1995", ["Robins, J. M.", "Rotnitzky, A.", "Zhao, L. P."], 1995,
       "Analysis of semiparametric regression models for repeated outcomes in the presence of missing data",
       "Journal of the American Statistical Association", 90, 429, "106–121", "10.1080/01621459.1995.10476493"),
    _a("nickerson_2008", ["Nickerson, D. W."], 2008, "Is voting contagious? Evidence from two field experiments",
       "American Political Science Review", 102, 1, "49–57", "10.1017/S0003055408080039"),
    _a("imai_jiang_2020", ["Imai, K.", "Jiang, Z."], 2020,
       "Identification and sensitivity analysis of contagion effects in randomized placebo-controlled trials",
       "Journal of the Royal Statistical Society Series A: Statistics in Society", 183, 4, "1637–1657",
       "10.1111/rssa.12528"),
    _a("hainmueller_mummolo_xu_2019", ["Hainmueller, J.", "Mummolo, J.", "Xu, Y."], 2019,
       "How much should we trust estimates from multiplicative interaction models? Simple tools to improve empirical practice",
       "Political Analysis", 27, 2, "163–192", "10.1017/pan.2018.46"),
    _a("simonsohn_2024", ["Simonsohn, U."], 2024,
       "Interacting with curves: How to validly test and probe interactions in the real (nonlinear) world",
       "Advances in Methods and Practices in Psychological Science", 7, 1, "25152459231207787",
       "10.1177/25152459231207787"),
    _a("callen_et_al_2025", ["Callen, M.", "Gulzar, S.", "Hasanain, A.", "Khan, M. Y.", "Rezaee, A."], 2025,
       "Personalities and public sector performance: Evidence from a health experiment in Pakistan",
       "Economic Development and Cultural Change", 73, 3, "1439–1474", "10.1086/731673"),
    _a("manski_1993", ["Manski, C. F."], 1993, "Identification of endogenous social effects: The reflection problem",
       "Review of Economic Studies", 60, 3, "531–542", "10.2307/2298123"),
    _a("kitagawa_2015", ["Kitagawa, T."], 2015, "A test for instrument validity", "Econometrica", 83, 5,
       "2043–2063", "10.3982/ECTA11974"),
    _a("huber_mellace_2015", ["Huber, M.", "Mellace, G."], 2015,
       "Testing instrument validity for LATE identification based on inequality moment constraints",
       "Review of Economics and Statistics", 97, 2, "398–411", "10.1162/REST_a_00450"),
    _a("angrist_imbens_krueger_1999", ["Angrist, J. D.", "Imbens, G. W.", "Krueger, A. B."], 1999,
       "Jackknife instrumental variables estimation", "Journal of Applied Econometrics", 14, 1, "57–67",
       "10.1002/(SICI)1099-1255(199901/02)14:1<57::AID-JAE501>3.0.CO;2-G"),
    _b("goldsmith_pinkham_hull_kolesar_2025", ["Goldsmith-Pinkham, P.", "Hull, P.", "Kolesár, M."], 2025,
       "Leniency designs: An operator's manual", "NBER Working Paper 34473", doi="10.3386/w34473"),
    _a("balke_pearl_1997", ["Balke, A.", "Pearl, J."], 1997,
       "Bounds on treatment effects from studies with imperfect compliance",
       "Journal of the American Statistical Association", 92, 439, "1171–1176", "10.1080/01621459.1997.10474074"),
    _a("imbens_manski_2004", ["Imbens, G. W.", "Manski, C. F."], 2004,
       "Confidence intervals for partially identified parameters", "Econometrica", 72, 6, "1845–1857",
       "10.1111/j.1468-0262.2004.00555.x"),
    _a("lee_2009", ["Lee, D. S."], 2009,
       "Training, wages, and sample selection: Estimating sharp bounds on treatment effects",
       "Review of Economic Studies", 76, 3, "1071–1102", "10.1111/j.1467-937X.2009.00536.x"),
    _a("chernozhukov_wuthrich_zhu_2021", ["Chernozhukov, V.", "Wüthrich, K.", "Zhu, Y."], 2021,
       "An exact and robust conformal inference method for counterfactual and synthetic controls",
       "Journal of the American Statistical Association", 116, 536, "1849–1864", "10.1080/01621459.2021.1920957"),
    _a("cinelli_forney_pearl_2024", ["Cinelli, C.", "Forney, A.", "Pearl, J."], 2024,
       "A crash course in good and bad controls", "Sociological Methods & Research", 53, 3, "1071–1104",
       "10.1177/00491241221099552"),
    _a("pearl_1995", ["Pearl, J."], 1995, "Causal diagrams for empirical research", "Biometrika", 82, 4,
       "669–688", "10.1093/biomet/82.4.669"),
    _a("henckel_perkovic_maathuis_2022", ["Henckel, L.", "Perković, E.", "Maathuis, M. H."], 2022,
       "Graphical criteria for efficient total effect estimation via adjustment in causal linear models",
       "Journal of the Royal Statistical Society: Series B", 84, 2, "579–599", "10.1111/rssb.12451"),
    _a("aronow_samii_2017", ["Aronow, P. M.", "Samii, C."], 2017,
       "Estimating average causal effects under general interference, with application to a social network "
       "experiment", "Annals of Applied Statistics", 11, 4, "1912–1947", "10.1214/16-AOAS1005"),
    _a("hudgens_halloran_2008", ["Hudgens, M. G.", "Halloran, M. E."], 2008, "Toward causal inference with interference",
       "Journal of the American Statistical Association", 103, 482, "832–842", "10.1198/016214508000000292"),
    _a("anderson_2008", ["Anderson, M. L."], 2008,
       "Multiple inference and gender differences in the effects of early intervention: A reevaluation of the "
       "Abecedarian, Perry Preschool, and Early Training Projects", "Journal of the American Statistical Association",
       103, 484, "1481–1495", "10.1198/016214508000000841"),
    _a("bai_romano_shaikh_2022", ["Bai, Y.", "Romano, J. P.", "Shaikh, A. M."], 2022,
       "Inference in experiments with matched pairs", "Journal of the American Statistical Association", 117, 540,
       "1726–1737", "10.1080/01621459.2021.1883437"),
    _a("fogarty_2018", ["Fogarty, C. B."], 2018,
       "On mitigating the analytical limitations of finely stratified experiments",
       "Journal of the Royal Statistical Society: Series B", 80, 5, "1035–1056", "10.1111/rssb.12290"),
    _a("bai_2022", ["Bai, Y."], 2022, "Optimality of matched-pair designs in randomized controlled trials",
       "American Economic Review", 112, 12, "3911–3940", "10.1257/aer.20201856"),
    _a("imai_keele_yamamoto_2010", ["Imai, K.", "Keele, L.", "Yamamoto, T."], 2010,
       "Identification, inference and sensitivity analysis for causal mediation effects", "Statistical Science",
       25, 1, "51–71", "10.1214/10-STS321"),
    _a("baron_kenny_1986", ["Baron, R. M.", "Kenny, D. A."], 1986,
       "The moderator-mediator variable distinction in social psychological research: Conceptual, strategic, "
       "and statistical considerations", "Journal of Personality and Social Psychology", 51, 6, "1173–1182",
       "10.1037/0022-3514.51.6.1173"),
    _a("acharya_blackwell_sen_2016", ["Acharya, A.", "Blackwell, M.", "Sen, M."], 2016,
       "Explaining causal findings without bias: Detecting and assessing direct effects",
       "American Political Science Review", 110, 3, "512–529", "10.1017/S0003055416000216"),
    _a("sobel_1982", ["Sobel, M. E."], 1982,
       "Asymptotic confidence intervals for indirect effects in structural equation models",
       "Sociological Methodology", 13, "", "290–312", "10.2307/270723"),
    _a("card_lee_pei_weber_2015", ["Card, D.", "Lee, D. S.", "Pei, Z.", "Weber, A."], 2015,
       "Inference on causal effects in a generalized regression kink design", "Econometrica", 83, 6,
       "2453–2483", "10.3982/ECTA11224"),
    # --------------------------------------------------- synthetic control
    _a("abadie_gardeazabal_2003", ["Abadie, A.", "Gardeazabal, J."], 2003,
       "The economic costs of conflict: A case study of the Basque Country", "American Economic Review",
       93, 1, "113–132", "10.1257/000282803321455188"),
    _a("abadie_diamond_hainmueller_2010", ["Abadie, A.", "Diamond, A.", "Hainmueller, J."], 2010,
       "Synthetic control methods for comparative case studies: Estimating the effect of California's tobacco "
       "control program", "Journal of the American Statistical Association", 105, 490, "493–505",
       "10.1198/jasa.2009.ap08746"),
    # --------------------------------------------------------------- DML
    _a("robinson_1988", ["Robinson, P. M."], 1988, "Root-N-consistent semiparametric regression", "Econometrica",
       56, 4, "931–954", "10.2307/1912705"),
    _a("chernozhukov_et_al_2018", ["Chernozhukov, V.", "Chetverikov, D.", "Demirer, M.", "Duflo, E.", "Hansen, C.",
                                   "Newey, W.", "Robins, J."], 2018,
       "Double/debiased machine learning for treatment and structural parameters", "Econometrics Journal",
       21, 1, "C1–C68", "10.1111/ectj.12097"),
    # ------------------------------------------------------ game theory
    _b("von_neumann_morgenstern_1944", ["von Neumann, J.", "Morgenstern, O."], 1944,
       "Theory of games and economic behavior", "Princeton University Press"),
    _a("nash_1950", ["Nash, J. F."], 1950, "The bargaining problem", "Econometrica", 18, 2, "155–162",
       "10.2307/1907266"),
    Reference("tucker_1950", "unpublished", ("Tucker, A. W.",), 1950, "A two-person dilemma",
              "Unpublished manuscript, Stanford University"),
    _b("luce_raiffa_1957", ["Luce, R. D.", "Raiffa, H."], 1957, "Games and decisions: Introduction and critical survey",
       "Wiley"),
    _a("maynard_smith_price_1973", ["Maynard Smith, J.", "Price, G. R."], 1973, "The logic of animal conflict",
       "Nature", 246, 5427, "15–18", "10.1038/246015a0"),
    _b("rousseau_1755", ["Rousseau, J.-J."], 1755,
       "Discours sur l'origine et les fondements de l'inégalité parmi les hommes", "Marc-Michel Rey"),
    _b("axelrod_1984", ["Axelrod, R."], 1984, "The evolution of cooperation", "Basic Books"),
    _a("tsebelis_1989", ["Tsebelis, G."], 1989,
       "The abuse of probability in political analysis: The Robinson Crusoe fallacy",
       "American Political Science Review", 83, 1, "77–91", "10.2307/1956435"),
    _a("andreozzi_2004", ["Andreozzi, L."], 2004,
       "Rewarding policemen increases crime. Another surprising result from the inspection game", "Public Choice",
       121, "1–2", "69–82", "10.1007/s11127-004-6166-x"),
    _b("fudenberg_tirole_1991", ["Fudenberg, D.", "Tirole, J."], 1991, "Game theory", "MIT Press"),
    _b("skyrms_2004", ["Skyrms, B."], 2004, "The stag hunt and the evolution of social structure",
       "Cambridge University Press", doi="10.1017/CBO9781139165228"),
    _a("mckelvey_palfrey_1995", ["McKelvey, R. D.", "Palfrey, T. R."], 1995,
       "Quantal response equilibria for normal form games", "Games and Economic Behavior", 10, 1, "6–38",
       "10.1006/game.1995.1023"),
    _a("avis_et_al_2010", ["Avis, D.", "Rosenberg, G. D.", "Savani, R.", "von Stengel, B."], 2010,
       "Enumeration of Nash equilibria for two-player games", "Economic Theory", 42, 1, "9–37",
       "10.1007/s00199-009-0449-x"),
    _a("rubinstein_1982", ["Rubinstein, A."], 1982, "Perfect equilibrium in a bargaining model", "Econometrica",
       50, 1, "97–109", "10.2307/1912531"),
    _a("binmore_rubinstein_wolinsky_1986", ["Binmore, K.", "Rubinstein, A.", "Wolinsky, A."], 1986,
       "The Nash bargaining solution in economic modelling", "RAND Journal of Economics", 17, 2, "176–188",
       "10.2307/2555382"),
    _b("von_stackelberg_1934", ["von Stackelberg, H."], 1934, "Marktform und Gleichgewicht", "Springer"),
    _a("dixit_1987", ["Dixit, A."], 1987, "Strategic behavior in contests", "American Economic Review", 77, 5,
       "891–898", url="https://www.jstor.org/stable/1810215"),
    # ------------------------------------------ structural estimation
    _a("hansen_1982", ["Hansen, L. P."], 1982, "Large sample properties of generalized method of moments estimators",
       "Econometrica", 50, 4, "1029–1054", "10.2307/1912775"),
    _a("hansen_singleton_1982", ["Hansen, L. P.", "Singleton, K. J."], 1982,
       "Generalized instrumental variables estimation of nonlinear rational expectations models", "Econometrica",
       50, 5, "1269–1286", "10.2307/1911873"),
    # -------------------------------------------- public choice models
    _a("black_1948", ["Black, D."], 1948, "On the rationale of group decision-making", "Journal of Political Economy",
       56, 1, "23–34", "10.1086/256633"),
    _b("downs_1957", ["Downs, A."], 1957, "An economic theory of democracy", "Harper & Row"),
    _a("lindbeck_weibull_1987", ["Lindbeck, A.", "Weibull, J. W."], 1987,
       "Balanced-budget redistribution as the outcome of political competition", "Public Choice", 52, 3,
       "273–297", "10.1007/BF00116710"),
    _b("persson_tabellini_2000", ["Persson, T.", "Tabellini, G."], 2000,
       "Political economics: Explaining economic policy", "MIT Press"),
    Reference("tullock_1980", "chapter", ("Tullock, G.",), 1980, "Efficient rent seeking",
              "In J. M. Buchanan, R. D. Tollison, & G. Tullock (Eds.), Toward a theory of the rent-seeking society "
              "(pp. 97–112). Texas A&M University Press"),
    _a("hillman_riley_1989", ["Hillman, A. L.", "Riley, J. G."], 1989, "Politically contestable rents and transfers",
       "Economics & Politics", 1, 1, "17–39", "10.1111/j.1468-0343.1989.tb00003.x"),
    _b("niskanen_1971", ["Niskanen, W. A."], 1971, "Bureaucracy and representative government", "Aldine-Atherton"),
    _b("mueller_2003", ["Mueller, D. C."], 2003, "Public choice III", "Cambridge University Press",
       doi="10.1017/CBO9780511813771"),
    _a("samuelson_1954", ["Samuelson, P. A."], 1954, "The pure theory of public expenditure",
       "Review of Economics and Statistics", 36, 4, "387–389", "10.2307/1925895"),
    _a("bergstrom_blume_varian_1986", ["Bergstrom, T.", "Blume, L.", "Varian, H."], 1986,
       "On the private provision of public goods", "Journal of Public Economics", 29, 1, "25–49",
       "10.1016/0047-2727(86)90024-1"),
    _b("coughlin_1992", ["Coughlin, P. J."], 1992, "Probabilistic voting theory", "Cambridge University Press",
       doi="10.1017/CBO9780511895395"),
    _a("lin_enelow_dorussen_1999", ["Lin, T.-M.", "Enelow, J. M.", "Dorussen, H."], 1999,
       "Equilibrium in multicandidate probabilistic spatial voting", "Public Choice", 98, "1–2", "59–82",
       "10.1023/A:1018391410733"),
    _a("schofield_2007", ["Schofield, N."], 2007,
       "The mean voter theorem: Necessary and sufficient conditions for convergent equilibrium",
       "Review of Economic Studies", 74, 3, "965–980", "10.1111/j.1467-937X.2007.00444.x"),
    _a("snyder_1989", ["Snyder, J. M."], 1989, "Election goals and the allocation of campaign resources",
       "Econometrica", 57, 3, "637–660", "10.2307/1911056"),
    _b("konrad_2009", ["Konrad, K. A."], 2009, "Strategy and dynamics in contests", "Oxford University Press"),
    # --------------------------------------------- industrial organization
    _b("cournot_1838", ["Cournot, A.-A."], 1838,
       "Recherches sur les principes mathématiques de la théorie des richesses", "Hachette"),
    _b("tirole_1988", ["Tirole, J."], 1988, "The theory of industrial organization", "MIT Press"),
    _a("singh_vives_1984", ["Singh, N.", "Vives, X."], 1984, "Price and quantity competition in a differentiated duopoly",
       "RAND Journal of Economics", 15, 4, "546–554", "10.2307/2555525"),
    _b("vives_1999", ["Vives, X."], 1999, "Oligopoly pricing: Old ideas and new tools", "MIT Press"),
    _a("bulow_geanakoplos_klemperer_1985", ["Bulow, J. I.", "Geanakoplos, J. D.", "Klemperer, P. D."], 1985,
       "Multimarket oligopoly: Strategic substitutes and complements", "Journal of Political Economy", 93, 3,
       "488–511", "10.1086/261312"),
    # ------------------------------------------- key readings of the Method Guide
    # Peer-reviewed journal articles only; metadata checked against Crossref on 2026-11-21.
    _a("bruhn_mckenzie_2009", ["Bruhn, M.", "McKenzie, D."], 2009,
       "In pursuit of balance: Randomization in practice in development field experiments",
       "American Economic Journal: Applied Economics", 1, 4, "200–232", "10.1257/app.1.4.200"),
    _a("imbens_lemieux_2008", ["Imbens, G. W.", "Lemieux, T."], 2008,
       "Regression discontinuity designs: A guide to practice", "Journal of Econometrics", 142, 2, "615–635",
       "10.1016/j.jeconom.2007.05.001"),
    _a("lee_lemieux_2010", ["Lee, D. S.", "Lemieux, T."], 2010, "Regression discontinuity designs in economics",
       "Journal of Economic Literature", 48, 2, "281–355", "10.1257/jel.48.2.281"),
    _a("mccrary_2008", ["McCrary, J."], 2008,
       "Manipulation of the running variable in the regression discontinuity design: A density test",
       "Journal of Econometrics", 142, 2, "698–714", "10.1016/j.jeconom.2007.05.005"),
    _a("cattaneo_jansson_ma_2020", ["Cattaneo, M. D.", "Jansson, M.", "Ma, X."], 2020,
       "Simple local polynomial density estimators", "Journal of the American Statistical Association", 115, 531,
       "1449–1455", "10.1080/01621459.2019.1635480"),
    _a("rambachan_roth_2023", ["Rambachan, A.", "Roth, J."], 2023, "A more credible approach to parallel trends",
       "Review of Economic Studies", 90, 5, "2555–2591", "10.1093/restud/rdad018"),
    _a("roth_santanna_bilinski_poe_2023", ["Roth, J.", "Sant'Anna, P. H. C.", "Bilinski, A.", "Poe, J."], 2023,
       "What's trending in difference-in-differences? A synthesis of the recent econometrics literature",
       "Journal of Econometrics", 235, 2, "2218–2244", "10.1016/j.jeconom.2023.03.008"),
    _a("benjamini_hochberg_1995", ["Benjamini, Y.", "Hochberg, Y."], 1995,
       "Controlling the false discovery rate: A practical and powerful approach to multiple testing",
       "Journal of the Royal Statistical Society: Series B (Methodological)", 57, 1, "289–300",
       "10.1111/j.2517-6161.1995.tb02031.x"),
    _a("benjamini_yekutieli_2001", ["Benjamini, Y.", "Yekutieli, D."], 2001,
       "The control of the false discovery rate in multiple testing under dependency", "The Annals of Statistics",
       29, 4, "1165–1188", "10.1214/aos/1013699998"),
    _a("romano_wolf_2005", ["Romano, J. P.", "Wolf, M."], 2005, "Stepwise multiple testing as formalized data snooping",
       "Econometrica", 73, 4, "1237–1282", "10.1111/j.1468-0262.2005.00615.x"),
    _a("romano_wolf_2016", ["Romano, J. P.", "Wolf, M."], 2016,
       "Efficient computation of adjusted p-values for resampling-based stepdown multiple testing",
       "Statistics & Probability Letters", 113, "", "38–40", "10.1016/j.spl.2016.02.012"),
    _a("hartman_hidalgo_2018", ["Hartman, E.", "Hidalgo, F. D."], 2018,
       "An equivalence approach to balance and placebo tests", "American Journal of Political Science", 62, 4,
       "1000–1013", "10.1111/ajps.12387"),
    _a("heckman_ichimura_todd_1997", ["Heckman, J. J.", "Ichimura, H.", "Todd, P. E."], 1997,
       "Matching as an econometric evaluation estimator: Evidence from evaluating a job training programme",
       "Review of Economic Studies", 64, 4, "605–654", "10.2307/2971733"),
    _a("abadie_2005", ["Abadie, A."], 2005, "Semiparametric difference-in-differences estimators",
       "Review of Economic Studies", 72, 1, "1–19", "10.1111/0034-6527.00321"),
    _a("santanna_zhao_2020", ["Sant'Anna, P. H. C.", "Zhao, J."], 2020, "Doubly robust difference-in-differences estimators",
       "Journal of Econometrics", 219, 1, "101–122", "10.1016/j.jeconom.2020.06.003"),
    _a("olden_moen_2022", ["Olden, A.", "Møen, J."], 2022, "The triple difference estimator",
       "The Econometrics Journal", 25, 3, "531–553", "10.1093/ectj/utac010"),
    _a("li_morgan_zaslavsky_2018", ["Li, F.", "Morgan, K. L.", "Zaslavsky, A. M."], 2018,
       "Balancing covariates via propensity score weighting", "Journal of the American Statistical Association",
       113, 521, "390–400", "10.1080/01621459.2016.1260466"),
    _a("hainmueller_2012", ["Hainmueller, J."], 2012,
       "Entropy balancing for causal effects: A multivariate reweighting method to produce balanced samples in "
       "observational studies", "Political Analysis", 20, 1, "25–46", "10.1093/pan/mpr025"),
    _a("iacus_king_porro_2012", ["Iacus, S. M.", "King, G.", "Porro, G."], 2012,
       "Causal inference without balance checking: Coarsened exact matching", "Political Analysis", 20, 1, "1–24",
       "10.1093/pan/mpr013"),
    _a("dette_schumann_2024", ["Dette, H.", "Schumann, M."], 2024,
       "Testing for equivalence of pre-trends in difference-in-differences estimation",
       "Journal of Business & Economic Statistics", 42, 4, "1289–1301", "10.1080/07350015.2024.2308121"),
    _a("bilinski_hatfield_2026", ["Bilinski, A.", "Hatfield, L. A."], 2026,
       "Nothing to see here? A non-inferiority approach to parallel trends", "Statistics in Medicine", 45, "3-5",
       "e70296", "10.1002/sim.70296"),
    _a("sun_abraham_2021", ["Sun, L.", "Abraham, S."], 2021,
       "Estimating dynamic treatment effects in event studies with heterogeneous treatment effects",
       "Journal of Econometrics", 225, 2, "175–199", "10.1016/j.jeconom.2020.09.006"),
    _a("freyaldenhoven_hansen_shapiro_2019", ["Freyaldenhoven, S.", "Hansen, C.", "Shapiro, J. M."], 2019,
       "Pre-event trends in the panel event-study design", "American Economic Review", 109, 9, "3307–3338",
       "10.1257/aer.20180609"),
    _a("borusyak_jaravel_spiess_2024", ["Borusyak, K.", "Jaravel, X.", "Spiess, J."], 2024,
       "Revisiting event-study designs: Robust and efficient estimation", "Review of Economic Studies", 91, 6,
       "3253–3285", "10.1093/restud/rdae007"),
    _a("abadie_diamond_hainmueller_2015", ["Abadie, A.", "Diamond, A.", "Hainmueller, J."], 2015,
       "Comparative politics and the synthetic control method", "American Journal of Political Science", 59, 2,
       "495–510", "10.1111/ajps.12116"),
    _a("abadie_2021", ["Abadie, A."], 2021,
       "Using synthetic controls: Feasibility, data requirements, and methodological aspects",
       "Journal of Economic Literature", 59, 2, "391–425", "10.1257/jel.20191450"),
    _a("arkhangelsky_et_al_2021", ["Arkhangelsky, D.", "Athey, S.", "Hirshberg, D. A.", "Imbens, G. W.",
                                   "Wager, S."], 2021,
       "Synthetic difference-in-differences", "American Economic Review", 111, 12, "4088–4118",
       "10.1257/aer.20190159"),
    _a("xu_2017", ["Xu, Y."], 2017,
       "Generalized synthetic control method: Causal inference with interactive fixed effects models",
       "Political Analysis", 25, 1, "57–76", "10.1017/pan.2016.2"),
    _a("athey_et_al_2021", ["Athey, S.", "Bayati, M.", "Doudchenko, N.", "Imbens, G.", "Khosravi, K."], 2021,
       "Matrix completion methods for causal panel data models",
       "Journal of the American Statistical Association", 116, 536, "1716–1730",
       "10.1080/01621459.2021.1891924"),
    _a("bai_2009", ["Bai, J."], 2009, "Panel data models with interactive fixed effects", "Econometrica", 77, 4,
       "1229–1279", "10.3982/ECTA6135"),
    _a("angrist_imbens_rubin_1996", ["Angrist, J. D.", "Imbens, G. W.", "Rubin, D. B."], 1996,
       "Identification of causal effects using instrumental variables",
       "Journal of the American Statistical Association", 91, 434, "444–455", "10.1080/01621459.1996.10476902"),
    _a("kontopantelis_et_al_2015", ["Kontopantelis, E.", "Doran, T.", "Springate, D. A.", "Buchan, I.",
                                    "Reeves, D."], 2015,
       "Regression based quasi-experimental approach when randomisation is not an option: Interrupted time series "
       "analysis", "BMJ", 350, "", "h2750", "10.1136/bmj.h2750"),
    _a("lopez_bernal_cummins_gasparrini_2017", ["Lopez Bernal, J.", "Cummins, S.", "Gasparrini, A."], 2017,
       "Interrupted time series regression for the evaluation of public health interventions: A tutorial",
       "International Journal of Epidemiology", 46, 1, "348–355", "10.1093/ije/dyw098"),
    _a("wagner_et_al_2002", ["Wagner, A. K.", "Soumerai, S. B.", "Zhang, F.", "Ross-Degnan, D."], 2002,
       "Segmented regression analysis of interrupted time series studies in medication use research",
       "Journal of Clinical Pharmacy and Therapeutics", 27, 4, "299–309", "10.1046/j.1365-2710.2002.00430.x"),
    _a("newey_west_1987", ["Newey, W. K.", "West, K. D."], 1987,
       "A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix",
       "Econometrica", 55, 3, "703–708", "10.2307/1913610"),
    _a("turner_et_al_2021", ["Turner, S. L.", "Forbes, A. B.", "Karahalios, A.", "Taljaard, M.", "McKenzie, J. E."],
       2021, "Evaluation of statistical methods used in the analysis of interrupted time series studies: A "
       "simulation study", "BMC Medical Research Methodology", 21, 1, "181", "10.1186/s12874-021-01364-0"),
    _a("newey_west_1994", ["Newey, W. K.", "West, K. D."], 1994, "Automatic lag selection in covariance matrix estimation",
       "The Review of Economic Studies", 61, 4, "631–653", "10.2307/2297912"),
    _a("stuart_2010", ["Stuart, E. A."], 2010, "Matching methods for causal inference: A review and a look forward",
       "Statistical Science", 25, 1, "1–21", "10.1214/09-STS313"),
    _a("imbens_2004", ["Imbens, G. W."], 2004,
       "Nonparametric estimation of average treatment effects under exogeneity: A review",
       "Review of Economics and Statistics", 86, 1, "4–29", "10.1162/003465304323023651"),
    _a("austin_2011", ["Austin, P. C."], 2011,
       "An introduction to propensity score methods for reducing the effects of confounding in observational "
       "studies", "Multivariate Behavioral Research", 46, 3, "399–424", "10.1080/00273171.2011.568786"),
    _a("belloni_chernozhukov_hansen_2014", ["Belloni, A.", "Chernozhukov, V.", "Hansen, C."], 2014,
       "Inference on treatment effects after selection among high-dimensional controls",
       "Review of Economic Studies", 81, 2, "608–650", "10.1093/restud/rdt044"),
    # ------------------------------------------- equilibria by optimisation
    _a("armstrong_kolesar_2018", ["Armstrong, T. B.", "Kolesár, M."], 2018,
       "Optimal inference in a class of regression models", "Econometrica", 86, 2, "655–683", "10.3982/ECTA14434"),
    _a("nikaido_isoda_1955", ["Nikaidô, H.", "Isoda, K."], 1955, "Note on non-cooperative convex games",
       "Pacific Journal of Mathematics", 5, 5, "807–815", "10.2140/pjm.1955.5.807"),
    _a("mangasarian_stone_1964", ["Mangasarian, O. L.", "Stone, H."], 1964,
       "Two-person nonzero-sum games and quadratic programming", "Journal of Mathematical Analysis and Applications",
       9, 3, "348–355", "10.1016/0022-247X(64)90021-6"),
    _a("von_heusinger_kanzow_2009", ["von Heusinger, A.", "Kanzow, C."], 2009,
       "Optimization reformulations of the generalized Nash equilibrium problem using Nikaido-Isoda-type "
       "functions", "Computational Optimization and Applications", 43, 3, "353–377", "10.1007/s10589-007-9145-6"),
    # ----------------------------------- reference books of the Method Guide
    # Checked on 2026-11-22: against Crossref where the book has a DOI, else
    # against its ISBN record at Open Library (title, authors, year, publisher).
    _b("imbens_rubin_2015", ["Imbens, G. W.", "Rubin, D. B."], 2015,
       "Causal inference for statistics, social, and biomedical sciences: An introduction",
       "Cambridge University Press", doi="10.1017/CBO9781139025751"),
    _b("morgan_winship_2014", ["Morgan, S. L.", "Winship, C."], 2014,
       "Counterfactuals and causal inference: Methods and principles for social research (2nd ed.)",
       "Cambridge University Press", doi="10.1017/CBO9781107587991"),
    _b("pearl_2009", ["Pearl, J."], 2009, "Causality: Models, reasoning, and inference (2nd ed.)",
       "Cambridge University Press", doi="10.1017/CBO9780511803161"),
    _b("angrist_pischke_2015", ["Angrist, J. D.", "Pischke, J.-S."], 2015,
       "Mastering 'metrics: The path from cause to effect", "Princeton University Press", note="ISBN 978-0-691-15284-4."),
    _b("cunningham_2021", ["Cunningham, S."], 2021, "Causal inference: The mixtape", "Yale University Press",
       note="ISBN 978-0-300-25168-5."),
    _b("huntington_klein_2021", ["Huntington-Klein, N."], 2021,
       "The effect: An introduction to research design and causality", "Chapman and Hall/CRC",
       doi="10.1201/9781003226055"),
    _b("gerber_green_2012", ["Gerber, A. S.", "Green, D. P."], 2012,
       "Field experiments: Design, analysis, and interpretation", "W. W. Norton", note="ISBN 978-0-393-97995-4."),
    _b("glennerster_takavarasha_2013", ["Glennerster, R.", "Takavarasha, K."], 2013,
       "Running randomized evaluations: A practical guide", "Princeton University Press",
       note="ISBN 978-0-691-15924-9."),
    _b("cattaneo_idrobo_titiunik_2019", ["Cattaneo, M. D.", "Idrobo, N.", "Titiunik, R."], 2019,
       "A practical introduction to regression discontinuity designs: Foundations", "Cambridge University Press",
       doi="10.1017/9781108684606"),
    _b("shadish_cook_campbell_2002", ["Shadish, W. R.", "Cook, T. D.", "Campbell, D. T."], 2002,
       "Experimental and quasi-experimental designs for generalized causal inference", "Houghton Mifflin",
       note="ISBN 978-0-395-61556-0; published July 2001, copyright 2002."),
    _b("rosenbaum_2002", ["Rosenbaum, P. R."], 2002, "Observational studies (2nd ed.)", "Springer",
       doi="10.1007/978-1-4757-3692-2"),
    _b("rosenbaum_2010", ["Rosenbaum, P. R."], 2010, "Design of observational studies", "Springer",
       doi="10.1007/978-1-4419-1213-8"),
]

REFERENCES: dict[str, Reference] = {r.key: r for r in _ENTRIES}
assert len(REFERENCES) == len(_ENTRIES), "duplicate reference key"


# What each method, check and solver of the app rests on (citation items).
METHOD_REFERENCES: dict[str, tuple[str, ...]] = {
    "did": ("angrist_pischke_2009:ch. 5", "bertrand_duflo_mullainathan_2004"),
    "triple_diff": ("olden_moen_2022",),
    "interference": ("aronow_samii_2017", "hudgens_halloran_2008"),
    "iv_bounds": ("balke_pearl_1997", "imbens_manski_2004"),
    "match_options": ("abadie_imbens_2006", "abadie_imbens_2011", "abadie_imbens_2016", "diamond_sekhon_2013",
                      "hartman_hidalgo_2018", "imai_king_stuart_2008"),
    "iv_compliers": ("abadie_2003", "marbach_hangartner_2020", "imbens_rubin_1997", "wooldridge_2015", "hausman_1978"),
    "late_tests": ("kitagawa_2015", "huber_mellace_2015", "balke_pearl_1997"),
    "shift_share": ("autor_dorn_hanson_2013", "borusyak_hull_jaravel_2022", "adao_kolesar_morales_2019",
                    "goldsmith_pinkham_sorkin_swift_2020"),
    "did_power": ("burlig_preonas_woerman_2020", "weiss_2026"),
    "sc_inference": ("cattaneo_feng_titiunik_2021", "li_2020"),
    "boundary_rd": ("cattaneo_titiunik_yu_2026", "keele_titiunik_2015", "dell_2010", "conley_1999", "kelly_2019"),
    "factorial": ("muralidharan_romero_wuthrich_2025",),
    "cluster_pairs": ("imai_king_nall_2009", "bai_liu_shaikh_tabord_meehan_2024", "bai_romano_shaikh_2022"),
    "spatial_interference": ("wang_samii_chang_aronow_2025", "conley_1999"),
    "attrition": ("ghanem_hirshleifer_ortiz_becerra_2026", "lee_2009"),
    "admin_records": ("knox_lowe_mummolo_2020",),
    "missing_data": ("robins_rotnitzky_zhao_1994", "robins_rotnitzky_zhao_1995", "zhao_ding_2024", "lin_2013"),
    "contagion": ("nickerson_2008", "imai_jiang_2020", "manski_1993"),
    "moderation": ("hainmueller_mummolo_xu_2019", "simonsohn_2024", "callen_et_al_2025"),
    "design_extensions": ("higgins_savje_sekhon_2016", "bai_liu_tabord_meehan_2024",
                          "bai_guo_shaikh_tabord_meehan_2025", "bai_romano_shaikh_2022"),
    "cluster_small_sample": ("moulton_1986", "imbens_kolesar_2016", "pustejovsky_tipton_2018",
                             "cameron_gelbach_miller_2008", "mackinnon_webb_2017"),
    "intensive_margin": ("staub_2014", "lee_2009", "semenova_2025", "samii_wang_zhou_2026", "imbens_manski_2004"),
    "matching_inference": ("abadie_imbens_2006", "abadie_imbens_2008", "abadie_imbens_2011", "otsu_rai_2017",
                           "politis_romano_1994"),
    "mechanism_tests": ("kwon_roth_2026", "kitagawa_2015", "baron_kenny_1986"),
    "double_sampling": ("coppock_gerber_green_kern_2017", "imbens_manski_2004"),
    "iv_exclusion": ("van_kippersluis_rietveld_2018", "conley_hansen_rossi_2012"),
    "mediation_designs": ("imai_tingley_yamamoto_2013", "imai_keele_tingley_yamamoto_2011"),
    "stable_balancing": ("zubizarreta_2015", "chattopadhyay_hase_zubizarreta_2020", "hainmueller_2012",
                         "zhao_percival_2017"),
    "omnibus": ("hotelling_1931", "zellner_1962", "davidson_mackinnon_2004", "anderson_2008"),
    "sampling_design": ("kish_1965", "horvitz_thompson_1952", "hall_1992", "cameron_gelbach_miller_2008",
                        "mackinnon_webb_2017", "abadie_athey_imbens_wooldridge_2023"),
    "selection_model": ("heckman_1979", "das_newey_vella_2003", "newey_2009", "puhani_2000"),
    "dml_biases": ("chernozhukov_et_al_2018",),
    "sc_refinements": ("ferman_pinto_2021", "abadie_lhour_2021", "firpo_possebom_2018"),
    "pooled_sc": ("ben_michael_feller_rothstein_2022", "abadie_diamond_hainmueller_2010"),
    "did_hte_test": ("chiu_lan_liu_xu_2026", "wooldridge_2025", "borusyak_jaravel_spiess_2024"),
    "did_lp_etwfe": ("wooldridge_2025", "dube_girardi_jorda_taylor_2025", "callaway_santanna_2021",
                     "borusyak_jaravel_spiess_2024"),
    "matched_did": ("daw_hatfield_2018",),
    "did_bracketing": ("ye_keele_hasegawa_small_2024",),
    "did_continuous": ("callaway_goodman_bacon_santanna_2026",),
    "intermediate_outcome": ("imai_keele_yamamoto_2010", "imai_tingley_yamamoto_2013"),
    "bacon_att": ("goodman_bacon_2021", "dechaisemartin_dhaultfoeuille_2020"),
    "sate_pate": ("imbens_rubin_2015:ch. 6", "samii_aronow_2012", "freedman_2008", "aronow_green_lee_2014", "lin_2013"),
    "judge_iv": ("goldsmith_pinkham_hull_kolesar_2025", "angrist_imbens_krueger_1999"),
    "bounds": ("lee_2009", "imbens_manski_2004"),
    "conformal": ("chernozhukov_wuthrich_zhu_2021",),
    "dag": ("pearl_2009", "cinelli_forney_pearl_2024", "henckel_perkovic_maathuis_2022"),
    "do_calculus": ("pearl_1995", "pearl_2009"),
    "summary_index": ("anderson_2008",),
    "blocked_designs": ("bai_romano_shaikh_2022", "fogarty_2018", "bai_2022"),
    "mediation": ("imai_keele_yamamoto_2010", "baron_kenny_1986", "acharya_blackwell_sen_2016", "sobel_1982"),
    "rd_kink": ("card_lee_pei_weber_2015", "calonico_cattaneo_titiunik_2014"),
    "rd_discrete": ("kolesar_rothe_2018", "armstrong_kolesar_2020", "lee_card_2008", "cattaneo_frandsen_titiunik_2015"),
    "conditional_did": ("heckman_ichimura_todd_1997", "abadie_2005", "santanna_zhao_2020"),
    "event_study": ("angrist_pischke_2009:ch. 5", "hartman_hidalgo_2018", "bilinski_hatfield_2026",
                    "dette_schumann_2024"),
    "staggered": ("callaway_santanna_2021", "sun_abraham_2021", "borusyak_jaravel_spiess_2024", "goodman_bacon_2021", "dechaisemartin_dhaultfoeuille_2020",
                  "welch_1947", "satterthwaite_1946", "xu_2017", "athey_et_al_2021"),
    "stress_test": ("cameron_gelbach_miller_2008", "mackinnon_webb_2017", "durbin_watson_1950",
                    "wooldridge_2010:ch. 10"),
    "rct": ("lin_2013", "mackinnon_white_1985", "imbens_rubin_2015:ch. 5"),
    "matching": ("rosenbaum_rubin_1983", "abadie_imbens_2006", "abadie_imbens_2008", "abadie_imbens_2011",
                 "abadie_imbens_2016", "li_morgan_zaslavsky_2018", "hainmueller_2012", "iacus_king_porro_2012"),
    "iv": ("imbens_angrist_1994", "staiger_stock_1997", "lee_mccrary_moreira_porter_2022",
           "anderson_rubin_1949", "andrews_stock_sun_2019"),
    "rdd": ("hahn_todd_vanderklaauw_2001", "imbens_kalyanaraman_2012", "calonico_cattaneo_titiunik_2014",
            "cattaneo_jansson_ma_2020"),
    "synthetic_control": ("abadie_gardeazabal_2003", "abadie_diamond_hainmueller_2010", "arkhangelsky_et_al_2021",
                          "xu_2017", "athey_et_al_2021", "bai_2009"),
    "dml": ("robinson_1988", "chernozhukov_et_al_2018"),
    "its": ("wagner_et_al_2002", "lopez_bernal_cummins_gasparrini_2017", "newey_west_1987", "newey_west_1994",
            "turner_et_al_2021"),
    "multiple_testing": ("romano_wolf_2005", "romano_wolf_2016", "benjamini_hochberg_1995",
                         "benjamini_yekutieli_2001"),
    "wild_bootstrap": ("cameron_gelbach_miller_2008", "mackinnon_webb_2017", "roodman_et_al_2019"),
    "nash_enumeration": ("avis_et_al_2010",),
    "qre": ("mckelvey_palfrey_1995",),
    "honest_did": ("rambachan_roth_2023", "armstrong_kolesar_2018"),
    "gap_minimisation": ("nikaido_isoda_1955", "von_heusinger_kanzow_2009"),
    "mangasarian_stone": ("mangasarian_stone_1964",),
    "zero_sum_lp": ("von_neumann_morgenstern_1944",),
    "gmm": ("hansen_1982", "hansen_singleton_1982"),
    "stackelberg": ("von_stackelberg_1934", "dixit_1987"),
    "bargaining": ("nash_1950", "rubinstein_1982", "binmore_rubinstein_wolinsky_1986"),
    "demo_study": ("morris_white_crowther_2019", "roth_2022", "cameron_gelbach_miller_2008",
                   "bertrand_duflo_mullainathan_2004"),
    "demo_replication": ("card_krueger_1994",),
    "replication_lalonde": ("lalonde_1986", "dehejia_wahba_1999", "lin_2013", "hainmueller_2012"),
    "replication_prop99": ("abadie_diamond_hainmueller_2010",),
}


# Reference books on causal inference as a whole, shown at the top of the Method Guide.
GENERAL_READINGS: tuple[str, ...] = (
    "imbens_rubin_2015", "angrist_pischke_2009", "angrist_pischke_2015", "morgan_winship_2014", "pearl_2009",
    "cunningham_2021", "huntington_klein_2021", "wooldridge_2010",
)

# Indicative readings of the Method Guide page, per design: its reference books,
# then peer-reviewed journal articles. The page lists books and articles apart.
METHOD_READINGS: dict[str, tuple[str, ...]] = {
    "rct": ("gerber_green_2012", "glennerster_takavarasha_2013", "imbens_rubin_2015", "lin_2013", "bruhn_mckenzie_2009"),
    "rdd": ("cattaneo_idrobo_titiunik_2019", "hahn_todd_vanderklaauw_2001", "imbens_lemieux_2008", "lee_lemieux_2010",
            "calonico_cattaneo_titiunik_2014", "mccrary_2008", "cattaneo_jansson_ma_2020"),
    "did": ("angrist_pischke_2009", "cunningham_2021", "huntington_klein_2021", "bertrand_duflo_mullainathan_2004", "callaway_santanna_2021", "goodman_bacon_2021",
            "dechaisemartin_dhaultfoeuille_2020", "roth_2022", "rambachan_roth_2023",
            "roth_santanna_bilinski_poe_2023"),
    "event_study": ("cunningham_2021", "huntington_klein_2021", "sun_abraham_2021", "freyaldenhoven_hansen_shapiro_2019", "borusyak_jaravel_spiess_2024",
                    "roth_2022"),
    "synthetic_control": ("cunningham_2021", "abadie_gardeazabal_2003", "abadie_diamond_hainmueller_2010",
                          "abadie_diamond_hainmueller_2015", "abadie_2021", "arkhangelsky_et_al_2021",
                          "xu_2017", "athey_et_al_2021"),
    "iv": ("angrist_pischke_2009", "imbens_rubin_2015", "imbens_angrist_1994", "angrist_imbens_rubin_1996", "staiger_stock_1997", "andrews_stock_sun_2019",
           "lee_mccrary_moreira_porter_2022"),
    "its": ("shadish_cook_campbell_2002", "kontopantelis_et_al_2015", "wagner_et_al_2002",
            "lopez_bernal_cummins_gasparrini_2017", "turner_et_al_2021"),
    "matching": ("rosenbaum_2002", "rosenbaum_2010", "imbens_rubin_2015", "rosenbaum_rubin_1983", "abadie_imbens_2006", "abadie_imbens_2016", "imbens_2004", "stuart_2010",
                 "austin_2011"),
    "dml": ("robinson_1988", "belloni_chernozhukov_hansen_2014", "chernozhukov_et_al_2018"),
}

def _split(item: str) -> tuple[str, str]:
    """"persson_tabellini_2000:ch. 3" -> ("persson_tabellini_2000", "ch. 3")."""
    key, _, pinpoint = item.partition(":")
    return key, pinpoint.strip()


def cite(*items: str) -> str:
    """In-text citations joined by "; ". Each item is a key, or a key and a
    pinpoint: cite("downs_1957", "persson_tabellini_2000:ch. 3") gives
    "Downs (1957); Persson & Tabellini (2000, ch. 3)"."""
    out = []
    for item in items:
        key, pinpoint = _split(item)
        text = REFERENCES[key].citation()
        out.append(text[:-1] + f", {pinpoint})" if pinpoint else text)
    return "; ".join(out)


def keys_of(items) -> list[str]:
    """The reference keys of citation items (pinpoints dropped)."""
    return [_split(item)[0] for item in items]


def reference_list(keys) -> list[str]:
    """Full entries for `keys`, without duplicates, sorted by first author and year (APA order)."""
    unique = {k: REFERENCES[k] for k in keys}
    return [r.full() for r in sorted(unique.values(), key=lambda r: (r.surnames()[0].lower().replace("von ", "")
                                                                     .replace("de ", ""), r.year, r.title))]


_BIBTEX_TYPES = {"article": "article", "book": "book", "chapter": "incollection", "unpublished": "unpublished"}


def _bib_escape(text: str) -> str:
    return text.replace("&", r"\&")


def to_bibtex(keys=None) -> str:
    """BibTeX entries for `keys` (all references by default), in key order."""
    out = []
    for key in sorted(keys or REFERENCES):
        r = REFERENCES[key]
        fields = {"author": " and ".join(r.authors), "year": str(r.year), "title": "{" + r.title + "}"}
        if r.kind == "article":
            fields.update(journal=r.venue, volume=r.volume, number=r.issue, pages=r.pages.replace("–", "--"))
        elif r.kind == "book":
            fields["publisher"] = r.venue
        elif r.kind == "chapter":
            fields["booktitle"] = r.venue
        else:
            fields["note"] = r.venue
        if r.doi:
            fields["doi"] = r.doi
        elif r.url:
            fields["url"] = r.url
        body = ",\n".join(f"  {k} = {{{_bib_escape(v)}}}" for k, v in fields.items() if v)
        out.append(f"@{_BIBTEX_TYPES[r.kind]}{{{key},\n{body}\n}}")
    return "\n\n".join(out) + "\n"


BIBTEX_HEADER = "% Generated from causal_lab/utils/references.py; do not edit by hand.\n\n"

if __name__ == "__main__":
    # python utils/references.py > ../docs/references.bib
    import sys
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    print(BIBTEX_HEADER + to_bibtex(), end="")
