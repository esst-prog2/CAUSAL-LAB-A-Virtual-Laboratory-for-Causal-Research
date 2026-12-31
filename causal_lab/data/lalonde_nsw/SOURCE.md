# LaLonde (1986) / Dehejia & Wahba (1999) — National Supported Work data

Real-world data used by the Replications page (`utils/replications.py`) and `tests/test_replications.py`.

- **Studies.** Robert J. LaLonde (1986), "Evaluating the Econometric Evaluations of Training Programs with Experimental Data", *American Economic Review* 76(4), 604–620; Rajeev H. Dehejia and Sadek Wahba (1999), "Causal Effects in Nonexperimental Studies: Reevaluating the Evaluation of Training Programs", *Journal of the American Statistical Association* 94(448), 1053–1062.
- **Files.** Rajeev Dehejia's data page, https://users.nber.org/~rdehejia/nswdata2.html, downloaded on 2026-12-31 and copied unchanged:
  - `nsw_dw.dta`: the NSW male sample with 1974 earnings used by Dehejia & Wahba, 445 men (185 treated, 260 controls);
  - `psid_controls.dta`: the PSID-1 comparison group, 2,490 men (`treat = 0`).
- **Terms of use.** The data page says: "These data are distributed for attributable non-commercial use (CC by NC)" and asks users to cite Dehejia & Wahba (1999), Dehejia & Wahba (2002) and LaLonde (1986). These terms, not the MIT License of the code, apply to these two files.
- **Variables.** `treat`, `age`, `education`, `black`, `hispanic`, `married`, `nodegree`, `re74`, `re75`, `re78` (earnings in 1974, 1975 and 1978, in dollars).
- **Published results** (Dehejia & Wahba 1999, Table 3, p. 1059, read on the printed page on 2026-12-31):
  - NSW, column (1) unadjusted: **1,794 (633)**; column (2) adjusted by least squares on age, age², education, no degree, black, Hispanic, RE74, RE75 (note a): **1,672 (638)**;
  - PSID-1, column (1): **−15,205 (1,154)**; column (2): 731 (886); column (4) stratification on the propensity score: 1,608 (1,571); column (7) matching on the score: **1,691 (2,209)**.
