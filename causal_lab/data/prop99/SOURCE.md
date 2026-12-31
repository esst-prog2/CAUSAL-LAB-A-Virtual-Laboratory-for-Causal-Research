# Abadie, Diamond & Hainmueller (2010) — California's Proposition 99

Real-world data used by the Replications page (`utils/replications.py`) and `tests/test_replications.py`.

- **Study.** Alberto Abadie, Alexis Diamond and Jens Hainmueller (2010), "Synthetic Control Methods for Comparative Case Studies: Estimating the Effect of California's Tobacco Control Program", *Journal of the American Statistical Association* 105(490), 493–505.
- **File.** `smoking.dta`, distributed by the authors with their Stata `synth` package on SSC, http://fmwww.bc.edu/repec/bocode/s/smoking.dta, downloaded on 2026-12-31 and copied unchanged. The package states no separate licence for it; it keeps its authors' terms, not the MIT License of the code.
- **Content.** 39 states (California and the paper's 38-state donor pool), 1970–2000: `cigsale` (per capita cigarette sales, packs), `retprice` (retail price, cents), `lnincome` (log per capita personal income), `age15to24` (share of the population aged 15–24), `beer` (per capita beer consumption). The covariates are missing in some years.
- **Design.** Proposition 99 took effect in January 1989; the paper's donor pool excludes the states with other large tobacco programmes or tax rises of 50 cents or more, and the District of Columbia (p. 498–499).
- **Published results** (read on the printed pages on 2026-12-31):
  - Table 1 (p. 499), real California: Ln(GDP per capita) 10.08, percent aged 15–24 17.40, retail price 89.42, beer consumption 24.28, cigarette sales 1988 90.10, 1980 120.20, 1975 127.10;
  - Table 2 (p. 500), weights: Utah 0.334, Nevada 0.234, Montana 0.199, Colorado 0.164, Connecticut 0.069, all other donors 0;
  - "for the entire 1989–2000 period cigarette consumption was reduced by an average of almost 20 packs per capita" (p. 500); for 1997, against the 14 packs of an earlier regression study, "Our estimates increase this figure substantially, to 24 packs per year" (p. 501); "by the year 2000 annual per capita cigarette sales in California were about 26 packs lower" (p. 493–494);
  - pre-1989 MSPE of California "about 3", median among the 38 donor states "about 6" (p. 501), New Hampshire 3437 (p. 502); probability of a post/pre MSPE ratio as large as California's "1/39 = 0.026" (p. 503).
