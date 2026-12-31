# replications Specification

## Purpose
Shows that the app's estimators compute what published studies computed, on the authors' own data: each published value next to the app's, with its place in the paper and whether the two agree to the printed digits.

## Requirements

### Requirement: Three published studies are recomputed from their data
The system SHALL offer a Replications page with one tab per study:
- Card & Krueger (1994), Table 3, with the Guided Demo's cell-by-cell table;
- Dehejia & Wahba (1999), Table 3: the NSW experiment (185 treated, 260 controls) and the PSID-1 comparison group (2,490 men);
- Abadie, Diamond & Hainmueller (2010): Proposition 99, with the 38-state donor pool.

The data SHALL ship with the app, each folder with a SOURCE.md giving the source, the download date, the terms of use and the published values read on the printed page.

#### Scenario: Opening the page
- **WHEN** the researcher opens the Replications page
- **THEN** three tabs show the studies, in the interface language, without network access

### Requirement: Each row states its agreement honestly
For every published value the system SHALL show where it is printed, the app's value with its default estimator, and one status: same to the printed digits; same only with the paper's own specification (then shown in its own column); different, with a note saying what is known of the reason; compared with a round figure the paper gives in words; or a different estimator. The system SHALL NOT adjust an estimator to agree, and SHALL count the rows of each status.

#### Scenario: The NSW experiment
- **WHEN** the researcher opens the LaLonde tab
- **THEN** the difference in means is 1794.34 against the published 1,794, same to the printed digits, and the standard error 671.00 (HC2) against 633, same with the paper's textbook formula (632.85)

#### Scenario: A value that differs
- **WHEN** the researcher reads the Proposition 99 permutation p-value
- **THEN** the page shows 0.077 against the published 1/39 = 0.026, marked as different, with a note that the placebo donor pool does not explain it and that the fits differ

### Requirement: A replication is not a claim of identification
The page SHALL say that agreement shows the app computes what the authors computed, and that it does not show their designs identify a causal effect.

#### Scenario: Reading the limits
- **WHEN** the researcher reaches the end of the page
- **THEN** a paragraph states what the replications do not show, and a caption gives each dataset's terms of use
