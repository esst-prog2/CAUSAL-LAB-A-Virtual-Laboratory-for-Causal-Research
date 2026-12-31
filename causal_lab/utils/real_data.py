"""
Real-world datasets shipped with CAUSAL LAB.

`load_card_krueger()` reads Card & Krueger's (1994) public New Jersey /
Pennsylvania fast-food file (data/card_krueger_1994/public.dat, see
SOURCE.md there) and returns it in the app's panel format:

    unit          store number: the row of the store in public.dat (1-410).
                  SHEET is not a unique key (two different stores share
                  sheet 407), so it is kept as the `sheet` column only.
    period        0 = wave 1 (Feb-Mar 1992), 1 = wave 2 (Nov-Dec 1992)
    treated_unit  1 for New Jersey stores (STATE = 1), 0 for Pennsylvania
    D             treated_unit * period
    Y             full-time-equivalent employment, as in the authors'
                  check.sas: EMPPT*.5 + EMPFT + NMGRS

Rows whose employment is missing in a wave are dropped, so the panel is
unbalanced exactly where the survey is.

`load_nsw()` and `load_nsw_psid()` read Dehejia & Wahba's (1999) National
Supported Work files (data/lalonde_nsw), and `load_prop99()` Abadie,
Diamond & Hainmueller's (2010) state panel (data/prop99); see SOURCE.md in
each folder for the source and terms of use. The files are read as stored.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CARD_KRUEGER_DIR = DATA_DIR / "card_krueger_1994"
NSW_DIR = DATA_DIR / "lalonde_nsw"
PROP99_DIR = DATA_DIR / "prop99"

# (name, first column, last column) from the codebook, 1-based inclusive.
_COLUMNS = [
    ("SHEET", 1, 3), ("CHAIN", 5, 5), ("STATE", 9, 9),
    ("EMPFT", 26, 30), ("EMPPT", 32, 36), ("NMGRS", 38, 42),
    ("STATUS2", 110, 110),
    ("EMPFT2", 122, 126), ("EMPPT2", 128, 132), ("NMGRS2", 134, 138),
]


def read_card_krueger_raw(path: Path | None = None) -> pd.DataFrame:
    """The raw store-level file (one row per store, both waves)."""
    path = path or CARD_KRUEGER_DIR / "public.dat"
    return pd.read_fwf(path, colspecs=[(a - 1, b) for _, a, b in _COLUMNS],
                       names=[n for n, _, _ in _COLUMNS], na_values=["."])


def load_card_krueger(path: Path | None = None) -> pd.DataFrame:
    """Card & Krueger data as a long (store, wave) panel for the app."""
    raw = read_card_krueger_raw(path)
    waves = []
    for period, suffix in ((0, ""), (1, "2")):
        fte = raw[f"EMPPT{suffix}"] * 0.5 + raw[f"EMPFT{suffix}"] + raw[f"NMGRS{suffix}"]
        waves.append(pd.DataFrame({
            "unit": raw.index + 1, "sheet": raw["SHEET"].astype(int), "period": period,
            "treated_unit": raw["STATE"].astype(int), "D": raw["STATE"].astype(int) * period,
            "Y": fte, "chain": raw["CHAIN"].astype(int),
        }))
    panel = pd.concat(waves, ignore_index=True).dropna(subset=["Y"])
    return panel.sort_values(["unit", "period"]).reset_index(drop=True)


def load_nsw() -> pd.DataFrame:
    """The NSW experiment, male sample with 1974 earnings: 185 treated, 260 controls."""
    df = pd.read_stata(NSW_DIR / "nsw_dw.dta")
    return df.astype({"treat": int}).reset_index(drop=True)


def load_nsw_psid() -> pd.DataFrame:
    """The 185 NSW treated men with the 2,490 PSID-1 men as the comparison group."""
    nsw = load_nsw()
    psid = pd.read_stata(NSW_DIR / "psid_controls.dta").astype({"treat": int})
    return pd.concat([nsw[nsw["treat"] == 1], psid], ignore_index=True)


def load_prop99() -> pd.DataFrame:
    """Per capita cigarette sales and predictors, 39 states, 1970-2000."""
    df = pd.read_stata(PROP99_DIR / "smoking.dta")  # state names are value labels
    return df.astype({"year": int, "state": str}).reset_index(drop=True)
