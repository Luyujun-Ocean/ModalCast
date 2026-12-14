#!/usr/bin/env python3
"""Add the MJO to the daily climate-mode indices.

Source: NOAA PSL real-time OLR MJO index (ROMI, CPC OLR), data/raw/indices/romi.cpcolr.1x.txt
(https://psl.noaa.gov/mjo/mjoindex/romi.cpcolr.1x.txt). ROMI is causal by construction.
We do not use OMI (centred 20-96 day band-pass, uses future data) or BoM RMM (processing
changes on 2014-01-01, i.e. at our validation/test boundary).
ROMI starts on 1991-01-01; earlier days are set to 0 (no MJO activity), which carries no
information from the future. Adds columns ROMI1, ROMI2 to data/processed/climate_indices.csv.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    raw = pd.read_csv(ROOT / "data" / "raw" / "indices" / "romi.cpcolr.1x.txt", sep=r"\s+", header=None,
                      names=["y", "m", "d", "h", "ROMI1", "ROMI2", "amp"])
    raw.index = pd.to_datetime(dict(year=raw.y, month=raw.m, day=raw.d))
    raw = raw[["ROMI1", "ROMI2"]].replace([999, 9999, 1e36], np.nan)
    ci = pd.read_csv(ROOT / "data" / "processed" / "climate_indices.csv", index_col=0, parse_dates=True)
    ci = ci.drop(columns=["ROMI1", "ROMI2"], errors="ignore")
    m = raw.reindex(ci.index)
    missing_after = m.loc["1991-01-01":].isna().any(axis=1).sum()
    m = m.loc["1991-01-01":].interpolate(limit=5).reindex(ci.index).fillna(0.0)
    ci[["ROMI1", "ROMI2"]] = m
    ci.to_csv(ROOT / "data" / "processed" / "climate_indices.csv", float_format="%.4f")
    print(f"ROMI added; missing days after 1991 interpolated: {missing_after}; "
          f"zero-filled before 1991: {(ci.index < '1991-01-01').sum()}")


if __name__ == "__main__":
    main()
