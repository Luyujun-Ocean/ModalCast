#!/usr/bin/env python3
"""Merge yearly OISST files into one array per region and derive training-period statistics.

Outputs per region (data/processed/<REGION>_025.npz):
  sst        [T, H, W] float32, NaN on land
  ocean      [H, W] bool, cells with valid SST on every day
  dates      [T] datetime64[D]
  lat, lon   cell centres (lat ascending)
  clim_coef  [7, H, W] mean + 3 annual harmonics fitted on TRAIN_YEARS only
  mmm        [H, W] CRW-style Maximum Monthly Mean (1985-2012, inside TRAIN_YEARS)
Also writes data/processed/SCS_1deg_1993_2022.csv in the official PiFormer CSV layout
(date, 480 cells row-major from the southern edge, 'target') for the reproduction run.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from coral.heat import CRW_CLIM_YEARS, mmm  # noqa: E402
from regions import END_YEAR, REGIONS, START_YEAR, TRAIN_YEARS  # noqa: E402

RAW = ROOT / "data" / "raw" / "oisst"
OUT = ROOT / "data" / "processed"
N_HARMONICS = 3


def harmonic_design(dates: pd.DatetimeIndex) -> np.ndarray:
    phase = 2 * np.pi * (dates.dayofyear.values - 1) / 365.25
    cols = [np.ones_like(phase)]
    for k in range(1, N_HARMONICS + 1):
        cols += [np.cos(k * phase), np.sin(k * phase)]
    return np.stack(cols, axis=1)  # [T, 1 + 2K]


def load_region(name: str) -> xr.DataArray:
    parts = []
    for year in range(START_YEAR, END_YEAR + 1):
        with xr.open_dataset(RAW / name / f"{year}.nc", engine="scipy") as ds:
            parts.append(ds["sst"].load().isel(zlev=0))
    for gap in sorted((RAW / name).glob("gap_*.nc")):  # days filled from NCEI (01b_fill_gaps.py)
        with xr.open_dataset(gap, engine="scipy") as ds:
            parts.append(ds["sst"].load().isel(zlev=0))
    da = xr.concat(parts, dim="time").sortby("time").sortby("latitude")
    da["time"] = da["time"].dt.floor("D")
    # When a requested start/end day is missing, ERDDAP snaps to the nearest day, so a
    # neighbouring year's file can repeat a boundary day (identical values); keep one.
    da = da.isel(time=~pd.Index(da["time"].values).duplicated())
    return da


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or list(REGIONS):  # optional subset, e.g. `SCS`
        da = load_region(name)
        sst = da.values.astype(np.float32)
        dates = pd.DatetimeIndex(da["time"].values)
        expected = pd.date_range(f"{START_YEAR}-01-01", f"{END_YEAR}-12-31", freq="D")
        assert dates.equals(expected), f"{name}: missing or duplicated days"

        ocean = ~np.isnan(sst).any(axis=0)
        sst[:, ~ocean] = np.nan

        train = (dates.year >= TRAIN_YEARS[0]) & (dates.year <= TRAIN_YEARS[1])
        assert TRAIN_YEARS[0] <= CRW_CLIM_YEARS[0] and CRW_CLIM_YEARS[1] <= TRAIN_YEARS[1]
        X = harmonic_design(dates[train])
        Y = sst[train][:, ocean]  # [T_train, n_ocean]
        coef_ocean, *_ = np.linalg.lstsq(X, Y, rcond=None)
        clim_coef = np.full((X.shape[1],) + ocean.shape, np.nan, dtype=np.float32)
        clim_coef[:, ocean] = coef_ocean

        mmm_ = mmm(np.where(ocean, sst, 0.0), dates)
        mmm_[~ocean] = np.nan

        np.savez(
            OUT / f"{name}_025.npz",
            sst=sst, ocean=ocean, dates=dates.values.astype("datetime64[D]"),
            lat=da["latitude"].values, lon=da["longitude"].values,
            clim_coef=clim_coef, mmm=mmm_,
        )
        resid = Y - X @ coef_ocean
        print(f"{name}: T={len(dates)} grid={ocean.shape} ocean={ocean.sum()} "
              f"({ocean.mean():.1%}) SST {np.nanmin(sst):.2f}..{np.nanmax(sst):.2f} "
              f"train-anomaly std={resid.std():.3f} MMM {np.nanmin(mmm_):.2f}..{np.nanmax(mmm_):.2f}",
              flush=True)

        if name == "SCS":
            build_piformer_csv(sst, dates)
    return 0


def build_piformer_csv(sst: np.ndarray, dates: pd.DatetimeIndex) -> None:
    """1-deg block means over 1993-2022, land filled with 0 as a constant column."""
    keep = (dates.year >= 1993) & (dates.year <= 2022)
    s = sst[keep]
    T, H, W = s.shape
    with np.errstate(all="ignore"):
        coarse = np.nanmean(s.reshape(T, H // 4, 4, W // 4, 4), axis=(2, 4))
    coarse = np.nan_to_num(coarse, nan=0.0).reshape(T, -1)
    df = pd.DataFrame(coarse, columns=[f"c{i}" for i in range(coarse.shape[1])])
    df.insert(0, "date", dates[keep].strftime("%Y-%m-%d"))
    df["target"] = coarse.mean(axis=1)
    df.to_csv(OUT / "SCS_1deg_1993_2022.csv", index=False, float_format="%.3f")
    print(f"SCS 1-deg CSV: {df.shape} (grid {H // 4}x{W // 4})", flush=True)


if __name__ == "__main__":
    sys.exit(main())
