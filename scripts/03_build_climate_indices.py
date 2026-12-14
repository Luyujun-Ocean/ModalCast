#!/usr/bin/env python3
"""Daily climate-mode indices computed from OISST v2.1 itself.

Box-mean SST anomalies (harmonic daily climatology fitted on TRAIN_YEARS, as for the
regional data), sampled every 4th cell (1 deg) via ERDDAP strides:
  NINO34  5S-5N, 170W-120W            (ENSO)
  IOD_W   10S-10N, 50E-70E            (western pole of the Dipole Mode Index)
  IOD_E   10S-0, 90E-110E             (eastern pole; DMI = IOD_W - IOD_E)
  NTA     5.5N-23.5N, 57.5W-15W       (North Tropical Atlantic)
  ATL3    3S-3N, 20W-0                (Atlantic Nino)
Days missing from the ERDDAP aggregation (up to 33 consecutive days) are computed from
the NCEI daily files on the same 1-deg sub-grid, cached in data/raw/indices/ncei_fill.csv.
Output: data/processed/climate_indices.csv.
"""

from __future__ import annotations

import importlib.util
import io
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from regions import END_YEAR, START_YEAR, TRAIN_YEARS  # noqa: E402

BASE = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/ncdcOisst21Agg_LonPM180.nc"
BOXES = {  # lon_min, lon_max, lat_min, lat_max (cell edges)
    "NINO34": (-170.0, -120.0, -5.0, 5.0),
    "IOD_W": (50.0, 70.0, -10.0, 10.0),
    "IOD_E": (90.0, 110.0, -10.0, 0.0),
    "NTA": (-57.5, -15.0, 5.5, 23.5),
    "ATL3": (-20.0, 0.0, -3.0, 3.0),
}
CACHE = ROOT / "data" / "raw" / "indices"


def fetch_year(box, year):
    lon0, lon1, lat0, lat1 = box
    # first cell centre inside the box, then every 4th cell (1 deg)
    q = (f"sst[({year}-01-01T12:00:00Z):1:({year}-12-31T12:00:00Z)][(0.0)]"
         f"[({lat0 + 0.125}):4:({lat1 - 0.125})][({lon0 + 0.125}):4:({lon1 - 0.125})]")
    for attempt in range(1, 6):
        try:
            r = requests.get(f"{BASE}?{q}", timeout=600)
            r.raise_for_status()
            with xr.open_dataset(io.BytesIO(r.content), engine="scipy") as ds:
                s = ds["sst"].load().isel(zlev=0)
            t = pd.DatetimeIndex(s["time"].values).floor("D")
            return pd.Series(np.nanmean(s.values, axis=(1, 2)), index=t)
        except Exception as exc:
            print(f"  {year} attempt {attempt}: {exc}", flush=True)
            time.sleep(30 * attempt)
    raise RuntimeError(f"failed {box} {year}")


def ncei_fill(days) -> pd.DataFrame:
    """Box means for the given days from NCEI global daily files (same 1-deg sub-grid)."""
    spec = importlib.util.spec_from_file_location("gaps", ROOT / "scripts" / "01b_fill_gaps.py")
    gaps = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gaps)
    rows = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i in range(0, len(days), 16):
            chunk = days[i:i + 16]
            for day, ds in zip(chunk, pool.map(gaps.fetch, chunk)):
                sst = ds["sst"].isel(time=0, zlev=0)
                sst = sst.assign_coords(lon=((sst.lon + 180) % 360) - 180).sortby("lon")
                vals = {}
                for name, (lon0, lon1, lat0, lat1) in BOXES.items():
                    la = np.arange(lat0 + 0.125, lat1 - 0.125 + 1e-6, 1.0)
                    lo = np.arange(lon0 + 0.125, lon1 - 0.125 + 1e-6, 1.0)
                    vals[name] = float(np.nanmean(sst.sel(lat=la, lon=lo, method="nearest").values))
                rows[day] = vals
            print(f"NCEI fill {i + len(chunk)}/{len(days)}", flush=True)
    return pd.DataFrame.from_dict(rows, orient="index")


def main() -> int:
    CACHE.mkdir(parents=True, exist_ok=True)
    full = pd.date_range(f"{START_YEAR}-01-01", f"{END_YEAR}-12-31", freq="D")
    out = pd.DataFrame(index=full)
    series = {}
    for name, box in BOXES.items():
        path = CACHE / f"{name}_boxmean.csv"
        if path.exists():
            s = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
        else:
            parts = []
            for year in range(START_YEAR, END_YEAR + 1):
                parts.append(fetch_year(box, year))
                print(f"{name} {year}", flush=True)
            s = pd.concat(parts)
            s = s[~s.index.duplicated()].sort_index()
            s.rename("sst").to_csv(path)
        series[name] = s

    missing = sorted(set().union(*(full.difference(s.index) for s in series.values())))
    fill_path = CACHE / "ncei_fill.csv"
    fill = pd.read_csv(fill_path, index_col=0, parse_dates=True) if fill_path.exists() else pd.DataFrame()
    todo = [d for d in missing if d not in fill.index]
    if todo:
        fill = pd.concat([fill, ncei_fill(todo)]).sort_index()
        fill.to_csv(fill_path)
    for name, s in series.items():
        n_missing = len(full.difference(s.index))
        s = s.reindex(full).fillna(fill[name].reindex(full))
        assert not s.isna().any(), f"{name}: days still missing after NCEI fill"

        phase = 2 * np.pi * (full.dayofyear.values - 1) / 365.25
        X = np.stack([np.ones_like(phase)] + [f(k * phase) for k in (1, 2, 3) for f in (np.cos, np.sin)], 1)
        train = (full.year >= TRAIN_YEARS[0]) & (full.year <= TRAIN_YEARS[1])
        coef, *_ = np.linalg.lstsq(X[train], s.values[train], rcond=None)
        out[name] = s.values - X @ coef
        print(f"{name}: {n_missing} days from NCEI; anomaly std {out[name].std():.3f}", flush=True)
    out["DMI"] = out["IOD_W"] - out["IOD_E"]
    out.index.name = "date"
    out.to_csv(ROOT / "data" / "processed" / "climate_indices.csv", float_format="%.4f")
    return 0


if __name__ == "__main__":
    sys.exit(main())
