#!/usr/bin/env python3
"""Fill days missing from the ERDDAP OISST aggregation with NCEI daily files.

Both sources are NOAA OISST v2.1 AVHRR; NCEI distributes one global NetCDF4 file per
day. Each missing day is downloaded once, subset for every region, and written as
data/raw/oisst/<REGION>/gap_<YYYYMMDD>.nc. A log of filled days goes to
data/raw/oisst/gaps_filled.csv.
"""

from __future__ import annotations

import io
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from regions import END_YEAR, REGIONS, START_YEAR  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "oisst"
NCEI = ("https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/"
        "v2.1/access/avhrr/{d:%Y%m}/oisst-avhrr-v02r01.{d:%Y%m%d}.nc")


def missing_days(names) -> dict[pd.Timestamp, list[str]]:
    todo: dict[pd.Timestamp, list[str]] = {}
    for name in names:
        for year in range(START_YEAR, END_YEAR + 1):
            with xr.open_dataset(RAW / name / f"{year}.nc", engine="scipy") as ds:
                have = pd.DatetimeIndex(ds["time"].values).floor("D")
            full = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
            for day in full.difference(have):
                if not (RAW / name / f"gap_{day:%Y%m%d}.nc").exists():
                    todo.setdefault(day, []).append(name)
    return todo


def fetch(day: pd.Timestamp) -> xr.Dataset:
    for attempt in range(1, 6):
        try:
            r = requests.get(NCEI.format(d=day), timeout=300)
            r.raise_for_status()
            # NetCDF4 from a memory buffer avoids the non-ASCII path problem
            return xr.open_dataset(io.BytesIO(r.content), engine="h5netcdf").load()
        except Exception as exc:
            print(f"  {day:%Y-%m-%d} attempt {attempt}: {exc}", flush=True)
            time.sleep(20 * attempt)
    raise RuntimeError(f"cannot fetch {day:%Y-%m-%d}")


def main() -> int:
    names = sys.argv[1:] or list(REGIONS)  # optional subset, e.g. `SCS`
    todo = missing_days(names)
    print(f"{len(todo)} missing days across regions", flush=True)
    days = sorted(todo)
    with ThreadPoolExecutor(max_workers=4) as pool:  # downloads in parallel, writes in order
        for i in range(0, len(days), 16):  # bounded batches keep at most 16 global files in memory
            chunk = days[i:i + 16]
            for day, ds in zip(chunk, pool.map(fetch, chunk)):
                write_day(day, ds, todo[day])
    return 0


def write_day(day: pd.Timestamp, ds: xr.Dataset, regions: list[str]) -> None:
    sst = ds["sst"].isel(zlev=0)
    sst = sst.assign_coords(lon=((sst.lon + 180) % 360) - 180).sortby("lon")
    rows = []
    for name in regions:
        lon0, lon1, lat0, lat1 = REGIONS[name]
        sub = sst.sel(lat=slice(lat0, lat1), lon=slice(lon0, lon1))
        sub = sub.rename(lat="latitude", lon="longitude").expand_dims(zlev=[0.0], axis=1)
        sub = sub.assign_coords(time=[pd.Timestamp(day) + pd.Timedelta(hours=12)])
        sub.to_dataset(name="sst").to_netcdf(RAW / name / f"gap_{day:%Y%m%d}.nc", engine="scipy")
        rows.append((f"{day:%Y-%m-%d}", name, NCEI.format(d=day)))
    log = RAW / "gaps_filled.csv"  # appended per day so an interrupted run keeps its record
    pd.DataFrame(rows, columns=["date", "region", "source_url"]).to_csv(
        log, mode="a", header=not log.exists(), index=False)
    print(f"filled {day:%Y-%m-%d} for {regions}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
