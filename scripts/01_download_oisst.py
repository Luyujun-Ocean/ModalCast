#!/usr/bin/env python3
"""Download NOAA OISST v2.1 daily SST (0.25 deg) for each study area, one file per year.

Source: NOAA CoastWatch ERDDAP dataset `ncdcOisst21Agg_LonPM180`.
Output: data/raw/oisst/<REGION>/<YEAR>.nc (raw ERDDAP response, never modified).
Re-running skips files that already exist and open cleanly.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import requests
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from regions import END_YEAR, REGIONS, START_YEAR  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "oisst"
BASE = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/ncdcOisst21Agg_LonPM180.nc"
HEADERS = {"User-Agent": "Coral-Thermal-Stress-Research/1.0"}


def build_url(year: int, box: tuple[float, float, float, float]) -> str:
    lon0, lon1, lat0, lat1 = box
    q = (
        f"sst[({year}-01-01T12:00:00Z):1:({year}-12-31T12:00:00Z)][(0.0)]"
        f"[({lat0 + 0.125}):1:({lat1 - 0.125})][({lon0 + 0.125}):1:({lon1 - 0.125})]"
    )
    return f"{BASE}?{q}"


def is_valid(path: Path) -> bool:
    try:
        # netCDF4's C library cannot open non-ASCII Windows paths; ERDDAP returns
        # classic CDF files, which the pure-Python scipy backend reads fine.
        # The ERDDAP aggregation has a few missing days (e.g. late 1992); those are
        # filled from NCEI daily files by 01b_fill_gaps.py, so any readable file passes.
        with xr.open_dataset(path, engine="scipy") as ds:
            return ds["sst"].sizes["time"] > 0
    except Exception:
        return False


def download(url: str, dest: Path, retries: int = 5) -> None:
    tmp = dest.with_suffix(".part")
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, headers=HEADERS, stream=True, timeout=600) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            tmp.replace(dest)
            if is_valid(dest):
                return
            raise RuntimeError("downloaded file failed validation")
        except Exception as exc:  # network errors, HTTP 5xx, truncated files
            wait = 30 * attempt
            print(f"  attempt {attempt} failed: {exc}; retry in {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"giving up on {dest}")


def main() -> int:
    failed = []
    for name, box in REGIONS.items():
        (OUT / name).mkdir(parents=True, exist_ok=True)
        for year in range(START_YEAR, END_YEAR + 1):
            dest = OUT / name / f"{year}.nc"
            if dest.exists() and is_valid(dest):
                continue
            print(f"{name} {year} ...", flush=True)
            try:
                download(build_url(year, box), dest)
            except RuntimeError as exc:
                print(f"  FAILED: {exc}", flush=True)
                failed.append((name, year))
            time.sleep(1)  # be polite to the public server
    print(f"done; failed={failed}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
