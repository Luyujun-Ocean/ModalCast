#!/usr/bin/env python3
"""Cached NOAA source acquisition, exact area aggregation and training-only EOFs."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import socket
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".vendor"))
import xarray as xr
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "cloud"))
from review_suite import atomic, OUT, REGIONS, now
from regions import REGIONS as BOUNDS
CT_BASE = "https://oceanwatch.pifsc.noaa.gov/erddap/griddap/CRW_sst_v3_1.nc"
OI_BASE = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/ncdcOisst21Agg.nc"
SESSION = requests.Session()
# Compute nodes inherit a login-only localhost proxy. This downloader uses the
# verified direct NOAA route; it does not change the process or account settings.
SESSION.trust_env = os.name == "nt"


def get_nc(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        with xr.open_dataset(dest) as ds:
            assert len(ds.time) > 0
        if not dest.with_suffix(".source.json").exists():
            atomic(dest.with_suffix(".source.json"),dict(url=url,sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
                downloaded_utc=now(),recovered_valid_cache=True))
        return
    if socket.gethostname().startswith(("node", "gpunode", "fatnode")):
        # Compute nodes have no public DNS. A login-node I/O helper consumes
        # file requests; all numerical processing still runs in the CPU job.
        queue = ROOT / "data" / "review_fetch_queue"
        request = queue / (hashlib.sha256(str(dest).encode()).hexdigest() + ".json")
        atomic(request, dict(url=url, destination=str(dest), state="requested", utc=now()))
        deadline=time.monotonic()+7200
        while time.monotonic()<deadline:
            if dest.exists() and dest.with_suffix(".source.json").exists():
                with xr.open_dataset(dest) as ds:assert len(ds.time)>0
                return
            state=json.loads(request.read_text())
            if state.get("state")=="failed":raise RuntimeError(state.get("error"))
            time.sleep(2)
        raise TimeoutError(f"NOAA I/O helper timed out: {dest}")
    for attempt in range(6):
        tmp = dest.with_suffix(".part")
        try:
            with SESSION.get(url, timeout=(30, 600), stream=True) as r:
                r.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in r.iter_content(1024*1024): f.write(chunk)
            with xr.open_dataset(tmp) as ds:
                assert len(ds.time) > 0
            digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
            tmp.replace(dest)
            atomic(dest.with_suffix(".source.json"), dict(url=url, sha256=digest, downloaded_utc=now()))
            return
        except Exception as exc:
            print(f"download retry {attempt+1}/6 {dest.name}: {exc}", flush=True)
            if attempt == 5: raise
            time.sleep(min(30, 3 * (attempt+1)))


def query(base, variable, start, end, bounds, resolution):
    lo0, lo1, la0, la1 = bounds
    if base == CT_BASE:
        # The NOAA CoralTemp latitude runs north to south, longitude 0..360.
        lo0, lo1 = lo0 % 360, lo1 % 360
        text = f"{variable}[({start}T12:00:00Z):1:({end}T12:00:00Z)][({la1-resolution/2:.3f}):1:({la0+resolution/2:.3f})][({lo0+resolution/2:.3f}):1:({lo1-resolution/2:.3f})]"
    else:
        lo0, lo1 = lo0 % 360, lo1 % 360
        text = f"{variable}[({start}T12:00:00Z):1:({end}T12:00:00Z)][(0.0)][({la0+.125}):1:({la1-.125})][({lo0+.125}):1:({lo1-.125})]"
    return base + "?" + quote(text, safe="(),:")


def archive_day(day,bounds,native):
    """Crop an MD5-verified original v3.1 observation; never interpolate a target."""
    import h5py
    path=ROOT/"data/review_raw/coraltemp_gap_global"/(str(day)+".nc")
    deadline=time.monotonic()+7200
    while not (path.exists() and path.with_suffix(".source.json").exists()):
        if time.monotonic()>deadline:raise TimeoutError(f"authentic archive day not ready: {day}")
        time.sleep(2)
    lo0,lo1,la0,la1=bounds
    def string(value):return value.decode() if isinstance(value,bytes) else str(value)
    with h5py.File(path,"r") as f:
        la=np.array(f["lat"] if "lat" in f else f["latitude"])
        lo=np.array(f["lon"] if "lon" in f else f["longitude"]);lo=(lo+180)%360-180
        yy=np.flatnonzero((la>la0)&(la<la1));xx=np.flatnonzero((lo>lo0)&(lo<lo1))
        field=f["analysed_sst"]
        raw=np.array(field[0,yy.min():yy.max()+1,xx.min():xx.max()+1] if field.ndim==3 else
                     field[yy.min():yy.max()+1,xx.min():xx.max()+1])
        fill=field.attrs.get("_FillValue",field.attrs.get("missing_value",-32768))
        value=raw.astype(np.float32)*float(field.attrs.get("scale_factor",1))+float(field.attrs.get("add_offset",0))
        value[raw==fill]=np.nan
        units=string(field.attrs.get("units","")).lower()
        if units in ("kelvin","k"):value-=273.15
        else:assert units in ("degree_c","degrees_c","degree_celsius","degrees_celsius","celsius"),units
        t=f["time"]
        actual=xr.coding.times.decode_cf_datetime(np.asarray(t).reshape(-1),string(t.attrs["units"]),
            string(t.attrs.get("calendar","standard"))).astype("datetime64[D]")
        assert len(actual)==1 and actual[0]==np.datetime64(day,"D"),(day,actual)
    value=value[np.argsort(la[yy])][:,np.argsort(lo[xx])]
    if not native:
        h,w=value.shape;assert h%5==0 and w%5==0
        with np.errstate(invalid="ignore"):
            value=np.nanmean(value.reshape(h//5,5,w//5,5),axis=(1,3))
    return value.astype(np.float32)


def coraltemp(region, native=False):
    from coral.data import harmonic_design
    from coral.heat import mmm
    folder = ROOT / "data" / ("review_native5km" if native else "review_coraltemp")
    dest = folder / f"{region}_025.npz"
    if dest.exists(): return
    bounds = (145., 147., -17., -15.) if native else BOUNDS[region]
    cache = ROOT / "data" / "review_raw" / ("native_GBR" if native else f"coraltemp_{region}")
    parts, dates = [], []
    lat = lon = None
    for year in range(1985, 2026):
        for month in (1, 4, 7, 10):
            start = pd.Timestamp(year=year, month=month, day=1)
            end = start + pd.offsets.QuarterEnd()
            nc = cache / f"{year}_{month:02d}.nc"
            get_nc(query(CT_BASE, "analysed_sst", start.date(), end.date(), bounds, .05), nc)
            with xr.open_dataset(nc, engine="scipy", backend_kwargs={"mmap": False}) as ds:
                da = ds.analysed_sst.load().sortby("latitude")
                if not native:
                    # Average all 25 original 5-km pixels. No stride/downsampling substitute.
                    da = da.coarsen(latitude=5, longitude=5, boundary="exact").mean(skipna=True)
                parts.append(da.values.astype(np.float32))
                dates.append(ds.time.values.astype("datetime64[D]"))
                lat = da.latitude.values.astype(np.float32)
                lon = (((da.longitude.values + 180) % 360) - 180).astype(np.float32)
            print(f"CoralTemp {region} native={native}: {year}-{month:02d}", flush=True)
    sst = np.concatenate(parts); date = np.concatenate(dates)
    expected = pd.date_range("1985-01-01", "2025-12-31").values.astype("datetime64[D]")
    inside=(date>=expected[0])&(date<=expected[-1]);sst=sst[inside];date=date[inside]
    unique,first,counts=np.unique(date,return_index=True,return_counts=True)
    for day in unique[counts>1]:
        ii=np.flatnonzero(date==day)
        assert all(np.allclose(sst[ii[0]],sst[j],atol=1e-6,equal_nan=True) for j in ii[1:]),"unequal duplicate day"
    sst=sst[first];date=unique
    missing=np.setdiff1d(expected,date)
    for day in missing:
        replacement=archive_day(str(day),bounds,native)
        assert replacement.shape==sst.shape[1:]
        sst=np.concatenate([sst,replacement[None]]);date=np.append(date,day)
    order=np.argsort(date);sst=sst[order];date=date[order]
    assert np.array_equal(date, expected), "CoralTemp missing/duplicated dates; do not interpolate targets"
    ocean = np.isfinite(sst).all(0)
    if not native:
        old = np.load(ROOT / "data/processed" / f"{region}_025.npz")
        assert sst.shape[1:] == old["ocean"].shape
        assert np.allclose(lat, old["lat"], atol=.001) and np.allclose(lon, old["lon"], atol=.001)
        ocean &= old["ocean"]
    tr = pd.DatetimeIndex(date).year <= 2012
    design = harmonic_design(pd.DatetimeIndex(date[tr]), 7)
    coef = np.full((7, *ocean.shape), np.nan, np.float32)
    coef[:, ocean] = np.linalg.lstsq(design, sst[tr][:, ocean], rcond=None)[0]
    threshold = mmm(np.where(ocean, sst, 0), pd.DatetimeIndex(date)); threshold[~ocean] = np.nan
    sst[:, ~ocean] = np.nan
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(dest, sst=sst, ocean=ocean, dates=date, lat=lat, lon=lon, clim_coef=coef, mmm=threshold)
    atomic(dest.with_suffix(".source.json"), dict(product="NOAA CoralTemp 3.1", years=[1985, 2025],
        resolution=.05 if native else .25, aggregation="native" if native else "5x5 valid-pixel arithmetic mean",
        bounds=bounds, fitting_years=[1985,2012], missing_dates=0, ocean_cells=int(ocean.sum()),
        archive_supplemented_dates=missing.astype(str).tolist(),duplicates_removed=int(np.sum(counts-1))))


def error_field(region):
    folder = ROOT / "data" / "review_errors"
    dest = folder / f"{region}.npz"
    if dest.exists(): return
    vals, dates = [], []
    for year in range(2015, 2026):
        for month in (1,4,7,10):
            start = pd.Timestamp(year=year,month=month,day=1); end=start+pd.offsets.QuarterEnd()
            nc = ROOT / "data/review_raw" / f"oisst_error_{region}" / f"{year}_{month:02d}.nc"
            get_nc(query(OI_BASE, "err", start.date(), end.date(), BOUNDS[region], .25), nc)
            with xr.open_dataset(nc, engine="scipy", backend_kwargs={"mmap": False}) as ds:
                vals.append(ds.err.load().isel(zlev=0).sortby("latitude").to_numpy().astype(np.float32))
                dates.append(ds.time.values.astype("datetime64[D]"))
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(dest, err=np.concatenate(vals), dates=np.concatenate(dates))


def prefetch():
    queue=ROOT/"data/review_fetch_queue"
    specs=[]
    for region in REGIONS:
        for year in range(1985,2026):
            for month in (1,4,7,10):
                start=pd.Timestamp(year=year,month=month,day=1);end=start+pd.offsets.QuarterEnd()
                dest=ROOT/"data/review_raw"/f"coraltemp_{region}"/f"{year}_{month:02d}.nc"
                specs.append((dest,query(CT_BASE,"analysed_sst",start.date(),end.date(),BOUNDS[region],.05),2))
        for year in range(2015,2026):
            for month in (1,4,7,10):
                start=pd.Timestamp(year=year,month=month,day=1);end=start+pd.offsets.QuarterEnd()
                dest=ROOT/"data/review_raw"/f"oisst_error_{region}"/f"{year}_{month:02d}.nc"
                specs.append((dest,query(OI_BASE,"err",start.date(),end.date(),BOUNDS[region],.25),0))
    for year in range(1985,2026):
        for month in (1,4,7,10):
            start=pd.Timestamp(year=year,month=month,day=1);end=start+pd.offsets.QuarterEnd()
            dest=ROOT/"data/review_raw/native_GBR"/f"{year}_{month:02d}.nc"
            specs.append((dest,query(CT_BASE,"analysed_sst",start.date(),end.date(),(145,147,-17,-15),.05),1))
    for dest,url,priority in specs:
        path=queue/(hashlib.sha256(str(dest).encode()).hexdigest()+".json")
        if not dest.exists() and not path.exists():atomic(path,dict(url=url,destination=str(dest),state="requested",priority=priority,utc=now()))
    print("NOAA prefetch requests",len(specs),flush=True)


def eof():
    import torch
    from coral.data import RegionData
    torch.set_num_threads(4)
    for region in REGIONS:
        dest = ROOT / "data/processed" / f"{region}_eof.npz"
        if dest.exists(): continue
        d = RegionData(region, 84, 84, device="cpu")
        idx = np.flatnonzero((d.dates.year >= 1982) & (d.dates.year <= 2012))[::7]
        x = d.x[idx]; x = x - x.mean(0)
        torch.manual_seed(2026)
        _, s, v = torch.pca_lowrank(x, q=20, niter=4)
        # Each EOF has unit RMS over ocean cells, so scale parameters are comparable across ranks.
        e = v[:, :10].numpy(); e /= np.sqrt(np.mean(e*e, axis=0, keepdims=True))
        np.savez(dest, eof=e, singular_values=s.numpy(), fit_years=[1982,2012],
                 ocean_idx=d.ocean_idx, seed=2026, sample_stride_days=7)
        print("EOF complete", region, e.shape, flush=True)
        del d, x
    atomic(OUT / "eof.json", dict(state="complete", utc=now(), train_years=[1982,2012]))


def bias_break():
    rows = []
    for region in REGIONS:
        a = np.load(ROOT/f"data/processed/{region}_025.npz")
        b = np.load(ROOT/f"data/review_coraltemp/{region}_025.npz")
        common, ai, bi = np.intersect1d(a["dates"].astype("datetime64[D]"),b["dates"], return_indices=True)
        mask = a["ocean"] & b["ocean"]
        delta = a["sst"][ai][:,mask] - b["sst"][bi][:,mask]
        yr = pd.DatetimeIndex(common).year
        annual = {str(y):float(np.mean(delta[yr==y])) for y in np.unique(yr)}
        # Balanced five-year windows reduce seasonal/trend confounding; annual values remain inspectable.
        before = np.mean(delta[(yr>=2011)&(yr<=2015)],0)
        after = np.mean(delta[(yr>=2016)&(yr<=2020)],0)
        rows.append(dict(region=region, annual_bias=annual, mean_shift=float(np.mean(after-before)),
            before_mean=float(before.mean()), after_mean=float(after.mean()),
            cell_shift_quantiles=np.quantile(after-before,[.025,.5,.975]).tolist(),
            caveat="Cross-product diagnostic, not causal attribution: CoralTemp also changes source products."))
    atomic(OUT / "product_break_2016.json", dict(regions=rows, utc=now()))


def main():
    p=argparse.ArgumentParser();p.add_argument("mode", choices=["eof","all","bias","ct","errors","prefetch","native"]);c=p.parse_args()
    if c.mode=="native":
        coraltemp("GBR",native=True)
        atomic(OUT/"native_ready.json",dict(state="complete",utc=now()))
        return
    if c.mode=="prefetch":prefetch();return
    if c.mode=="eof": eof();return
    if c.mode=="bias": bias_break();return
    for region in REGIONS:
        if c.mode in ("all","ct"): coraltemp(region)
        if c.mode in ("all","errors"): error_field(region)
    if c.mode=="errors":atomic(OUT/"errors_ready.json",dict(state="complete",utc=now()))
    if c.mode=="all":
        coraltemp("GBR", native=True); bias_break()
        atomic(OUT / "data_ready.json",dict(state="complete", utc=now()))


if __name__=="__main__":main()
