#!/usr/bin/env python3
"""NOAA Coral Reef Watch Four-Month Coral Bleaching Outlook (CFSv2, v5) at the reef cells, and its comparison with
CRformer against the Reef Check bleaching surveys.

Stage `fetch`: for every weekly initial-condition (IC) week from 2015-09 to 2025-12, download the ten
probability-level files (10%, 20%, ..., 100% of ensemble members), read the weekly Bleaching Alert Area (BAA)
for weeks 1-20 in memory, keep the 0.5-degree cell containing each reef cell of the four regions and store
results/crw/crw_baa.npz  (ic_dates [I], baa [I, 10, 20, C] int8 (-1 = missing), cell lat/lon/region).
P(Alert Level 1 or higher) = largest member share whose BAA >= 3 (0 if none), in steps of 0.1.

Stage `auc`: surveys of the test period matched as in analyze_exports.reefcheck (nearest reef cell within 0.5 deg).
CRW: the IC week whose lead (survey day minus the last day of the IC week) is within +-3 days of 28/56/84 days; the
target week containing the survey day. CRformer: P(DHW >= 4) issued lead +-3 days before the survey (seeds averaged).
Paired site-block bootstrap (2000 replicates) on the surveys with both scores.
Writes results/tables/crw_auc.csv.

  python scripts/crw_outlook.py fetch [--workers 8]
  python scripts/crw_outlook.py auc
"""
from __future__ import annotations

import argparse
import glob
import io
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://www.star.nesdis.noaa.gov/pub/socd/mecb/crw/data/outlook/v5/nc/v1/outlook"
EXP = ROOT / "cloud_results" / "full" / "extracted" / "exports"
OUT = ROOT / "results" / "crw"
REG = ["SCS", "CT", "GBR", "CAR"]
PCTS = list(range(10, 101, 10))
LEADS = [28, 56, 84]
CRF = "final_reefformer_L84_S84_anom_crps_seed*_ens8_lr*.npz"


def reef_cells():
    lat, lon, reg = [], [], []
    for r in REG:
        f = [p for p in sorted(glob.glob(str(EXP / r / CRF))) if "_margin" not in p][0]
        z = np.load(f)
        lat += list(z["reef_lat"]); lon += list(z["reef_lon"]); reg += [r] * len(z["reef_lat"])
    return np.array(lat), np.array(lon), np.array(reg)


def get(url, tries=4):
    for t in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except Exception:
            time.sleep(2 + 3 * t)
    raise RuntimeError(url)


def list_files(year):
    html = get(f"{BASE}/{year}/").decode("utf-8", "ignore")
    return sorted(set(re.findall(r'cfsv2_outlook-(\d{3})perc_4mon-and-wkly_v5_icwk(\d{8})_for_(\d{8})to(\d{8})\.nc', html)))


def read_baa(blob, ii, jj):
    with h5py.File(io.BytesIO(blob), "r") as f:
        out = np.full((20, len(ii)), -1, dtype=np.int8)
        for k in range(20):
            v = f[f"CRW_BAA_Week_{k + 1:02d}"]
            arr = v[0] if v.ndim == 3 else v[...]
            vals = arr[ii, jj].astype(np.float64)
            fill = v.attrs.get("_FillValue", None)
            bad = ~np.isfinite(vals) | (vals < 0) | (vals > 4)
            if fill is not None:
                bad |= vals == float(np.ravel(fill)[0])
            out[k] = np.where(bad, -1, vals).astype(np.int8)
    return out


def water_cells(lat, lon, flag):
    """0.5-degree cell containing each reef cell; if it is not valid water, the nearest water cell among the 8 neighbours."""
    ii = np.floor((90.0 - lat) / 0.5).astype(int)
    jj = np.floor((lon % 360.0) / 0.5).astype(int)
    moved = 0
    for n in range(len(lat)):
        if flag[ii[n], jj[n]] == 0:
            continue
        best = None
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                a, b = ii[n] + di, (jj[n] + dj) % 720
                if flag[a, b] == 0:
                    clat, clon = 89.75 - 0.5 * a, 0.25 + 0.5 * b
                    dist = (clat - lat[n]) ** 2 + (((clon - lon[n] % 360 + 180) % 360) - 180) ** 2
                    if best is None or dist < best[0]:
                        best = (dist, a, b)
        if best is not None:
            ii[n], jj[n] = best[1], best[2]
            moved += 1
    return ii, jj, moved


def fetch(workers):
    lat, lon, reg = reef_cells()
    jobs = []
    for y in range(2015, 2026):
        for pct, ic, a, b in list_files(y):
            icd = pd.Timestamp(ic)
            if pd.Timestamp("2015-09-01") <= icd <= pd.Timestamp("2025-12-31"):
                jobs.append((icd, int(pct), f"{BASE}/{y}/cfsv2_outlook-{pct}perc_4mon-and-wkly_v5_icwk{ic}_for_{a}to{b}.nc", a))
    ics = sorted({j[0] for j in jobs})
    week1 = {j[0]: pd.Timestamp(j[3]) for j in jobs}
    with h5py.File(io.BytesIO(get(jobs[0][2])), "r") as f:
        flag = f["surface_flag"][...]
    ii, jj, moved = water_cells(lat, lon, flag)
    print(f"{len(jobs)} files, {len(ics)} IC weeks, {len(lat)} reef cells ({moved} moved to the nearest water cell)",
          flush=True)
    baa = np.full((len(ics), len(PCTS), 20, len(lat)), -1, dtype=np.int8)
    pos = {d: i for i, d in enumerate(ics)}
    t0, done = time.time(), 0
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(get, url): (icd, pct) for icd, pct, url, _ in jobs}
        for fu in as_completed(futs):
            icd, pct = futs[fu]
            baa[pos[icd], PCTS.index(pct)] = read_baa(fu.result(), ii, jj)
            done += 1
            if done % 200 == 0:
                print(f"{done}/{len(jobs)} files, {time.time() - t0:.0f}s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "crw_baa.npz", ic_dates=np.array(ics, dtype="datetime64[D]"),
                        week1=np.array([week1[d] for d in ics], dtype="datetime64[D]"), baa=baa,
                        lat=lat, lon=lon, region=reg)
    print("saved", OUT / "crw_baa.npz", f"{time.time() - t0:.0f}s; missing share {np.mean(baa < 0):.3f}", flush=True)


def p_alert1(baa):
    """[..., 10, ...] BAA by member share -> P(BAA >= 3); NaN where every level is missing."""
    hit = baa >= 3
    p = np.zeros(baa.shape[:1] + baa.shape[2:], dtype=np.float32)
    for k, pc in enumerate(PCTS):
        p = np.where(hit[:, k], pc / 100.0, p)
    p[(baa < 0).all(1)] = np.nan
    return p


def site_boot(y, a, b, sites, n=2000, seed=1):
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(sites)
    diffs, aa, bb = [], [], []
    for _ in range(n):
        w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[codes].astype(float)
        if w.sum() == 0 or len(np.unique(y[w > 0])) < 2:
            continue
        x1, x2 = roc_auc_score(y, a, sample_weight=w), roc_auc_score(y, b, sample_weight=w)
        diffs.append(x1 - x2); aa.append(x1); bb.append(x2)
    d = np.array(diffs)
    q = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    return np.percentile(d, 2.5), np.percentile(d, 97.5), len(d), q(aa), q(bb)


def auc():
    sys.path.insert(0, str(ROOT / "scripts"))
    import auc_bootstrap as AB
    z = np.load(OUT / "crw_baa.npz", allow_pickle=True)
    ics, week1 = z["ic_dates"].astype("datetime64[D]"), z["week1"].astype("datetime64[D]")
    P = p_alert1(z["baa"])                                                  # [I, 20, C]
    surveys = AB.load_surveys(0)
    rows = []
    for r in REG:
        cols = np.flatnonzero(z["region"] == r)
        fs = [p for p in sorted(glob.glob(str(EXP / r / CRF))) if "_margin" not in p]
        zs = [np.load(f) for f in fs]
        lat, lon = zs[0]["reef_lat"], zs[0]["reef_lon"]
        s = AB.region_surveys(surveys, lat, lon)
        for lead in LEADS:
            li = list(zs[0]["leads"]).index(lead)
            y, a_cr, b_crw, site = [], [], [], []
            for _, q in s.iterrows():
                sd = np.datetime64(q.date, "D")
                # CRformer
                issue = sd - np.timedelta64(lead, "D")
                v = []
                for zz in zs:
                    dates = zz["issue_dates"].astype("datetime64[D]")
                    k = np.searchsorted(dates, issue)
                    if k < len(dates) and abs((dates[k] - issue).astype(int)) <= 3:
                        v.append(zz["p4"][k, li, q.cell])
                if not v:
                    continue
                # CRW: IC week with lead within +-3 d, then the target week containing the survey day
                lead_crw = (sd - (ics + np.timedelta64(6, "D"))).astype(int)
                m = np.flatnonzero(np.abs(lead_crw - lead) <= 3)
                if len(m) == 0:
                    continue
                i = m[0]
                wk = int((sd - week1[i]).astype(int) // 7)
                if not 0 <= wk < 20:
                    continue
                pc = P[i, wk, cols[q.cell]]
                if not np.isfinite(pc):
                    continue
                y.append(int(q.label)); a_cr.append(float(np.mean(v))); b_crw.append(float(pc)); site.append(q.site)
            y, a_cr, b_crw, site = map(np.array, (y, a_cr, b_crw, site))
            if len(y) < 20 or y.min() == y.max():
                continue
            lo, hi, nb, ci_cr, ci_crw = site_boot(y, a_cr, b_crw, site)
            rows.append(dict(region=r, lead=lead, n=len(y), n_bleached=int(y.sum()), n_sites=len(np.unique(site)),
                             auc_crformer=roc_auc_score(y, a_cr), auc_crw=roc_auc_score(y, b_crw),
                             crformer_lo=ci_cr[0], crformer_hi=ci_cr[1], crw_lo=ci_crw[0], crw_hi=ci_crw[1],
                             diff=roc_auc_score(y, a_cr) - roc_auc_score(y, b_crw), ci_lo=lo, ci_hi=hi, n_boot=nb,
                             crw_share_nonzero=float(np.mean(b_crw > 0))))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "results" / "tables" / "crw_auc.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["fetch", "auc"])
    ap.add_argument("--workers", type=int, default=8)
    c = ap.parse_args()
    fetch(c.workers) if c.stage == "fetch" else auc()
