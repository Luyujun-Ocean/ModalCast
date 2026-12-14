#!/usr/bin/env python3
"""CRW-consistent comparison of ModalCast with the NOAA CRW Four-Month Coral Bleaching Outlook (S1 of
cloud/run_eaai_supp.py). CPU only.

Why: eaai_analysis.crw_subset scores CRW's P(BAA >= Alert Level 1) and ModalCast's P(DHW >= 4) against the event
"observed OISST DHW >= 4". CRW's Alert Level 1 is HotSpot >= 1 AND DHW >= 4 (Skirving et al. 2020); on 64 % of
the observed DHW >= 4 reef-cell days of 2016-2025 HotSpot is below 1 (stress decaying after the peak), and CRW
calls those days "no alert" by definition. The event definition therefore penalises CRW. Here every forecast is
scored against the event it actually forecasts, on the same matched (IC week, lead, reef cell) samples:

  dhw4       observed OISST DHW >= 4 (as in the paper); ModalCast p4, CRW P(AL1)               (reference)
  al1_day    observed OISST Alert Level 1 on the target day; ModalCast p_al1
  al1_week   observed OISST Alert Level 1 on any day of the CRW target week; ModalCast p_al1w   (main)
  coraltemp  CRW's own operational truth: CoralTemp CRW_BAA_7D_MAX >= 3 on the last day of the target week
             (majority of the 0.05-degree pixels in the 0.25-degree reef cell); ModalCast p_al1w
             (ModalCast is trained on OISST, so this event favours CRW: the operational-truth check)

Inputs: exports/<region>/rev_ensbaa_<full stem>.npz and rev_ptbaa_<det stem>.npz (three seeds), rev_arbaa_*,
rev_limbaa_* (S1 exports), results/crw/crw_baa.npz (scripts/crw_outlook.py fetch), and for `coraltemp`
results/crw/coraltemp_reef.npz (stage fetch below).

  python scripts/crw_fair.py fetch [--workers 4] [--box 5]   # CoralTemp at the reef cells via ERDDAP (see below)
  python scripts/crw_fair.py score                            # -> results/eaai/analysis/crw_fair.{csv,md}

fetch: NOAA CRW daily global 5-km v3.1 (ERDDAP dataset noaacrwbaa7dDaily, coastwatch.noaa.gov), variable
bleaching_alert_area (7-day maximum), 2016-01-01..2026-03-31, one request per reef cell (516 cells) for the box x box pixels centred on
the 0.25-degree cell. Transfer about 0.05 GB with --box 5 (int8, 3,744 days x 25 pixels x 516 cells); nothing is
downloaded unless this stage is run. Check the BAA coding on first use (v3.1: 0 no stress, 1 watch, 2 warning,
3 Alert Level 1, 4 Alert Level 2, 5-7 Alert Levels 3-5 since 2023; >= 3 is "Alert Level 1 or higher").
"""

from __future__ import annotations

import argparse
import io
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eaai_analysis as A  # noqa: E402

CRW = ROOT / "results" / "crw"
# NOAA CoastWatch ERDDAP, CRW v3.1 BAA 7-day maximum composite (0 no stress .. 4 Alert Level 2, fill 251). The
# coastwatch.pfeg NOAA_DHW copy redirects to a server that refuses TLS from some networks; long time ranges time
# out (502), so only the last day of every CRW outlook week is requested (stride 7; all weeks end on one weekday).
ERDDAP = "https://coastwatch.noaa.gov/erddap/griddap/noaacrwbaa7dDaily.nc"
VAR = "bleaching_alert_area"
T0, T1 = "2016-01-01", "2026-03-31"
FULL = "eaai_itransformer_L84_S84_anom_crps_seed*_smd16_lr0.001_wd0_doNone_dm256"
DET = "eaai_itransformer_L84_S84_anom_stress_seed*_lr0.001_wd0_doNone_dm256"
EVENTS = ("dhw4", "al1_day", "al1_week", "coraltemp")
PROB = {"dhw4": "p4", "al1_day": "p_al1", "al1_week": "p_al1w", "coraltemp": "p_al1w"}
OBS = {"dhw4": "dhw_obs", "al1_day": "al1_obs", "al1_week": "al1w_obs"}


# ------------------------------------------------------------------ fetch (CoralTemp truth)
def _get(url, tries=6):
    """curl (urllib's TLS handshake with coastwatch.noaa.gov fails on some Windows builds); retries on 5xx."""
    import subprocess
    for t in range(tries):
        r = subprocess.run(["curl", "-s", "-f", "--max-time", "300", url], capture_output=True)
        if r.returncode == 0 and r.stdout[:3] in (b"CDF", b"\x89HD"):
            return r.stdout
        time.sleep(5 + 10 * t)
    raise RuntimeError(url)


def fetch(workers, box):
    import xarray as xr
    zc = np.load(CRW / "crw_baa.npz", allow_pickle=True)
    lat, lon = zc["lat"].astype(float), zc["lon"].astype(float)
    lon = ((lon + 180) % 360) - 180
    h = 0.025 * (box - 1)
    week_end = zc["week1"].astype("datetime64[D]") + 6
    assert len(np.unique((week_end - week_end[0]).astype(int) % 7)) == 1
    first = week_end[0] + 7 * int(np.ceil((np.datetime64(T0) - week_end[0]).astype(int) / 7))

    cache = CRW / "coraltemp_cells"                                              # one file per cell: resumable
    cache.mkdir(parents=True, exist_ok=True)

    def one(k):
        f = cache / f"{k:04d}.npz"
        if f.exists():
            z = np.load(f)
            return k, z["dates"], z["share"]
        la0, la1, lo0, lo1 = lat[k] + h, lat[k] - h, lon[k] - h, lon[k] + h      # latitude is descending
        url = (f"{ERDDAP}?{VAR}%5B({first}T12:00:00Z):7:({T1}T12:00:00Z)%5D"
               f"%5B({la0:.3f}):1:({la1:.3f})%5D%5B({lo0:.3f}):1:({lo1:.3f})%5D")
        try:
            blob = _get(url)
        except RuntimeError:
            print(f"cell {k} failed after retries; missing", flush=True)
            return k, None, None
        with xr.open_dataset(io.BytesIO(blob), engine="scipy", mask_and_scale=False) as ds:
            v = ds[VAR].values.astype(np.float32)                                # [T, y, x]
            dates = ds["time"].values.astype("datetime64[D]")
        valid = (v >= 0) & (v <= 4)                                              # 251 = fill (land / missing)
        share = np.where(valid, v >= 3, False).sum((1, 2)) / np.maximum(valid.sum((1, 2)), 1)
        share[valid.sum((1, 2)) == 0] = np.nan
        np.savez(f, dates=dates, share=share.astype(np.float32))
        return k, dates, share.astype(np.float32)

    out, dates = {}, None
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        for i, (k, dt, s) in enumerate(ex.map(one, range(len(lat)))):
            dates = dt if dates is None and dt is not None else dates
            out[k] = s
            if i % 50 == 0:
                print(f"{i + 1}/{len(lat)} cells, {time.time() - t0:.0f}s", flush=True)
    nan = np.full(len(dates), np.nan, np.float32)
    share = np.stack([nan if out[k] is None else out[k] for k in range(len(lat))], 1)   # [T, C]
    np.savez_compressed(CRW / "coraltemp_reef.npz", dates=dates, al1_share=share, lat=zc["lat"], lon=zc["lon"],
                        region=zc["region"], box=box)
    print("saved", CRW / "coraltemp_reef.npz", share.shape, f"missing {np.isnan(share).mean():.3f}", flush=True)


# ------------------------------------------------------------------ score
def matched(names):
    """Matched samples per lead: event arrays per definition, CRW P, and per-seed probabilities of each model."""
    import crw_outlook as CW
    zc = np.load(CRW / "crw_baa.npz", allow_pickle=True)
    ics, week1 = zc["ic_dates"].astype("datetime64[D]"), zc["week1"].astype("datetime64[D]")
    P = CW.p_alert1(zc["baa"])
    ic_end = ics + np.timedelta64(6, "D")
    off = (week1 - ic_end).astype(int)
    A.say(f"CRW week1 - IC-week end (days): {dict(zip(*np.unique(off, return_counts=True)))}")
    ct = np.load(CRW / "coraltemp_reef.npz", allow_pickle=True) if (CRW / "coraltemp_reef.npz").exists() else None
    if ct is None:
        A.say("coraltemp_reef.npz missing: the CoralTemp event is skipped (run `crw_fair.py fetch`)")
    ctpos = {d: i for i, d in enumerate(ct["dates"].astype("datetime64[D]").tolist())} if ct is not None else {}
    res = {L: {"crw": {e: [] for e in EVENTS}, **{f"ev_{e}": [] for e in EVENTS}, **{n: {e: [] for e in EVENTS} for n in names}}
           for L in A.LEADS}
    for reg in A.REGIONS:
        files = {n: sorted((ROOT / "exports" / reg).glob(g)) for n, g in names.items()}
        for n, fl in files.items():
            if not fl:
                raise FileNotFoundError(f"{reg}: {names[n]}")
        z0 = np.load(files["full"][0])
        dates = z0["issue_dates"].astype("datetime64[D]")
        dpos = {d: i for i, d in enumerate(dates.tolist())}
        key = lambda la, lo: (round(float(la), 3), round(float(lo), 3))
        cpos = {key(la, lo): j for j, (la, lo) in enumerate(zip(zc["lat"], zc["lon"])) if zc["region"][j] == reg}
        cols = np.array([cpos.get(key(la, lo), -1) for la, lo in zip(z0["reef_lat"], z0["reef_lon"])])
        okc = cols >= 0
        prob = {n: {k: [np.load(f)[k] for f in fl] for k in set(PROB.values())} for n, fl in files.items()}
        obs = {e: z0[k] for e, k in OBS.items()}
        for li, L in enumerate(A.LEADS):
            for i in range(len(ics)):
                issue = ic_end[i].tolist()
                if issue not in dpos:
                    continue
                target = ic_end[i] + np.timedelta64(L, "D")
                wk = int((target - week1[i]).astype(int) // 7)
                if not 0 <= wk < 20:
                    continue
                pc = np.full(len(cols), np.nan, np.float32)
                pc[okc] = P[i, wk, cols[okc]]
                t = dpos[issue]
                ev = {"dhw4": obs["dhw4"][t, li] >= 4, "al1_day": obs["al1_day"][t, li] >= 0.5,
                      "al1_week": obs["al1_week"][t, li] >= 0.5}
                ok = np.isfinite(pc) & np.isfinite(obs["dhw4"][t, li])
                week_end = (week1[i] + np.timedelta64(7 * wk + 6, "D")).tolist()
                if ct is not None and week_end in ctpos:
                    s = np.full(len(cols), np.nan, np.float32)
                    s[okc] = ct["al1_share"][ctpos[week_end], cols[okc]]
                    ev["coraltemp"] = s >= 0.5
                    ok_ct = ok & np.isfinite(s)
                else:
                    ev["coraltemp"], ok_ct = np.zeros(len(cols), bool), np.zeros(len(cols), bool)
                if not ok.any():
                    continue
                # all matched samples; the CoralTemp event only where CoralTemp has a valid value
                r = res[L]
                for e in EVENTS:
                    sel = ok_ct if e == "coraltemp" else ok
                    r["crw"][e].append(pc[sel])
                    r[f"ev_{e}"].append(ev[e][sel])
                    for n in names:
                        r[n][e].append(np.stack([p[t, li][sel] for p in prob[n][PROB[e]]]))
        A.say(f"  {reg}: {okc.sum()}/{len(cols)} reef cells matched to CRW")
    for L in A.LEADS:
        r = res[L]
        for e in EVENTS:
            r["crw"][e] = np.concatenate(r["crw"][e])
            r[f"ev_{e}"] = np.concatenate(r[f"ev_{e}"])
            for n in names:
                r[n][e] = np.concatenate(r[n][e], 1)
    return res, ct is not None


def score():
    names = {"full": f"rev_ensbaa_{FULL}.npz", "det": f"rev_ptbaa_{DET}.npz",
             "ar_persist": "rev_arbaa_dampedpersist_S84.npz", "lim": "rev_limbaa_S84.npz"}
    A.say("# CRW-consistent comparison with the NOAA CRW Four-Month Outlook (S1)\n")
    res, have_ct = matched(names)
    rows = []
    A.say("\n| event | lead | n | events | max REV ModalCast | point | AR | LIM | CRW | cost/loss ModalCast > CRW |"
          "\n|---|---|---|---|---|---|---|---|---|---|")
    for e in EVENTS:
        if e == "coraltemp" and not have_ct:
            continue
        for L in A.LEADS:
            r = res[L]
            ev = r[f"ev_{e}"]
            curves = {n: A.rev_probs(r[n][e], ev) for n in names}
            curves["crw"] = A.rev_probs(r["crw"][e][None], ev)
            for n, c in curves.items():
                for a, x in zip(A.ALPHA, c):
                    rows.append(dict(event=e, lead=L, model=n, alpha=a, rev=x, n=len(ev), events=int(ev.sum())))
            m = lambda n: np.nanmax(curves[n])
            A.say(f"| {e} | {L} | {len(ev)} | {int(ev.sum())} | {m('full'):.3f} | {m('det'):.3f} | "
                  f"{m('ar_persist'):.3f} | {m('lim'):.3f} | {m('crw'):.3f} | "
                  f"{np.mean(curves['full'] > curves['crw']):.2f} |")
    A.OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(A.OUT / "crw_fair.csv", index=False)
    A.say("\nReproduction check: dhw4 rows use the re-exported models; the paper (rev_crw.csv) reported max REV "
          "ModalCast 0.904 / 0.784 / 0.677 and CRW 0.554 / 0.571 / 0.552 at 28 / 56 / 84 d on all matched samples "
          "(the coraltemp rows use the subset of reef cells and weeks with a valid CoralTemp value).")
    (A.OUT / "crw_fair.md").write_text("\n".join(A.REPORT) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["fetch", "score"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--box", type=int, default=5)
    c = ap.parse_args()
    fetch(c.workers, c.box) if c.stage == "fetch" else score()
