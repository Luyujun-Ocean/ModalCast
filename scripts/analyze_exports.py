#!/usr/bin/env python3
"""Sample-level analyses from exports/<region>/*.npz (written on the cloud by export_preds.py).

  python scripts/analyze_exports.py                 # all regions found under exports/
  python scripts/analyze_exports.py --regions SCS --exports exports

Outputs (results/tables, figures):
  sig_bootstrap.md/.csv   year-block bootstrap of reef-cell DHW RMSE: Ours minus each competitor
                          (common issue dates only; seeds averaged at the error level)
  reefcheck_auc.md/.csv   ROC AUC of each forecast for observed bleaching in Reef Check surveys
                          (forecast issued `lead` days before the survey, nearest reef cell)
  fig_reliability.png     reliability of P(DHW >= 4) at each lead, per region
  fig_tau_<region>.png    effective modal timescale per ocean cell
  fig_case_<region>_<date>.png  observed vs forecast DHW and alert probability (case studies)
Requires selection.json (stage `select` of analyze_final.py) because these are test-set results.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from coral.plotstyle import apply, save
except ImportError:
    plt = None
    apply = save = None
TABLES, FIGS = ROOT / "results" / "tables", ROOT / "figures"
REEF_CSV = ROOT / "data" / "external" / "global_bleaching_events_v1_main.csv"
TEST_YEARS = (2016, 2025)
N_BOOT = 20000


def role(stem: str, main: str) -> str | None:
    """Map an export file to a competitor name (None = not used)."""
    if stem.startswith("arnoise_"):  # AR-noise members from scripts/arnoise_export_cpu.py; scored in auc_bootstrap.py
        return None
    if stem.startswith("ref_"):
        return {"persistence": "Persistence", "dampedpersist": "Damped persistence",
                "climatology": "Climatology"}[stem.split("_")[1]]
    if "reefformer" in stem:
        if "_ens" not in stem:
            return "Ours (deterministic)"
        want_margin = main != "NO_MARGIN"
        return "Ours" if ("_margin_" in stem) == want_margin else None
    if "dlinear" in stem:
        return "DLinear + our decoder" if "_crps_" in stem else "DLinear (our objective)"
    if "piformer" in stem:
        return "PiFormer (standard)"
    return None


def load_region(region: str, exports: Path, main: str):
    """{name: [npz per seed]} for one region."""
    out = {}
    for f in sorted((exports / region).glob("*.npz")):
        name = role(f.stem, main)
        if name:
            out.setdefault(name, []).append(dict(np.load(f, allow_pickle=False)))
    return out


def common(runs: dict):
    """Issue dates shared by every forecast (84-day and shorter-horizon runs differ at the end)."""
    sets = [set(z["issue_dates"].astype("datetime64[D]").tolist()) for zs in runs.values() for z in zs]
    return np.array(sorted(set.intersection(*sets)), dtype="datetime64[D]")


def sq_err(zs, dates, li):
    """Seed-averaged squared DHW error on reef cells at lead index li -> [dates, reefs]."""
    errs = []
    for z in zs:
        pos = {d: i for i, d in enumerate(z["issue_dates"].astype("datetime64[D]").tolist())}
        idx = np.array([pos[d] for d in dates.tolist()])
        errs.append((z["dhw_fc"][idx, li].astype(np.float64)
                     - z["dhw_obs"][idx, li].astype(np.float64)) ** 2)
    return np.mean(errs, 0)


def paired_year_bootstrap(e_ours, e_comp, dates, rng, n_boot=N_BOOT):
    """Paired RMSE difference on equal-weight issue days.

    Blocks use the FIRST FORECAST DAY (issue + 1 day), consistent with split
    membership. Resample year-level squared-error SUMS and counts, not annual
    means: the last partial year must retain its actual number of issue days.
    Inputs are squared errors already averaged over cells and available seeds.
    The interval is conditional on those fitted models, not seed uncertainty.
    """
    a, b = np.asarray(e_ours, float), np.asarray(e_comp, float)
    dates = np.asarray(dates, dtype="datetime64[D]")
    if a.shape != b.shape or a.shape != dates.shape or a.ndim != 1:
        raise ValueError("Expected matching one-dimensional errors and dates")
    if not len(a) or not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("Empty or non-finite error arrays")
    if np.any(a < 0) or np.any(b < 0) or len(np.unique(dates)) != len(dates):
        raise ValueError("Negative squared error or duplicated issue date")
    years = pd.DatetimeIndex(dates + np.timedelta64(1, "D")).year.values
    uy = np.unique(years)
    sums = np.array([[a[years == y].sum(), b[years == y].sum()] for y in uy])
    counts = np.array([(years == y).sum() for y in uy])
    draw = rng.integers(0, len(uy), size=(n_boot, len(uy)))
    mse = sums[draw].sum(axis=1) / counts[draw].sum(axis=1)[:, None]
    boots = np.sqrt(mse[:, 0]) - np.sqrt(mse[:, 1])
    ra, rb = np.sqrt(a.mean()), np.sqrt(b.mean())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(rmse_ours=ra, rmse_comp=rb, diff=ra-rb,
                ci_lo=lo, ci_hi=hi, bootstrap_fraction_not_better=float((boots >= 0).mean()),
                interval_excludes_zero=bool(hi < 0 or lo > 0),
                n_dates=len(dates), n_years=len(uy),
                first_issue=str(dates.min()), last_issue=str(dates.max()),
                year_counts=json.dumps(dict(zip(map(str, uy), map(int, counts)))))


def bootstrap(region, runs, rng):
    rows = []
    if "Ours" not in runs:
        return rows
    dates = common(runs)
    leads = list(runs["Ours"][0]["leads"])
    for li, lead in enumerate(leads):
        e_ours = sq_err(runs["Ours"], dates, li).mean(1)                      # per issue date
        for name, zs in runs.items():
            if name == "Ours" or lead not in list(zs[0]["leads"]):
                continue
            lj = list(zs[0]["leads"]).index(lead)
            e_c = sq_err(zs, dates, lj).mean(1)
            rows.append(dict(region=region, lead=int(lead), competitor=name,
                             n_seeds_ours=len(runs["Ours"]), n_seeds_comp=len(zs),
                             **paired_year_bootstrap(e_ours, e_c, dates, rng)))
    return rows


def reefcheck(region, runs, surveys):
    """AUC of each forecast score for bleaching presence at surveys inside the region and test years."""
    rows = []
    z0 = next(iter(runs.values()))[0]
    lat, lon = z0["reef_lat"], z0["reef_lon"]
    s = surveys[(surveys.latitude.between(lat.min() - 0.5, lat.max() + 0.5))
                & (surveys.longitude.between(lon.min() - 0.5, lon.max() + 0.5))
                & surveys.year.between(*TEST_YEARS)].copy()
    if s.empty:
        return rows
    s["cell"] = [int(np.argmin((lat - a) ** 2 + (lon - b) ** 2)) for a, b in zip(s.latitude, s.longitude)]
    s = s[np.hypot(lat[s.cell] - s.latitude, lon[s.cell] - s.longitude) < 0.5]
    for lead in (28, 56, 84):
        for name, zs in runs.items():
            if lead not in list(zs[0]["leads"]):
                continue
            li = list(zs[0]["leads"]).index(lead)
            scores, obs_dhw, y = [], [], []
            for _, r in s.iterrows():
                issue = np.datetime64(r.date, "D") - np.timedelta64(lead, "D")
                vals = []
                for z in zs:
                    dates = z["issue_dates"].astype("datetime64[D]")
                    k = np.searchsorted(dates, issue)
                    if k < len(dates) and abs((dates[k] - issue).astype(int)) <= 3:
                        key = "p4" if "Ours" in name and "deterministic" not in name or "decoder" in name else "dhw_fc"
                        vals.append(z[key][k, li, r.cell])
                        ob = z["dhw_obs"][k, li, r.cell]
                if vals:
                    scores.append(np.mean(vals)); obs_dhw.append(ob); y.append(int(r.bleaching_presence))
            y = np.array(y)
            if len(y) > 10 and 0 < y.sum() < len(y):
                rows.append(dict(region=region, lead=lead, forecast=name, auc=roc_auc_score(y, scores),
                                 auc_observed_dhw=roc_auc_score(y, obs_dhw), n=len(y), n_bleached=int(y.sum())))
    return rows


def reliability(ax, zs, li, label):
    p = np.concatenate([z["p4"][:, li].ravel() for z in zs])
    o = np.concatenate([(z["dhw_obs"][:, li] >= 4).ravel() for z in zs])
    bins = np.linspace(0, 1, 11)
    k = np.clip(np.digitize(p, bins) - 1, 0, 9)
    fx = [p[k == i].mean() for i in range(10) if (k == i).sum() > 20]
    fy = [o[k == i].mean() for i in range(10) if (k == i).sum() > 20]
    ax.plot(fx, fy, "o-", ms=3, label=label)


def grid_map(region, ocean_idx, values):
    z = np.load(ROOT / "data" / "processed" / f"{region}_025.npz")
    H, W = z["ocean"].shape
    m = np.full(H * W, np.nan)
    m[ocean_idx] = values
    return m.reshape(H, W), z["lat"], z["lon"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exports", default="exports")
    p.add_argument("--regions", nargs="+", default=["SCS", "CT", "GBR", "CAR"])
    p.add_argument("--out_tables", default=str(TABLES))
    p.add_argument("--out_figs", default=str(FIGS))
    a = p.parse_args()
    tables, figs = Path(a.out_tables), Path(a.out_figs)
    sel = tables / "selection.json"
    if not sel.exists():
        sys.exit("run `analyze_final.py select` first (main model fixed on validation data)")
    main_model = json.loads(sel.read_text())["main_model"]
    apply()
    tables.mkdir(parents=True, exist_ok=True); figs.mkdir(parents=True, exist_ok=True)
    surveys = pd.read_csv(REEF_CSV, usecols=["latitude", "longitude", "date", "year", "bleaching_presence"],
                          low_memory=False).dropna()
    rng = np.random.default_rng(0)
    boot, auc = [], []
    regions = [r for r in a.regions if (Path(a.exports) / r).exists()]
    fig, axes = plt.subplots(1, max(len(regions), 1), figsize=(3.2 * max(len(regions), 1), 3.2), squeeze=False)
    for ax, region in zip(axes[0], regions):
        runs = load_region(region, Path(a.exports), main_model)
        print(region, {k: len(v) for k, v in runs.items()})
        boot += bootstrap(region, runs, rng)
        auc += reefcheck(region, runs, surveys)
        if "Ours" in runs:
            for li, lead in enumerate(runs["Ours"][0]["leads"]):
                reliability(ax, runs["Ours"], li, f"{lead} d")
            z = runs["Ours"][0]
            if "tau_eff" in z:
                m, lat, lon = grid_map(region, z["ocean_idx"], z["tau_eff"])
                f2, a2 = plt.subplots(figsize=(4.5, 3.6))
                im = a2.pcolormesh(lon, lat, m, cmap="viridis", shading="auto")
                f2.colorbar(im, label="effective decay time (days)"); a2.set_title(f"{region}: learned timescale")
                save(f2, figs / f"fig_tau_{region}"); plt.close(f2)
            for key in z:
                mt = re.match(r"case_(\d{4}-\d{2}-\d{2})_dhw_obs$", key)
                if not mt:
                    continue
                day = mt.group(1)
                f3, a3 = plt.subplots(1, 3, figsize=(12, 3.4))
                for axx, (k2, ttl, cm) in zip(a3, ((f"case_{day}_dhw_obs", "observed DHW", "YlOrRd"),
                                                    (f"case_{day}_dhw_fc", "forecast DHW (expected)", "YlOrRd"),
                                                    (f"case_{day}_p4", "P(DHW >= 4)", "Purples"))):
                    vals = z[k2][-1] if z[k2].ndim > 1 else z[k2]
                    m, lat, lon = grid_map(region, z["ocean_idx"], vals)
                    im = axx.pcolormesh(lon, lat, m, cmap=cm, shading="auto",
                                        vmin=0, vmax=1 if "p4" in k2 else max(8, np.nanmax(m)))
                    f3.colorbar(im, ax=axx); axx.set_title(ttl)
                f3.suptitle(f"{region}, issued {day}, longest lead")
                save(f3, figs / f"fig_case_{region}_{day}"); plt.close(f3)
        ax.plot([0, 1], [0, 1], "k--", lw=0.8); ax.set_title(region)
        ax.set_xlabel("forecast P(DHW >= 4)"); ax.set_ylabel("observed frequency"); ax.legend(fontsize=7)
    fig.tight_layout(); save(fig, figs / "fig_reliability"); plt.close(fig)
    for name, rows in (("sig_bootstrap", boot), ("reefcheck_auc", auc)):
        df = pd.DataFrame(rows)
        df.to_csv(tables / f"{name}.csv", index=False)
        (tables / f"{name}.md").write_text(df.round(4).to_markdown(index=False) + "\n" if len(df) else "(no rows)\n",
                                           encoding="utf-8")
        print(f"wrote {name}: {len(df)} rows")


if __name__ == "__main__":
    main()
