#!/usr/bin/env python3
"""Local analyses for the revision, computed from archived daily exports (no model is run).

  python scripts/rev_analysis.py [--exports DIR] [--spread DIR] [--out DIR] [--only NAME ...]

  calibration  Brier score and Brier skill score (reference: the test-period base rate of each region
               and lead) of P(DHW >= 4) and P(DHW >= 8); reliability bins with forecast counts
               (sharpness); member-DHW spread/error ratio where member spreads exist
  yearbias     expected-DHW bias at 84 days by year of the verifying date
  events       onsets of Alert Level 1 at the reef cells (observed DHW reaches 4 after >= 60 days below):
               share warned by forecasts issued 28/56/84 days earlier; false-alarm ratio and relative
               economic value (Richardson, 2000) over cost/loss ratios, from the daily forecasts
  surveys      survey flow from the archive to the matched AUC sample, and the SCS-CT overlap
  auc_strata   bleaching AUC within each year, and against observed-DHW references that look back
               (maximum DHW over the 4 and 8 weeks before the survey)
  ablation_sd  seed dispersion of the ablation scores (validation-selected development configuration)
Writes <out>/rev_<name>.csv and rev_<name>.md, and <out>/rev_summary.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
FULL = ROOT / "cloud_results" / "full" / "extracted"
REGIONS = ["SCS", "CT", "GBR", "CAR"]
LEADS = [28, 56, 84]

# forecast name -> export stem (one per seed), score kind; probabilistic forecasts carry p4/p8
MAIN_RUN = "final_reefformer_L84_S84_anom_crps_seed{s}_sc2x2,4x4,8x8_bands_modal16_ens8_lr0.0005_wd0_doNone_dmNone"
FORECASTS = {
    "CRformer": ([MAIN_RUN.format(s=s) for s in (2026, 2027, 2028)], "prob"),
    "DLinear + static decoder": ([f"final_dlinear_L84_S84_anom_crps_seed{s}" for s in (2026, 2027, 2028)], "prob"),
    "DLinear + AR noise": (["arnoise_final_dlinear_L84_S84_anom_stress_seed2026"], "prob"),
    "DLinear (objective of this study)": (["final_dlinear_L84_S84_anom_stress_seed2026"], "det"),
    "PiFormer (published setting)": (["final_piformer_L84_S84_z_mae_seed2026_p4x4"], "det"),
    "Damped persistence": (["ref_dampedpersist_S84"], "det"),
    "Persistence": (["ref_persistence_S84"], "det"),
    "Climatology": (["ref_climatology_S84"], "det"),
}
SPREAD = {"CRformer": "crformer", "DLinear + AR noise": "arnoise",
          "Development configuration": "dev", "Independent Gaussian noise": "gauss"}


def md(df, floatfmt=3):
    cols = list(df.columns)
    def f(v):
        return f"{v:.{floatfmt}f}" if isinstance(v, (float, np.floating)) else str(v)
    return ("| " + " | ".join(cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n"
            + "".join("| " + " | ".join(f(v) for v in r) + " |\n" for r in df.itertuples(index=False)))


def load(exports, region, stems, keys=("dhw_obs", "dhw_fc", "p4", "p8")):
    out = []
    for st in stems:
        p = exports / region / f"{st}.npz"
        if not p.exists():
            return None
        with np.load(p) as z:
            out.append({k: z[k] for k in (*keys, "issue_dates", "leads", "reef_lat", "reef_lon") if k in z.files})
    return out


# ---------------------------------------------------------------- calibration
def calibration(a):
    rows, rel = [], []
    for r in REGIONS:
        for name, (stems, kind) in FORECASTS.items():
            if kind != "prob":
                continue
            zs = load(a.exports, r, stems)
            if zs is None:
                continue
            for li, lead in enumerate(LEADS):
                for thr, key in ((4, "p4"), (8, "p8")):
                    o = (zs[0]["dhw_obs"][:, li] >= thr).astype(float).ravel()
                    base = o.mean()
                    bs = [float(((z[key][:, li].ravel() - o) ** 2).mean()) for z in zs]
                    ref = base * (1 - base)
                    rows.append(dict(region=r, lead=lead, level=f"AL{1 if thr == 4 else 2}", forecast=name,
                                     base_rate=base, brier=np.mean(bs), brier_ref=ref,
                                     bss=1 - np.mean(bs) / ref if ref > 0 else np.nan, n_seeds=len(zs)))
                    if thr == 4:
                        p = np.mean([z[key][:, li].ravel() for z in zs], 0)   # seed-mean probability
                        b = np.minimum((p * 10).astype(int), 9)
                        for k in range(10):
                            m = b == k
                            rel.append(dict(region=r, lead=lead, forecast=name, bin=f"{k / 10:.1f}-{(k + 1) / 10:.1f}",
                                            n=int(m.sum()), share=m.mean(), mean_p=p[m].mean() if m.any() else np.nan,
                                            obs_freq=o[m].mean() if m.any() else np.nan))
    sp = []
    for name, key in SPREAD.items():
        for r in REGIONS:
            f = a.spread / f"{r}_{key}.npz"
            if not f.exists():
                continue
            with np.load(f) as z:
                for li, lead in enumerate(LEADS):
                    err = z["mean"][:, li] - z["obs"][:, li]
                    rmse = np.sqrt((err ** 2).mean())
                    p4 = z["p4"][:, li] if "p4" in z.files else np.full(1, np.nan)
                    sp.append(dict(region=r, lead=lead, forecast=name, member_sd=z["std"][:, li].mean(),
                                   spread_error=np.sqrt((z["std"][:, li] ** 2).mean()) / rmse, dhw_rmse=rmse,
                                   share_0_lt_p_lt_1=((p4 > 0) & (p4 < 1)).mean() if "p4" in z.files else np.nan))
    return {"bss": pd.DataFrame(rows), "reliability": pd.DataFrame(rel), "dhw_spread": pd.DataFrame(sp)}


# ---------------------------------------------------------------- bias by year
def yearbias(a):
    rows = []
    for r in REGIONS:
        for name, (stems, _) in FORECASTS.items():
            zs = load(a.exports, r, stems)
            if zs is None:
                continue
            li = 2
            valid = zs[0]["issue_dates"].astype("datetime64[D]") + np.timedelta64(LEADS[li], "D")
            yr = valid.astype("datetime64[Y]").astype(int) + 1970
            e = np.mean([z["dhw_fc"][:, li] - z["dhw_obs"][:, li] for z in zs], 0)    # [T, R]
            for y in np.unique(yr):
                m = yr == y
                rows.append(dict(region=r, year=int(y), forecast=name, bias=float(e[m].mean()),
                                 obs_mean=float(zs[0]["dhw_obs"][m, li].mean()), n_days=int(m.sum())))
    return {"yearbias": pd.DataFrame(rows)}


# ---------------------------------------------------------------- event-based evaluation
def onsets(obs_series, quiet=60):
    """Indices t where the series reaches >= 4 after >= quiet days below 4. obs_series [T, R]."""
    T, R = obs_series.shape
    ev = []
    for c in range(R):
        above = obs_series[:, c] >= 4
        below_run = 0
        for t in range(T):
            if above[t] and below_run >= quiet:
                ev.append((t, c))
            below_run = 0 if above[t] else below_run + 1
    return ev


def daily_obs(z):
    """Observed DHW on each date covered by the exports, [D, R], dates = issue + lead."""
    dates = z["issue_dates"].astype("datetime64[D]")
    d0 = dates[0] + np.timedelta64(LEADS[0], "D")
    d1 = dates[-1] + np.timedelta64(LEADS[-1], "D")
    n = int((d1 - d0).astype(int)) + 1
    out = np.full((n, z["dhw_obs"].shape[-1]), np.nan, dtype=np.float32)
    for li, lead in enumerate(LEADS):
        idx = (dates + np.timedelta64(lead, "D") - d0).astype(int)
        out[idx] = z["dhw_obs"][:, li]
    return d0, out


def events(a):
    rows, val_rows = [], []
    alphas = np.round(np.arange(0.05, 0.96, 0.05), 2)
    for r in REGIONS:
        ref = load(a.exports, r, FORECASTS["CRformer"][0][:1])
        if ref is None:
            continue
        d0, obs = daily_obs(ref[0])
        ev = onsets(np.nan_to_num(obs, nan=0.0))
        dates = ref[0]["issue_dates"].astype("datetime64[D]")
        for name, (stems, kind) in FORECASTS.items():
            zs = load(a.exports, r, stems)
            if zs is None:
                continue
            for li, lead in enumerate(LEADS):
                score = np.mean([z["p4" if kind == "prob" else "dhw_fc"][:, li] for z in zs], 0)    # [T, R]
                o = zs[0]["dhw_obs"][:, li] >= 4
                warn = score >= (0.5 if kind == "prob" else 4.0)
                hits = []
                for t_on, c in ev:
                    issue = d0 + np.timedelta64(t_on, "D") - np.timedelta64(lead, "D")
                    k = np.searchsorted(dates, issue)
                    if k < len(dates) and dates[k] == issue:
                        hits.append(bool(warn[k, c]))
                tp, fp = (warn & o).sum(), (warn & ~o).sum()
                rows.append(dict(region=r, lead=lead, forecast=name, onsets=len(hits),
                                 onsets_warned=float(np.mean(hits)) if hits else np.nan,
                                 far=fp / max(tp + fp, 1), pod=tp / max(o.sum(), 1)))
                # relative economic value: envelope over probability thresholds (one threshold if deterministic)
                n, base = o.size, o.mean()
                ths = np.linspace(0.05, 0.95, 19) if kind == "prob" else [4.0]
                cont = []
                for th in ths:
                    w = score >= th
                    cont.append(((w & o).sum() / n, (w & ~o).sum() / n, (~w & o).sum() / n))
                for al in alphas:
                    e_clim, e_perf = min(al, base), al * base
                    v = max((e_clim - (al * (h + f) + m)) / (e_clim - e_perf) for h, f, m in cont) \
                        if e_clim > e_perf else np.nan
                    val_rows.append(dict(region=r, lead=lead, forecast=name, cost_loss=al, value=v))
    return {"events": pd.DataFrame(rows), "value": pd.DataFrame(val_rows)}


# ---------------------------------------------------------------- survey flow
def surveys(a):
    import auc_bootstrap as AB
    from regions import REGIONS as BOX
    s = AB.load_surveys(0)
    test = s[s.year.between(2016, 2025)]
    rows, matched = [], {}
    for r in REGIONS:
        lo0, lo1, la0, la1 = BOX[r]
        inside = test[test.longitude.between(lo0, lo1) & test.latitude.between(la0, la1)]
        z = load(a.exports, r, FORECASTS["CRformer"][0][:1])[0]
        m = AB.region_surveys(s, z["reef_lat"], z["reef_lon"])
        matched[r] = set(m.index)
        rows.append(dict(region=r, test_surveys_in_box=len(inside), matched_within_05deg=len(m),
                         matched_outside_box=int((~(m.longitude.between(lo0, lo1) & m.latitude.between(la0, la1))).sum()),
                         bleached_matched=int(m.label.sum())))
    df = pd.DataFrame(rows)
    df["also_matched_in_other_region"] = [len(matched[r] & set().union(*[matched[q] for q in REGIONS if q != r]))
                                          for r in REGIONS]
    total = set().union(*matched.values())
    summary = dict(archive=len(s), test_years=len(test), unique_matched=len(total),
                   matched_sum_over_regions=int(df.matched_within_05deg.sum()))
    return {"surveys": df, "_summary": summary}


# ---------------------------------------------------------------- AUC strata
def auc_strata(a):
    import auc_bootstrap as AB
    s = AB.load_surveys(0)
    pct = s.bleaching_percent
    rows = []
    for r in REGIONS:
        zc = load(a.exports, r, FORECASTS["CRformer"][0])
        if zc is None:
            continue
        lat, lon = zc[0]["reef_lat"], zc[0]["reef_lon"]
        sr = AB.region_surveys(s, lat, lon)
        d0, obs = daily_obs(zc[0])
        det = {n: load(a.exports, r, st) for n, (st, k) in FORECASTS.items() if k == "det"}
        for li, lead in enumerate(LEADS):
            mc = AB.match(sr, zc, "p4", lead)
            ids = sorted(mc)
            sub = sr.loc[ids]
            day = ((pd.to_datetime(sub.date).values.astype("datetime64[D]") - d0).astype(int))
            ok = (day >= 56) & (day < len(obs))
            sub, ids, day = sub[ok], [i for i, k in zip(ids, ok) if k], day[ok]
            cells = sub.cell.values
            refs = {"Observed DHW, survey day": obs[day, cells],
                    "Observed DHW, max of preceding 4 weeks": np.nanmax(np.stack([obs[day - k, cells] for k in range(0, 29)]), 0),
                    "Observed DHW, max of preceding 8 weeks": np.nanmax(np.stack([obs[day - k, cells] for k in range(0, 57)]), 0)}
            scores = {"CRformer P(DHW>=4)": np.array([mc[i][0] for i in ids]), **refs}
            for n in ("DLinear + static decoder", "DLinear + AR noise"):
                zs = load(a.exports, r, FORECASTS[n][0])
                if zs is not None:
                    mp = AB.match(sr, zs, "p4", lead)
                    scores[f"{n} P(DHW>=4)"] = np.array([mp.get(i, (np.nan,))[0] for i in ids])
            for n, zs in det.items():
                if zs is not None:
                    md_ = AB.match(sr, zs, "dhw_fc", lead)
                    scores[n] = np.array([md_.get(i, (np.nan,))[0] for i in ids])
            for label, thr in (("any", 0), (">10%", 10), (">30%", 30), (">50%", 50)):
                if thr == 0:
                    y = sub.label.values
                else:
                    keep_y = pct.loc[ids].notna().values
                    y = np.where(keep_y, pct.loc[ids].values > thr, False)
                for name, sc in scores.items():
                    m = np.isfinite(sc)
                    if 10 < y[m].sum() < m.sum() - 10:
                        rows.append(dict(region=r, lead=lead, stratum="pooled", label=label, forecast=name,
                                         auc=roc_auc_score(y[m], sc[m]), n=int(m.sum()), n_pos=int(y[m].sum())))
                if label == "any":       # within-year AUC, weighted by surveys
                    yrs = sub.year.values
                    for name, sc in scores.items():
                        num = den = 0.0
                        for yy in np.unique(yrs):
                            m = (yrs == yy) & np.isfinite(sc)
                            if 5 <= y[m].sum() <= m.sum() - 5:
                                num += roc_auc_score(y[m], sc[m]) * m.sum(); den += m.sum()
                        if den:
                            rows.append(dict(region=r, lead=lead, stratum="within-year", label=label, forecast=name,
                                             auc=num / den, n=int(den), n_pos=np.nan))
    return {"auc_strata": pd.DataFrame(rows)}


# ---------------------------------------------------------------- ablation seed dispersion
ABL = {"Development configuration": "",
       "W/O stochastic forcing": "STRESS",
       "W/O state dependence": "_staticnoise",
       "Independent instead of modal noise": "_gaussnoise",
       "W/O cumulative HotSpot term": "_lam1_gam0"}


def ablation_sd(a):
    rows = []
    for r in REGIONS:
        for name, tag in ABL.items():
            vals = []
            for s in (2026, 2027, 2028):
                if tag == "STRESS":
                    st = f"final_reefformer_L84_S84_anom_stress_seed{s}_sc2x2,4x4,8x8_bands_modal16_margin_lr0.0005_wd0_doNone_dmNone"
                    key = "dhw_rmse"
                else:
                    noise = tag if tag in ("_staticnoise", "_gaussnoise") else ""
                    lam = tag if tag == "_lam1_gam0" else ""
                    st = (f"final_reefformer_L84_S84_anom_crps_seed{s}_sc2x2,4x4,8x8_bands_modal16_ens8{noise}_margin"
                          f"{lam}_lr0.0005_wd0_doNone_dmNone")
                    key = "dhw_exp_rmse"
                p = a.results / r / f"{st}.json"
                if p.exists():
                    rec = json.loads(p.read_text())
                    vals.append(rec["test"]["by_horizon"]["84"]["reef"][key])
            if vals:
                rows.append(dict(region=r, variant=name, dhw_rmse_84_mean=np.mean(vals), dhw_rmse_84_sd=np.std(vals, ddof=1),
                                 n_seeds=len(vals)))
    df = pd.DataFrame(rows)
    ref = df[df.variant == "Development configuration"].set_index("region").dhw_rmse_84_mean
    df["change_vs_dev"] = df.dhw_rmse_84_mean - df.region.map(ref)
    return {"ablation_sd": df}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exports", type=Path, default=FULL / "exports")
    p.add_argument("--results", type=Path, default=FULL / "results")
    p.add_argument("--spread", type=Path, default=ROOT / "results" / "spread")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "tables_rev")
    p.add_argument("--only", nargs="*", default=[])
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    fns = {"calibration": calibration, "yearbias": yearbias, "events": events, "surveys": surveys,
           "auc_strata": auc_strata, "ablation_sd": ablation_sd}
    summary_path = a.out / "rev_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    for name, fn in fns.items():
        if a.only and name not in a.only:
            continue
        print(f"== {name}", flush=True)
        for key, df in fn(a).items():
            if key.startswith("_"):
                summary[f"{name}{key}"] = df
                print(df, flush=True)
                continue
            df.to_csv(a.out / f"rev_{key}.csv", index=False)
            (a.out / f"rev_{key}.md").write_text(md(df), encoding="utf-8")
            print(f"  wrote rev_{key} ({len(df)} rows)", flush=True)
    summary_path.write_text(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
