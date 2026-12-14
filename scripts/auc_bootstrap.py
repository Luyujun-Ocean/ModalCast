#!/usr/bin/env python3
"""Site-block bootstrap confidence intervals for the Reef Check bleaching AUC.

Matching rules are those of analyze_exports.reefcheck(): surveys in the test years inside the
reef-cell box (+-0.5 deg), nearest reef cell if within 0.5 deg, forecast issued `lead` days
before the survey (first issue day >= survey date - lead, at most 3 days away), score =
P(DHW >= 4) for probabilistic forecasts and the forecast DHW for deterministic ones (averaged
over seeds); the reference score is the observed DHW. A region-lead is scored when it has more
than 10 matched surveys of both classes.

Label: bleaching_presence (= bleaching_percent > 0), or bleaching_percent > --thr.

Uncertainty: N_BOOT replicates resample survey SITES (reef_check_site_id; rounded lat/lon when
missing) with replacement. All forecasts share the sites of a replicate, so paired differences
are taken within replicates. The AUC of a replicate is the Mann-Whitney AUC with each survey
weighted by the number of times its site was drawn (identical to duplicating the site's
surveys). Intervals are 2.5/97.5 percentiles; p_not_better is the share of replicates with
CRformer AUC <= comparator AUC. Replicates with only one class are dropped (n_boot_valid).
Supplementary rows score the probabilistic forecasts by their members' expected DHW (dhw_fc)
instead of P(DHW >= 4); they are not part of reefcheck() and not in the best-deterministic pool.
The site draws depend only on (region, lead), so both label definitions use the same draws.

  python scripts/auc_bootstrap.py              # -> results/tables/auc_bootstrap.csv/.md
  python scripts/auc_bootstrap.py --thr 10     # -> results/tables/auc_bootstrap_thr10.csv/.md
  python scripts/auc_bootstrap.py --filter clean   # robustness subsets from the official Reef Check export

Filters (survey attributes from data/external/reefcheck_official_surveys.csv, built by
reefcheck_official_explore.py): norec = drop surveys without a bleaching record in the official
export; clean = norec + live hard-coral cover >= 5% + drop transects flagged as not completed;
shallow / deep = clean + depth <= 6 m / > 6 m.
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
import analyze_exports as AE  # noqa: E402  (role(), REEF_CSV, TEST_YEARS)

N_BOOT = 2000
SEED = 20261003
REGIONS = ["SCS", "CT", "GBR", "CAR"]
LEADS = (28, 56, 84)
MAIN = "CRformer"
OBS = "Observed DHW (reference)"
# paper name -> (analyze_exports role, score key); the first entry is the main model
FORECASTS = {
    "CRformer": ("Ours", "p4"),
    "CRformer (deterministic)": ("Ours (deterministic)", "dhw_fc"),
    "PiFormer": ("PiFormer (standard)", "dhw_fc"),
    "DLinear (deterministic)": ("DLinear (our objective)", "dhw_fc"),
    "Persistence": ("Persistence", "dhw_fc"),
    "Damped persistence": ("Damped persistence", "dhw_fc"),
    "Climatology": ("Climatology", "dhw_fc"),
    "DLinear + static decoder": ("DLinear + our decoder", "p4"),
    "DLinear + AR noise": ("DLinear + AR noise", "p4"),
    # supplementary scores (not in reefcheck()): members' expected DHW instead of P(DHW >= 4)
    "DLinear + AR noise (expected DHW)": ("DLinear + AR noise", "dhw_fc"),
    "CRformer (expected DHW)": ("Ours", "dhw_fc"),
}
REPRO = ["CRformer", "CRformer (deterministic)", "PiFormer", "DLinear (deterministic)", "Persistence",
         "Damped persistence", "Climatology", "DLinear + static decoder"]   # rows of reefcheck_auc.csv
DETERMINISTIC = ["CRformer (deterministic)", "PiFormer", "DLinear (deterministic)", "Persistence",
                 "Damped persistence", "Climatology"]
# (main, comparator, supplementary)
PAIRED = [(MAIN, c, False) for c in ("best deterministic", "PiFormer", OBS, "DLinear + static decoder",
                                     "DLinear + AR noise")]
PAIRED += [(MAIN, "DLinear + AR noise (expected DHW)", True),
           ("CRformer (expected DHW)", "DLinear + AR noise (expected DHW)", True)]
KEYS = ("issue_dates", "leads", "reef_idx", "reef_lat", "reef_lon", "dhw_obs", "dhw_fc", "p4")


def role(stem: str, main: str) -> str | None:
    if stem.startswith("arnoise_"):
        return "DLinear + AR noise"
    return AE.role(stem, main)


def load_region(region: str, exports: Path, main: str):
    """{role: [dict of the needed arrays per seed]}; only the keys used here are read."""
    out = {}
    for f in sorted((exports / region).glob("*.npz")):
        name = role(f.stem, main)
        if name:
            with np.load(f, allow_pickle=False) as z:
                out.setdefault(name, []).append({k: z[k] for k in KEYS} | {"stem": f.stem})
    return out


OFFICIAL = ROOT / "data" / "external" / "reefcheck_official_surveys.csv"


def apply_filter(s, name):
    """Restrict surveys using the official Reef Check export (see module docstring)."""
    if name == "none":
        return s
    o = pd.read_csv(OFFICIAL, usecols=["survey_id", "bleach_population_pct", "pct_HC", "depth", "what_errors"],
                    low_memory=False).set_index("survey_id")
    o = o.reindex(s.survey_id.astype(str))
    keep = o.bleach_population_pct.notna().values
    if name in ("clean", "shallow", "deep"):
        keep &= (o.pct_HC >= 5).values
        keep &= ~o.what_errors.astype(str).str.contains("not completed", case=False).values
    if name == "shallow":
        keep &= (o.depth <= 6).values
    if name == "deep":
        keep &= (o.depth > 6).values
    print(f"filter {name}: kept {keep.sum()} of {len(s)} surveys", flush=True)
    return s[keep].copy()


def load_surveys(thr: float, filt: str = "none"):
    """Surveys as read by analyze_exports.main (rows with NaN in its five columns dropped)."""
    cols = ["latitude", "longitude", "date", "year", "bleaching_presence"]
    s = pd.read_csv(AE.REEF_CSV, usecols=cols + ["bleaching_percent", "reef_check_site_id", "survey_id"],
                    low_memory=False)
    s = s.dropna(subset=cols).copy()
    s = apply_filter(s, filt)
    site = s.reef_check_site_id.astype(object)
    fallback = s.latitude.round(3).astype(str) + "," + s.longitude.round(3).astype(str)
    s["site"] = site.where(site.notna(), fallback).astype(str)
    s["n_site_fallback"] = site.isna().astype(int)
    if thr == 0:
        s["label"] = s.bleaching_presence.astype(int)
    else:
        s = s[s.bleaching_percent.notna()].copy()
        s["label"] = (s.bleaching_percent > thr).astype(int)
    return s


def region_surveys(s, lat, lon):
    """reefcheck(): surveys inside the reef box and test years, nearest reef cell within 0.5 deg."""
    s = s[(s.latitude.between(lat.min() - 0.5, lat.max() + 0.5))
          & (s.longitude.between(lon.min() - 0.5, lon.max() + 0.5))
          & s.year.between(*AE.TEST_YEARS)].copy()
    if s.empty:
        return s
    s["cell"] = [int(np.argmin((lat - a) ** 2 + (lon - b) ** 2)) for a, b in zip(s.latitude, s.longitude)]
    return s[np.hypot(lat[s.cell] - s.latitude, lon[s.cell] - s.longitude) < 0.5]


def match(s, zs, key, lead):
    """reefcheck() row loop: {survey index: (score, observed DHW)} for one forecast and lead."""
    li = [list(z["leads"]).index(lead) for z in zs]
    dates = [z["issue_dates"].astype("datetime64[D]") for z in zs]
    out = {}
    for idx, date, cell in zip(s.index, s.date, s.cell):
        issue = np.datetime64(date, "D") - np.timedelta64(lead, "D")
        vals, ob = [], None
        for z, dd, l in zip(zs, dates, li):
            k = np.searchsorted(dd, issue)
            if k < len(dd) and abs((dd[k] - issue).astype(int)) <= 3:
                vals.append(z[key][k, l, cell])
                ob = z["dhw_obs"][k, l, cell]
        if vals:
            out[idx] = (np.mean(vals), ob)
    return out


def wauc(score, y, W):
    """Mann-Whitney AUC (ties count 1/2) of `score` for labels y under survey weights W [B, n] -> [B]."""
    order = np.argsort(score, kind="mergesort")
    s, yy, Wo = score[order], y[order].astype(float), W[:, order]
    starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    P = np.add.reduceat(Wo * yy, starts, axis=1)
    N = np.add.reduceat(Wo * (1.0 - yy), starts, axis=1)
    below = np.cumsum(N, axis=1) - N
    num = (P * (below + 0.5 * N)).sum(1)
    den = P.sum(1) * N.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def ci(b):
    b = b[np.isfinite(b)]
    return (np.percentile(b, 2.5), np.percentile(b, 97.5), b.std(ddof=1), len(b)) if len(b) else (np.nan,) * 3 + (0,)


def analyse(thr, exports, main_model, filt="none"):
    surveys = load_surveys(thr, filt)
    auc_rows, pair_rows, repro = [], [], []
    for ri, region in enumerate(REGIONS):
        if not (exports / region).exists():
            continue
        runs = load_region(region, exports, main_model)
        z0 = next(iter(runs.values()))[0]
        lat, lon = z0["reef_lat"], z0["reef_lon"]
        for zs in runs.values():
            for z in zs:
                assert np.array_equal(z["reef_lat"], lat) and np.array_equal(z["reef_lon"], lon), z["stem"]
        print(region, {k: len(v) for k, v in runs.items()}, flush=True)
        s = region_surveys(surveys, lat, lon)
        for lead in LEADS:
            m = {}
            for name, (rl, key) in FORECASTS.items():
                if rl in runs and lead in list(runs[rl][0]["leads"]):
                    m[name] = match(s, runs[rl], key, lead)
            if MAIN not in m:
                continue
            rows_main = sorted(m[MAIN])
            m[OBS] = {i: (v[1], v[1]) for i, v in m[MAIN].items()}
            # common survey set (identical for all forecasts when every export covers the same issue days)
            union = sorted(set().union(*[set(v) for v in m.values()]))
            sub = s.loc[union]
            y_all = sub.label.values
            if not (len(rows_main) > 10 and 0 < s.loc[rows_main].label.sum() < len(rows_main)):
                continue
            site_codes, site_names = pd.factorize(sub.site)
            n_sites = len(site_names)
            rng = np.random.default_rng([SEED, ri, lead])
            draws = rng.integers(0, n_sites, size=(N_BOOT, n_sites))
            counts = np.stack([np.bincount(r, minlength=n_sites) for r in draws]).astype(float)
            W = counts[:, site_codes]                                       # [B, n_union]
            pos = {i: j for j, i in enumerate(union)}
            point, boots, meta = {}, {}, {}
            for name, mm in m.items():
                ids = sorted(mm)
                y = s.loc[ids].label.values
                if not (len(y) > 10 and 0 < y.sum() < len(y)):
                    continue
                sc = np.array([mm[i][0] for i in ids])
                cols = np.array([pos[i] for i in ids])
                point[name] = roc_auc_score(y, sc)
                chk = wauc(sc, y, np.ones((1, len(y))))[0]
                assert abs(chk - point[name]) < 1e-9, (name, chk, point[name])
                boots[name] = wauc(sc, y, W[:, cols])
                meta[name] = dict(n=len(y), n_bleached=int(y.sum()), n_sites=int(sub.loc[ids].site.nunique()),
                                  same_surveys_as_main=ids == rows_main)
                if thr == 0 and name in REPRO:
                    obs_auc = roc_auc_score(y, np.array([mm[i][1] for i in ids]))
                    repro.append(dict(region=region, lead=lead, forecast=FORECASTS[name][0] if name in FORECASTS else name,
                                      paper_name=name, auc=point[name], auc_observed_dhw=obs_auc, n=len(y),
                                      n_bleached=int(y.sum())))
            det = [n for n in DETERMINISTIC if n in point]
            best = max(det, key=lambda n: point[n]) if det else None
            for name in point:
                lo, hi, sd, nb = ci(boots[name])
                auc_rows.append(dict(region=region, lead=lead, label=f"bleaching_percent > {thr:g}", forecast=name,
                                     score="observed DHW" if name == OBS else FORECASTS[name][1],
                                     source_role=FORECASTS[name][0] if name in FORECASTS else "dhw_obs",
                                     auc=point[name], ci_lo=lo, ci_hi=hi, boot_sd=sd, n_boot_valid=nb,
                                     is_best_deterministic=name == best, **meta[name]))
            for main_name, comp, supp in PAIRED:
                c = best if comp == "best deterministic" else comp
                if c is None or c not in point or main_name not in point:
                    continue
                diff = boots[main_name] - boots[c]
                ok = np.isfinite(diff)
                lo, hi, sd, nb = ci(diff)
                pair_rows.append(dict(region=region, lead=lead, label=f"bleaching_percent > {thr:g}", comparator=comp,
                                      comparator_forecast=c, main_forecast=main_name, supplementary=supp,
                                      auc_crformer=point[main_name], auc_comparator=point[c],
                                      diff=point[main_name] - point[c], ci_lo=lo, ci_hi=hi, boot_sd=sd,
                                      p_not_better=float((diff[ok] <= 0).mean()) if nb else np.nan,
                                      ci_excludes_zero=bool(lo > 0 or hi < 0), n_boot_valid=nb,
                                      n=meta[MAIN]["n"], n_bleached=meta[MAIN]["n_bleached"],
                                      n_sites=meta[MAIN]["n_sites"],
                                      same_surveys=meta[main_name]["same_surveys_as_main"] and meta[c]["same_surveys_as_main"]))
    return pd.DataFrame(auc_rows), pd.DataFrame(pair_rows), pd.DataFrame(repro)


def md_table(df, cols):
    head = "| " + " | ".join(cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n"
    return head + "".join("| " + " | ".join(str(r[c]) for c in cols) + " |\n" for _, r in df.iterrows())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--thr", type=float, default=0.0, help="label = bleaching_percent > thr (0 = bleaching_presence)")
    p.add_argument("--exports", default=str(ROOT / "exports"))
    p.add_argument("--out_tables", default=str(ROOT / "results" / "tables"))
    p.add_argument("--filter", default="none", choices=["none", "norec", "clean", "shallow", "deep"])
    p.add_argument("--reference", default=None, help="reefcheck_auc.csv to reproduce (thr 0); default <out_tables>/reefcheck_auc.csv")
    a = p.parse_args()
    tables = Path(a.out_tables)
    main_model = json.loads((tables / "selection.json").read_text())["main_model"]
    auc, pair, repro = analyse(a.thr, Path(a.exports), main_model, a.filter)
    suffix = ("" if a.thr == 0 else f"_thr{a.thr:g}") + ("" if a.filter == "none" else f"_{a.filter}")
    auc["kind"], pair["kind"] = "auc", "paired_diff"
    df = pd.concat([auc, pair], ignore_index=True)
    first = ["kind", "region", "lead", "label", "forecast", "main_forecast", "comparator", "comparator_forecast"]
    df = df[[c for c in first if c in df] + [c for c in df.columns if c not in first]]
    df.to_csv(tables / f"auc_bootstrap{suffix}.csv", index=False)

    lines = [f"# Reef Check bleaching AUC, site-block bootstrap ({N_BOOT} replicates)\n",
             f"Label: bleaching_percent > {a.thr:g}{' (= bleaching_presence)' if a.thr == 0 else ''}. "
             f"Main model = {main_model} (3 seeds averaged). Matching rules of analyze_exports.reefcheck(). "
             "95% percentile intervals; sites = reef_check_site_id, shared across forecasts within a replicate.\n"]
    if a.thr == 0 and a.filter == "none" and len(repro):
        ref = Path(a.reference) if a.reference else tables / "reefcheck_auc.csv"
        if ref.exists():
            r0 = pd.read_csv(ref)
            mg = r0.merge(repro, on=["region", "lead", "forecast"], suffixes=("_ref", ""))
            msg = (f"Reproduction of {ref.name}: {len(mg)} of {len(r0)} rows matched; "
                   f"max |AUC diff| = {np.abs(mg.auc - mg.auc_ref).max():.3g}, "
                   f"max |observed-DHW AUC diff| = {np.abs(mg.auc_observed_dhw - mg.auc_observed_dhw_ref).max():.3g}, "
                   f"n equal: {bool((mg.n == mg.n_ref).all())}, n_bleached equal: {bool((mg.n_bleached == mg.n_bleached_ref).all())}.")
            print(msg, flush=True)
            lines.append(msg + "\n")
    cnt = auc[auc.forecast == MAIN][["region", "lead", "n", "n_bleached", "n_sites"]]
    lines += ["## Surveys per region-lead\n", md_table(cnt, list(cnt.columns))]
    t = auc.copy()
    t["AUC [95% CI]"] = [f"{v:.4f} [{lo:.4f}, {hi:.4f}]" for v, lo, hi in zip(t.auc, t.ci_lo, t.ci_hi)]
    t["best det."] = np.where(t.is_best_deterministic, "*", "")
    lines += ["\n## AUC\n", md_table(t, ["region", "lead", "forecast", "AUC [95% CI]", "best det.", "n_boot_valid"])]
    q = pair.copy()
    q["diff [95% CI]"] = [f"{v:+.4f} [{lo:+.4f}, {hi:+.4f}]" for v, lo, hi in zip(q["diff"], q.ci_lo, q.ci_hi)]
    q["p_not_better"] = q.p_not_better.map(lambda v: f"{v:.4f}")
    q["excl. 0"] = np.where(q.ci_excludes_zero, "yes", "no")
    lines += ["\n## CRformer minus comparator (paired over replicates)\n",
              "p_not_better = share of replicates with main AUC <= comparator AUC. Rows with supplementary = True "
              "score the probabilistic forecasts by their members' expected DHW (not part of reefcheck()).\n",
              md_table(q, ["region", "lead", "main_forecast", "comparator", "comparator_forecast", "diff [95% CI]",
                           "p_not_better", "excl. 0", "supplementary"])]
    (tables / f"auc_bootstrap{suffix}.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {tables / f'auc_bootstrap{suffix}.csv'} ({len(auc)} AUC rows, {len(pair)} paired rows)", flush=True)
    print(md_table(q, ["region", "lead", "main_forecast", "comparator_forecast", "diff [95% CI]", "p_not_better",
                       "excl. 0"]))


if __name__ == "__main__":
    main()
