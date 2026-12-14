#!/usr/bin/env python3
"""Recompute DHW comparisons from archived daily predictions; no model fitting.

Run from any directory: python scripts/audit_dhw_statistics.py
Writes corrected tables, a legacy comparison, and source hashes to
results/statfix_v6/. Archived inputs and their original tables are immutable.
"""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_exports as AE
import auc_bootstrap as AB

ARCHIVE = ROOT / "cloud_results/full/extracted"
OUT = ROOT / "results/statfix_v6"
PAPER = ROOT / "paper/tables"
REGIONS = ["SCS", "CT", "GBR", "CAR"]
NAMES = {
    "PiFormer (standard)": "PiFormer", "Damped persistence": "Damped pers.",
    "Persistence": "Persistence", "Climatology": "Climatology",
    "DLinear (our objective)": r"DLinear$^\dagger$",
    "Ours (deterministic)": "CRformer-det",
    "DLinear + our decoder": "DLinear + static dec.",
    "DLinear + AR noise": r"DLinear$^\dagger$ + AR noise",
}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def interval(x):
    def fmt(v):
        return f"{v:+.4f}" if 0 < abs(v) < 0.0005 else f"{v:+.3f}"
    s = f"{fmt(x['diff'])} [{fmt(x.ci_lo)}, {fmt(x.ci_hi)}]".replace("-", "$-$")
    return rf"\textbf{{{s}}}" if x.ci_hi < 0 or x.ci_lo > 0 else s


def table(caption, label, headers, rows, note, size="footnotesize"):
    return "\n".join([
        r"\begin{table*}[tp]", r"\centering", rf"\caption{{{caption}}}",
        rf"\label{{{label}}}", "\\" + size,
        r"\setlength{\tabcolsep}{3.5pt}", r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{" + "ll" + "c" * (len(headers) - 2) + "}",
        r"\toprule", " & ".join(headers) + r" \\", r"\midrule",
        *[" & ".join(row) + r" \\" for row in rows], r"\bottomrule",
        r"\end{tabular}}", r"\par\smallskip\parbox{\linewidth}{\scriptsize " + note + "}",
        r"\end{table*}", ""])


def write_tables(df):
    rows = []
    for r in REGIONS:
        for lead in (28, 56, 84):
            q = df[(df.region == r) & (df.lead == lead)].set_index("competitor")
            ar, static = q.loc["DLinear + AR noise"], q.loc["DLinear + our decoder"]
            values = [ar.rmse_ours, ar.rmse_comp, static.rmse_comp]
            best = int(np.argmin(values))
            cells = [rf"\textbf{{{v:.3f}}}" if i == best else f"{v:.3f}" for i,v in enumerate(values)]
            rows.append([r, str(lead), *cells, interval(ar), interval(static)])
    note = ("All entries use the same 3,570 daily issue days per region (31 December 2015--8 October 2025). "
            "RMSE pools squared errors over available seeds, reef cells and issue days. "
            "CRformer and the static decoder each have three archived seeds; AR noise uses seed 2026 only. "
            "Negative differences favour CRformer; bold differences have a 95\\% paired year-block interval excluding zero (20,000 replicates). "
            "Blocks are the ten years of the first forecast day (2016--2025), with resampled sums divided by resampled "
            "sample counts. Intervals are conditional on the available fitted models and unadjusted for multiple comparisons. "
            "These daily comparisons use 84-day models for every forecast, read at each lead; in the weekly scores of the other main tables, each deep baseline has a separate model per lead.")
    headers = ["Region", "Lead", "CRformer", r"DLinear$^\dagger$ + AR",
               "DLinear + static", r"$\Delta$ vs AR [95\% CI]", r"$\Delta$ vs static [95\% CI]"]
    (PAPER / "strong_baselines.tex").write_text(table(
        "Expected-DHW RMSE ($^\\circ$C-weeks) of CRformer and of two DLinear ensembles that carry the objective and "
        "member-wise decoding of this study, with paired differences, on common daily issue days. Bold RMSE: lowest "
        "among these three forecasts.",
        "tab:strong_baselines", headers, rows, note), encoding="utf8")

    # Split S3 into two panels without changing its table number or shrinking 8 intervals onto one line.
    panels = []
    for title, names in [("(a) SST references", list(NAMES)[:4]),
                         ("(b) Adapted deterministic and probabilistic forecasts", list(NAMES)[4:])]:
        lines = [rf"\textbf{{{title}}}\par\smallskip", r"\resizebox{\textwidth}{!}{%",
                 r"\begin{tabular}{llcccc}", r"\toprule",
                 "Region & Lead & " + " & ".join(NAMES[n] for n in names) + r" \\", r"\midrule"]
        for r in REGIONS:
            for lead in (28,56,84):
                q = df[(df.region == r) & (df.lead == lead)].set_index("competitor")
                lines.append(" & ".join([r, str(lead), *[interval(q.loc[n]) for n in names]]) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}}", r"\par\medskip"]
        panels += lines
    text = "\n".join([r"\begin{table*}[tp]", r"\centering",
        r"\caption{Expected-DHW RMSE of CRformer minus each comparator ($^\circ$C-weeks), with 95\% intervals from 20,000 paired year-block bootstrap replicates.}",
        r"\label{tab:s_yearblock}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}", *panels,
        r"\parbox{\linewidth}{\scriptsize " + note + " PiFormer, DLinear deterministic and CRformer-det have one archived seed each. "
        r"$^\dagger$ denotes the anomaly input and objective of this study.}", r"\end{table*}", ""])
    (PAPER / "s_yearblock.tex").write_text(text, encoding="utf8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    selection = ARCHIVE / "results/tables/selection.json"
    selected = json.loads(selection.read_text())["main_model"]
    assert selected == "NO_MARGIN", "Do not change model selection using test results"
    rows, weekly, seed_matched, manifest, checks = [], [], [], [], []
    for ri, region in enumerate(REGIONS):
        runs = AB.load_region(region, ARCHIVE / "exports", selected)
        dates = AE.common(runs)
        z0 = runs["Ours"][0]
        base_idx = np.searchsorted(z0["issue_dates"], dates)
        max_obs_diff = 0.
        for name, zs in runs.items():
            for z in zs:
                dd = z["issue_dates"].astype("datetime64[D]")
                assert np.all(dd[1:] > dd[:-1]), z["stem"]
                assert np.array_equal(z["leads"], [28,56,84]), z["stem"]
                for k in ["reef_idx", "reef_lat", "reef_lon"]:
                    assert np.array_equal(z[k], z0[k]), (z["stem"], k)
                idx = np.searchsorted(dd, dates)
                assert np.array_equal(dd[idx], dates)
                for k in ["dhw_fc", "dhw_obs"]:
                    assert np.isfinite(z[k][idx]).all(), (z["stem"],k)
                delta = np.max(np.abs(z["dhw_obs"][idx] - z0["dhw_obs"][base_idx]))
                max_obs_diff = max(max_obs_diff, float(delta))
                assert delta < 1e-4, (z["stem"],delta)
                p = ARCHIVE / "exports" / region / (z["stem"] + ".npz")
                manifest.append(dict(region=region, role=name, file=str(p.relative_to(ROOT)), sha256=sha(p)))
        out = AE.bootstrap(region, runs, np.random.default_rng(20261012 + ri))
        rows += out
        # Weekly sensitivity shares the common daily start and never substitutes for unavailable 3-seed exports.
        for li, lead in enumerate((28,56,84)):
            for name, zs in runs.items():
                if name == "Ours": continue
                a = AE.sq_err(runs["Ours"], dates, li).mean(1)
                b = AE.sq_err(zs, dates, li).mean(1)
                weekly.append(dict(region=region, lead=lead, competitor=name,
                    **AE.paired_year_bootstrap(a[::7], b[::7], dates[::7], np.random.default_rng(20261012+ri))))
                ours26 = [z for z in runs["Ours"] if "seed2026_" in z["stem"]]
                zs26 = [z for z in zs if "seed2026" in z["stem"]] or zs
                a26 = AE.sq_err(ours26, dates, li).mean(1)
                b26 = AE.sq_err(zs26, dates, li).mean(1)
                seed_matched.append(dict(region=region,lead=lead,competitor=name,
                    **AE.paired_year_bootstrap(a26,b26,dates,np.random.default_rng(20261012+ri))))
        checks.append(dict(region=region,n_dates=len(dates),max_observation_difference=max_obs_diff,
                           seeds={name:len(zs) for name,zs in runs.items()}))
        print(region, checks[-1], flush=True)
    df = pd.DataFrame(rows)
    assert np.allclose(df["diff"], df.rmse_ours-df.rmse_comp, rtol=0,atol=1e-14)
    assert (df.n_years == 10).all() and (df.n_dates == 3570).all()
    df.to_csv(OUT / "sig_bootstrap.csv", index=False)
    pd.DataFrame(weekly).to_csv(OUT / "sig_bootstrap_weekly_sensitivity.csv", index=False)
    pd.DataFrame(seed_matched).to_csv(OUT / "sig_bootstrap_seed2026_sensitivity.csv", index=False)
    old = pd.read_csv(ARCHIVE / "results/tables/sig_bootstrap.csv")
    compare = old.merge(df,on=["region","lead","competitor"],suffixes=("_old","_new"))
    compare["old_internal_discrepancy"] = compare["diff_old"]-(compare.rmse_ours_old-compare.rmse_comp_old)
    compare["old_interval_result"] = np.where(compare.ci_hi_old<0,"CRformer lower",np.where(compare.ci_lo_old>0,"Comparator lower","Unresolved"))
    compare["new_interval_result"] = np.where(compare.ci_hi_new<0,"CRformer lower",np.where(compare.ci_lo_new>0,"Comparator lower","Unresolved"))
    compare.to_csv(OUT / "legacy_vs_corrected.csv", index=False)
    write_tables(df)
    provenance = dict(selection_file=str(selection.relative_to(ROOT)), selection_sha256=sha(selection),
                      selection=selected, n_boot=AE.N_BOOT, rng_seeds=[20261012+i for i in range(4)],
                      block="year(issue_date + 1 day)", estimand="sqrt(mean(seed,cell,date squared error)) difference",
                      resampling="paired year sums divided by paired year counts", checks=checks, inputs=manifest)
    (OUT / "provenance.json").write_text(json.dumps(provenance,indent=2),encoding="utf8")
    print("CHANGED INTERVAL CONCLUSIONS\n", compare.loc[compare.old_interval_result!=compare.new_interval_result,
          ["region","lead","competitor","old_interval_result","new_interval_result"]].to_string(index=False))
    print("STRONG BASELINES\n",df[df.competitor.isin(["DLinear + AR noise","DLinear + our decoder"])][
          ["region","lead","competitor","rmse_ours","rmse_comp","diff","ci_lo","ci_hi"]].round(4).to_string(index=False))
    print("Wrote",OUT)


if __name__ == "__main__":
    main()
