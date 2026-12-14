#!/usr/bin/env python3
"""LaTeX supplementary tables S14-S18 of the revision, from results/tables_rev (scripts/rev_analysis.py)
and the >30% bleaching bootstrap (results/tables/auc_bootstrap_thr30.csv of the archived run).

  S14 Brier skill score of the alert probabilities          (rev_bss.csv)
  S15 member-DHW spread/error ratio                          (rev_dhw_spread.csv)
  S16 expected-DHW bias at 84 days by verifying year         (rev_yearbias.csv)
  S17 bleaching AUC by label, within years, look-back references, >30% paired intervals
  S18 peak relative economic value; warned onsets and false-alarm ratio at 84 days

  python scripts/rev_tables.py   -> paper/tables/s_rev_*.tex
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "tables_rev"
BOOT30 = ROOT / "cloud_results" / "full" / "extracted" / "results" / "tables" / "auc_bootstrap_thr30.csv"
OUT = ROOT / "paper" / "tables"
REG = ["SCS", "CT", "GBR", "CAR"]
LEADS = [28, 56, 84]
DAG = r"$^\dagger$"
SHORT = {"CRformer": "CRformer", "DLinear + static decoder": "DLinear + static",
         "DLinear + AR noise": f"DLinear{DAG} + AR", "DLinear (objective of this study)": f"DLinear{DAG}",
         "PiFormer (published setting)": "PiFormer", "Damped persistence": "Damped persistence",
         "Persistence": "Persistence", "Climatology": "Climatology",
         "Development configuration": "Development configuration",
         "Independent Gaussian noise": "Independent Gaussian noise"}


def bold_best(vals, higher=True, fmt="{:.2f}"):
    v = np.array(vals, float)
    out = [fmt.format(x) if np.isfinite(x) else "--" for x in v]
    if np.isfinite(v).sum() > 1:
        i = int(np.nanargmax(v) if higher else np.nanargmin(v))
        out[i] = r"\textbf{" + out[i] + "}"
    return out


def write(name, caption, label, colspec, header, body, note="", wide=True):
    lines = [r"\begin{table}[p]" if not wide else r"\begin{table*}[p]", r"\centering",
             rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
             r"\resizebox{\textwidth}{!}{%", rf"\begin{{tabular}}{{{colspec}}}", r"\toprule", *header, r"\midrule",
             *body, r"\bottomrule", r"\end{tabular}}"]
    if note:
        lines.append(rf"\par\smallskip\parbox{{0.95\linewidth}}{{\scriptsize {note}}}")
    lines.append(r"\end{table*}" if wide else r"\end{table}")
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def region_lead_header(first="Forecast"):
    h1 = f"{first} & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{r}}}" for r in REG) + r" \\"
    rules = "".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(4))
    h2 = " & " + " & ".join(["28", "56", "84"] * 4) + r" \\"
    return [h1, rules, h2]


def s14():
    b = pd.read_csv(SRC / "rev_bss.csv")
    body = []
    for lvl, nm in (("AL1", "Alert Level 1 ($\\mathrm{DHW}\\ge 4$)"), ("AL2", "Alert Level 2 ($\\mathrm{DHW}\\ge 8$)")):
        body.append(rf"\multicolumn{{13}}{{l}}{{\textit{{{nm}}}}} \\")
        x = b[b.level == lvl]
        base = [x[(x.region == r) & (x.lead == h)].base_rate.iloc[0] for r in REG for h in LEADS]
        body.append("Base rate & " + " & ".join(f"{v:.3f}" for v in base) + r" \\")
        fc = ["CRformer", "DLinear + static decoder", "DLinear + AR noise"]
        grid = {f: [x[(x.region == r) & (x.lead == h) & (x.forecast == f)].bss.iloc[0] for r in REG for h in LEADS]
                for f in fc}
        cols = [bold_best([grid[f][j] for f in fc]) for j in range(12)]
        for i, f in enumerate(fc):
            body.append(SHORT[f] + " & " + " & ".join(c[i] for c in cols) + r" \\")
        if lvl == "AL1":
            body.append(r"\midrule")
    write("s_rev_bss", "Brier skill score ($\\uparrow$) of the alert probabilities on the reef cells over the daily "
          "test issues, relative to the test-period base rate of each region and lead (a constant forecast of the "
          "base rate scores 0). Best per column in bold.", "tab:s_rev_bss", "l" + "c" * 12,
          region_lead_header(), body,
          "CRformer and the static decoder: mean over three seeds; AR noise: seed 2026. "
          f"$^\\dagger$ objective of this study. All ensembles have 16 members.")


def s15():
    s = pd.read_csv(SRC / "rev_dhw_spread.csv")
    fc = ["CRformer", "DLinear + AR noise", "Development configuration", "Independent Gaussian noise"]
    body = []
    for f in fc:
        v = [s[(s.region == r) & (s.lead == h) & (s.forecast == f)].spread_error.iloc[0] for r in REG for h in LEADS]
        body.append(SHORT[f] + " & " + " & ".join(f"{x:.2f}" for x in v) + rf" & {np.mean(v):.2f} \\")
    hdr = region_lead_header()
    hdr[0] = hdr[0].replace(r" \\", r" & Mean \\")
    hdr[2] = hdr[2].replace(r" \\", r" & \\")
    write("s_rev_spread", "Spread/error ratio of the member DHW on the reef cells over the daily test issues: "
          "root-mean-square member standard deviation divided by the expected-DHW RMSE "
          "($\\approx\\sqrt{16/17}=0.97$ for a calibrated 16-member ensemble).", "tab:s_rev_spread",
          "l" + "c" * 13, hdr, body,
          "Seed 2026. The development configuration and its independent-noise variant are the models of Table S13.")


def s16():
    y = pd.read_csv(SRC / "rev_yearbias.csv")
    fc = ["CRformer", "DLinear + static decoder", "DLinear + AR noise", "Damped persistence"]
    years = sorted(y.year.unique())
    years = [v for v in years if 2016 <= v <= 2025]
    body = []
    for ri, r in enumerate(REG):
        x = y[y.region == r]
        obs = [x[(x.year == v) & (x.forecast == "CRformer")].obs_mean.iloc[0] for v in years]
        body.append(rf"\multicolumn{{{len(years) + 1}}}{{l}}{{\textit{{{r}}}}} \\")
        body.append("Observed mean DHW & " + " & ".join(f"{v:.2f}" for v in obs) + r" \\")
        for f in fc:
            v = [x[(x.year == yy) & (x.forecast == f)].bias.iloc[0] for yy in years]
            body.append(SHORT[f] + " & " + " & ".join(f"{u:+.2f}" for u in v) + r" \\")
        if ri < 3:
            body.append(r"\midrule")
    write("s_rev_yearbias", "Expected-DHW bias ($^\\circ$C-weeks; forecast minus observed) on the reef cells at the "
          "84-day lead by year of the verifying date, with the observed mean DHW of that year.", "tab:s_rev_yearbias",
          "l" + "c" * len(years), ["Forecast & " + " & ".join(str(v) for v in years) + r" \\"], body,
          "Daily test issues; the first and last years are partial. CRformer and the static decoder: mean over three "
          "seeds; AR noise: seed 2026.")


def s17():
    a = pd.read_csv(SRC / "rev_auc_strata.csv")
    a = a[a.lead == 84]
    rows = [("CRformer P(DHW>=4)", "CRformer"), ("DLinear + static decoder P(DHW>=4)", "DLinear + static"),
            ("DLinear + AR noise P(DHW>=4)", f"DLinear{DAG} + AR"), ("Persistence", "Persistence"),
            ("Damped persistence", "Damped persistence"), ("DLinear (objective of this study)", f"DLinear{DAG}"),
            ("PiFormer (published setting)", "PiFormer"),
            ("Observed DHW, survey day", "Observed DHW, survey day"),
            ("Observed DHW, max of preceding 4 weeks", "Observed DHW, max of 4 weeks before"),
            ("Observed DHW, max of preceding 8 weeks", "Observed DHW, max of 8 weeks before")]
    cols = [("pooled", "any"), ("within-year", "any"), ("pooled", ">30%")]
    body = []
    for key, nm in rows:
        cells = []
        for r in REG:
            for st, lab in cols:
                s = a[(a.forecast == key) & (a.region == r) & (a.stratum == st) & (a.label == lab)]
                cells.append(f"{s.auc.iloc[0]:.3f}" if len(s) else "--")
        body.append(nm + " & " + " & ".join(cells) + r" \\")
        if key == "PiFormer (published setting)":
            body.append(r"\midrule")
    npos = []
    for r in REG:
        s = a[(a.region == r) & (a.stratum == "pooled") & (a.label == ">30%")]
        npos.append(int(s.n_pos.max()))
    b = pd.read_csv(BOOT30)
    q = b[(b.kind == "paired_diff") & (b.lead == 84)]
    body.append(r"\midrule")
    for comp, nm in (("best deterministic", "$\\Delta$ CRformer $-$ best point forecast, $>$30\\%"),
                     ("PiFormer", "$\\Delta$ CRformer $-$ PiFormer, $>$30\\%"),
                     ("DLinear + static decoder", "$\\Delta$ CRformer $-$ DLinear + static, $>$30\\%"),
                     ("DLinear + AR noise", f"$\\Delta$ CRformer $-$ DLinear{DAG} + AR, $>$30\\%")):
        cells = []
        for r in REG:
            s = q[(q.region == r) & (q.comparator == comp)].iloc[0]
            txt = f"{s['diff']:+.3f} [{s.ci_lo:+.3f}, {s.ci_hi:+.3f}]"
            if s.ci_lo > 0 or s.ci_hi < 0:
                txt = r"\textbf{" + txt + "}"
            cells.append(rf"\multicolumn{{3}}{{c}}{{{txt}}}")
        body.append(nm + " & " + " & ".join(cells) + r" \\")
    h1 = "Score & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{r}}}" for r in REG) + r" \\"
    rules = "".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(4))
    h2 = " & " + " & ".join([r"any", r"any, within year", r"$>$30\%"] * 4) + r" \\"
    write("s_rev_auc_strata", "Discrimination of surveyed bleaching at the 84-day lead (AUC, $\\uparrow$): any "
          "bleaching pooled over the test period and within each year (survey-weighted mean of the yearly AUCs), "
          "and more than 30\\% of corals bleached; observed-DHW references on the survey day and as the maximum "
          "over the preceding 4 or 8 weeks. Bottom rows: paired differences for $>$30\\% with 95\\% site-block "
          "intervals (2000 replicates; bold: interval excludes zero).", "tab:s_rev_auc_strata", "l" + "c" * 12,
          [h1, rules, h2], body,
          "Bleached surveys with more than 30\\% of corals bleached: " + ", ".join(
              f"{r} {n}" for r, n in zip(REG, npos)) + ". Surveys with at least eight weeks of observed DHW before "
          "them in the test record (a few early-2016 surveys fewer than in Table S5). Probabilistic forecasts are "
          "scored with "
          "$P(\\mathrm{DHW}\\ge4)$ and point forecasts with their DHW, averaged over seeds where several exist. The "
          "best point forecast of the paired rows is chosen by AUC among climatology, persistence, damped "
          f"persistence, PiFormer, DLinear{DAG} and CRformer-det, which favours the comparator.")


def s18():
    v = pd.read_csv(SRC / "rev_value.csv")
    e = pd.read_csv(SRC / "rev_events.csv")
    fc = ["CRformer", "DLinear + static decoder", "DLinear + AR noise", "Persistence", "Damped persistence",
          "DLinear (objective of this study)", "PiFormer (published setting)"]
    body = [r"\multicolumn{13}{l}{\textit{Peak relative economic value over cost/loss ratios ($\uparrow$)}} \\"]
    grid = {f: [v[(v.region == r) & (v.lead == h) & (v.forecast == f)].value.max() for r in REG for h in LEADS]
            for f in fc}
    cols = [bold_best([grid[f][j] for f in fc]) for j in range(12)]
    for i, f in enumerate(fc):
        body.append(SHORT[f] + " & " + " & ".join(c[i] for c in cols) + r" \\")
    body += [r"\midrule", r"\multicolumn{13}{l}{\textit{Alert Level 1 onsets warned (share) / false-alarm ratio, "
             r"warning at $P\ge0.5$ or $\mathrm{DHW}\ge4$}} \\"]
    for f in fc:
        cells = []
        for r in REG:
            for h in LEADS:
                s = e[(e.region == r) & (e.lead == h) & (e.forecast == f)].iloc[0]
                cells.append(f"{s.onsets_warned:.2f}/{s.far:.2f}")
        body.append(SHORT[f] + " & " + " & ".join(cells) + r" \\")
    n_on = [int(e[e.region == r].onsets.max()) for r in REG]
    write("s_rev_value", "Decision value of the heat-stress forecasts on the reef cells over the daily test issues. "
          "Top: peak relative economic value (Richardson, 2000) over cost/loss ratios 0.05--0.95, for a "
          "warning of Alert Level~1 at the verifying day (probabilistic forecasts: best probability threshold for "
          "each ratio; point forecasts: DHW $\\ge4$). Bottom: share of Alert Level~1 onsets (observed DHW reaching 4 "
          "after at least 60 days below) warned by the forecast issued 28, 56 or 84 days earlier, and the "
          "false-alarm ratio of all warnings.", "tab:s_rev_value", "l" + "c" * 12, region_lead_header(), body,
          "Onsets: " + ", ".join(f"{r} {n}" for r, n in zip(REG, n_on)) + " reef-cell events. CRformer and the "
          "static decoder: probabilities averaged over three seeds; AR noise and point forecasts: one seed.")


def s19():
    d = pd.read_csv(SRC / "rev_ablation_sd.csv")
    order = ["Development configuration", "W/O stochastic forcing", "W/O state dependence",
             "Independent instead of modal noise", "W/O cumulative HotSpot term"]
    body = []
    for v in order:
        cells = []
        for r in REG:
            s = d[(d.region == r) & (d.variant == v)].iloc[0]
            ch = "" if v == order[0] else f" ({s.change_vs_dev:+.3f})"
            cells.append(f"{s.dhw_rmse_84_mean:.3f} $\\pm$ {s.dhw_rmse_84_sd:.3f}{ch}")
        body.append(v + " & " + " & ".join(cells) + r" \\")
    write("s_rev_ablation_sd", "Seed variability of the decoder ablations: expected-DHW RMSE ($^\\circ$C-weeks) on the "
          "reef cells at the 84-day lead, mean $\\pm$ standard deviation over three seeds (change from the "
          "development configuration in parentheses).", "tab:s_rev_ablation_sd", "lcccc",
          ["Variant & " + " & ".join(REG) + r" \\"], body,
          "Weekly test issues, as in Table~S7. W/O stochastic forcing is deterministic and scored with its DHW.")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (s14, s15, s16, s17, s18, s19):
        f()
        print("wrote", f.__name__)


if __name__ == "__main__":
    main()
