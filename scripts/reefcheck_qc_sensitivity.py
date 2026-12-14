#!/usr/bin/env python3
"""Reef Check deduplicated global-site-clustered AUC & QC/depth/official-label sensitivity."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "pdf" / "ModalCast_TGRS_v3" / "final_review_20261207"

matched = pd.read_json(OUT / "matched_scores.json")
raw = pd.read_csv(ROOT / "data/external/global_bleaching_events_v1_main.csv", low_memory=False)
official = pd.read_csv(ROOT / "data/external/reefcheck_official_surveys.csv", low_memory=False)

# Attach depth and official flags
meta_raw = raw[["survey_id", "depth"]].drop_duplicates("survey_id")
meta_off = official[["survey_id", "bleach_population_pct", "what_errors", "site_errors"]].drop_duplicates("survey_id")
df = matched.merge(meta_raw, on="survey_id", how="left")
# matched already has bleach_population_pct, what_errors, site_errors

def boot_auc(d: pd.DataFrame, y_col: str, thr: float, n: int = 2000, seed: int = 77) -> dict:
    y = (d[y_col].to_numpy() > thr).astype(int)
    a = d["p"].to_numpy()
    b = d["pcr"].to_numpy()
    codes, unique = pd.factorize(d["site"])
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        wt = np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))[codes]
        if len(np.unique(y[wt > 0])) < 2:
            continue
        diffs.append(roc_auc_score(y, a, sample_weight=wt) - roc_auc_score(y, b, sample_weight=wt))
    return {
        "n": int(len(d)),
        "n_pos": int(y.sum()),
        "n_sites": int(len(unique)),
        "auc_modal": float(roc_auc_score(y, a)),
        "auc_crw": float(roc_auc_score(y, b)),
        "diff": float(roc_auc_score(y, a) - roc_auc_score(y, b)),
        "ci95": [float(x) for x in np.percentile(diffs, [2.5, 97.5])],
    }

out = {}
for L in [28, 56, 84]:
    d = df[(df["lead"] == L) & df["pcr"].notna()].copy()
    dedup = (
        d.groupby("survey_id", sort=False)
        .agg(
            site=("site", "first"),
            pct=("pct", "first"),
            off_pct=("bleach_population_pct", "first"),
            depth=("depth", "first"),
            what_errors=("what_errors", "first"),
            site_errors=("site_errors", "first"),
            p=("p", "mean"),
            pcr=("pcr", "mean"),
        )
        .reset_index()
    )
    not_incomplete = ~dedup["what_errors"].fillna("").str.lower().str.contains("not completed")
    no_site_err = dedup["site_errors"].isna() | (dedup["site_errors"].astype(str).str.strip() == "")
    in_3_10 = dedup["depth"].between(3.0, 10.0)
    has_off = dedup["off_pct"].notna()

    out[str(L)] = {
        "dedup_all_any": boot_auc(dedup, "pct", 0.0),
        "dedup_all_severe": boot_auc(dedup, "pct", 30.0),
        "official_label_severe": boot_auc(dedup[has_off], "off_pct", 30.0),
        "qc_complete_severe": boot_auc(dedup[not_incomplete], "pct", 30.0),
        "qc_strict_no_site_err_severe": boot_auc(dedup[not_incomplete & no_site_err], "pct", 30.0),
        "depth_3_10m_severe": boot_auc(dedup[in_3_10], "pct", 30.0),
    }

(OUT / "reefcheck_qc_sensitivity.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
for L in ["28", "56", "84"]:
    print(f"\n=== Lead {L}d ===")
    for k, v in out[L].items():
        print(f"  {k:30s}: n={v['n']:4d} (pos={v['n_pos']:3d}) Modal={v['auc_modal']:.3f} CRW={v['auc_crw']:.3f} diff={v['diff']:+.3f} CI=[{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]")
