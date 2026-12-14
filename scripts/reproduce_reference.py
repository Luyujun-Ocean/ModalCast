"""Verify headline manuscript metrics from archived five-seed reference tables."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "reference_results"
OUT = ROOT / "outputs" / "verification.json"

REGIONS = ("SCS", "CT", "GBR", "CAR")


def check_close(name: str, observed: float, expected: float, tol: float) -> dict:
    diff = abs(float(observed) - float(expected))
    passed = diff <= tol
    return {
        "metric": name,
        "observed": round(float(observed), 6),
        "expected": float(expected),
        "abs_diff": round(diff, 6),
        "tol": tol,
        "pass": passed,
    }


def main() -> None:
    metrics = pd.read_csv(REF / "metrics_final.csv")
    oisst84 = metrics[(metrics["dataset"] == "oisst") & (metrics["lead"] == 84)]
    by_var = oisst84.groupby("variant")[["crps", "brier4", "area_crps", "twcrps4", "sst_rmse"]].mean()

    mc_crps = float(by_var.loc["variance_norm", "crps"])
    mc_bs4 = float(by_var.loc["variance_norm", "brier4"]) * 100.0
    mc_area = float(by_var.loc["variance_norm", "area_crps"])
    mc_tw4 = float(by_var.loc["variance_norm", "twcrps4"])
    raw_crps = float(by_var.loc["raw_control", "crps"])
    eof5_area = float(by_var.loc["basin_eof5", "area_crps"])
    eof10_area = float(by_var.loc["basin_eof10", "area_crps"])
    mlp_crps = float(by_var.loc["mlp_residual", "crps"])
    lin_crps = float(by_var.loc["linear_residual", "crps"])
    nores_crps = float(by_var.loc["no_residual", "crps"])

    # Cross-product 0.25-deg CoralTemp retraining
    ct84 = metrics[(metrics["dataset"] == "coraltemp") & (metrics["lead"] == 84)]
    ct_mc_crps = float(ct84[ct84["variant"] == "variance_norm"]["crps"].mean())

    # 31-year DP post-processing baselines
    pp_rows = {}
    for reg in REGIONS:
        d = json.loads((REF / "postproc31" / f"postproc_{reg}_dp_cv31.json").read_text(encoding="utf-8"))
        for method, leads in d["methods"].items():
            pp_rows.setdefault(method, []).append(float(leads["84"]["crps"]))
    pp_means = {k: float(np.mean(v)) for k, v in pp_rows.items()}
    best_pp_crps = min(pp_means.values())

    # 14-day lagged matched 2018-2025 CoralTemp weekly alerts vs. recalibrated CRW Outlook
    crw_cal = json.loads((REF / "crw_calibrated_comparison.json").read_text(encoding="utf-8"))
    crw_lookup = {(r["lead"], r["lag"], r["model"]): r for r in crw_cal["rows"]}
    bss_mc_84_lag14 = float(crw_lookup[(84, 14, "ModalCast")]["bss"])
    bss_crw_iso_84 = float(crw_lookup[(84, 0, "CRW_isotonic")]["bss"])
    bss_crw_log_84 = float(crw_lookup[(84, 0, "CRW_logistic")]["bss"])

    # Spatial spectra: ~1 cyc/deg checkerboard power reduction
    sp = json.loads((REF / "spatial_spectra.json").read_text(encoding="utf-8"))["rows"]
    raw_share = float(np.mean([r["power_share_near_one_degree"] for r in sp if r["variant"] == "raw_control"]))
    vn_share = float(np.mean([r["power_share_near_one_degree"] for r in sp if r["variant"] == "variance_norm"]))
    checkerboard_reduction_pct = (1.0 - vn_share / raw_share) * 100.0

    # Level-4 retrieval error propagation
    l4_rows = pd.DataFrame(json.loads((REF / "l4_propagation.json").read_text(encoding="utf-8"))["rows"])
    l4_means = l4_rows.groupby("scenario")["crps"].mean()
    l4_max_delta = float((l4_means - l4_means["unperturbed"]).abs().max())

    # Deduplicated Reef Check severe-bleaching (>30%) pooled ROC-AUC
    eco = json.loads((REF / "ecology_fig8_vnorm.json").read_text(encoding="utf-8"))["severity_pooled"]["30"]
    auc_28 = float(eco["28"]["ModalCast"])
    auc_56 = float(eco["56"]["ModalCast"])
    auc_84 = float(eco["84"]["ModalCast"])

    # Warming-adjusted climatology and persistence skill scores (CRPSS = 1 - CRPS / CRPS_ref)
    extra = json.loads((REF / "extra_manuscript_metrics_vnorm.json").read_text(encoding="utf-8"))
    clim_refs = extra["clim_refs_4reg_mean"]
    fixed_crpss = 1.0 - mc_crps / float(clim_refs["fixed_clim_83_12"])
    linear_crpss = 1.0 - mc_crps / float(clim_refs["linear_warming_clim"])
    rolling_crpss = 1.0 - mc_crps / float(clim_refs["rolling_30yr_clim"])
    persist_crpss = 1.0 - mc_crps / float(clim_refs["dhw_persistence"])

    checks = [
        check_close("oisst_84d_crps_modalcast", mc_crps, 0.572, 0.001),
        check_close("oisst_84d_brier4_x100_modalcast", mc_bs4, 5.87, 0.01),
        check_close("oisst_84d_area_crps_modalcast", mc_area, 0.052, 0.001),
        check_close("oisst_84d_twcrps4_modalcast", mc_tw4, 0.235, 0.001),
        check_close("oisst_84d_crps_raw_unnormalized", raw_crps, 0.596, 0.001),
        check_close("oisst_84d_area_crps_eof5", eof5_area, 0.049, 0.001),
        check_close("oisst_84d_area_crps_eof10", eof10_area, 0.049, 0.001),
        check_close("oisst_84d_crps_mlp_residual", mlp_crps, 0.583, 0.001),
        check_close("oisst_84d_crps_linear_residual", lin_crps, 0.583, 0.001),
        check_close("oisst_84d_crps_no_residual", nores_crps, 0.693, 0.001),
        check_close("coraltemp_84d_crps_modalcast", ct_mc_crps, 0.599, 0.001),
        check_close("crw_matched_84d_lag14_bss_modalcast", bss_mc_84_lag14, 0.267, 0.001),
        check_close("crw_matched_84d_bss_crw_isotonic", bss_crw_iso_84, 0.070, 0.001),
        check_close("crw_matched_84d_bss_crw_logistic", bss_crw_log_84, 0.080, 0.001),
        check_close("checkerboard_spectral_reduction_pct", checkerboard_reduction_pct, 94.5, 0.2),
        check_close("reefcheck_severe_auc_28d", auc_28, 0.798, 0.001),
        check_close("reefcheck_severe_auc_56d", auc_56, 0.813, 0.001),
        check_close("reefcheck_severe_auc_84d", auc_84, 0.770, 0.001),
        check_close("fixed_climatology_crpss_84d", fixed_crpss, 0.310, 0.001),
        check_close("linear_warming_climatology_crpss_84d", linear_crpss, 0.208, 0.001),
        check_close("rolling30_climatology_crpss_84d", rolling_crpss, 0.224, 0.001),
        check_close("dhw_persistence_crpss_84d", persist_crpss, 0.663, 0.001),
    ]

    inequality_checks = [
        {
            "metric": "modalcast_beats_all_five_31yr_postprocessors_mean_crps",
            "modalcast_crps": round(mc_crps, 6),
            "best_postprocessor_crps": round(best_pp_crps, 6),
            "pass": mc_crps < best_pp_crps,
        },
        {
            "metric": "l4_error_propagation_delta_crps_below_0.0014",
            "max_abs_delta_crps": round(l4_max_delta, 6),
            "threshold": 0.0014,
            "pass": l4_max_delta < 0.0014,
        },
    ]

    all_passed = all(c["pass"] for c in checks) and all(c["pass"] for c in inequality_checks)
    report = {
        "status": "PASS" if all_passed else "FAIL",
        "checks_passed": sum(c["pass"] for c in checks) + sum(c["pass"] for c in inequality_checks),
        "checks_total": len(checks) + len(inequality_checks),
        "postproc31_mean_84d_crps": {k: round(v, 4) for k, v in sorted(pp_means.items())},
        "checks": checks,
        "inequality_checks": inequality_checks,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "checks_passed": report["checks_passed"], "checks_total": report["checks_total"], "postproc31_mean_84d_crps": report["postproc31_mean_84d_crps"]}, indent=2))
    if not all_passed:
        for c in checks + inequality_checks:
            if not c["pass"]:
                print("FAILED:", c)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
