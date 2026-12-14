#!/usr/bin/env python3
"""Comprehensive diagnostic suite for TGRS Major Revision (M5, M6, M7, M8, M9, M10c).

Each task is independently runnable, resumable, and writes results/tgrs_major/diagnostics/<task>.json:
  m5_refs       M5(a) Warming-adjusted climatology references (fixed 1983-2012, linear detrended,
                      causal rolling 30-yr, DHW persistence) -> CRPSS / BSS4 / BSS8.
  m5_zero       M5(b) Zero-inflation metrics: exact twCRPS (DHW>=2, DHW>=4), conditional DHW>0
                      scores, and zero-inflation-corrected randomized PIT / rank histograms.
  m6_dm_fdr     M6(b) Newey-West HAC Diebold-Mariano tests (lag=h) + Benjamini-Hochberg FDR across
                      all 12 (region, lead) cells and core pairwise comparisons.
  m6_reefcheck  M6(d) Reef Check ecological audit: site-block bootstrap 95% CIs for AUC and paired
                      AUC differences (>0% and >30%), forecast-quantity sensitivity (p4 vs dhw_fc),
                      and CRW discrete-probability tie-sensitivity test.
  m7_events     M7(b) Event-based early warning verification: lead time to first Alert Level 1
                      for all major 2016-2025 regional events, POD@FAR (5/10/20%), DHW>=8 reliability.
  m8_physics    M8(a)(b) Initial vs learned modal timescales (tau_k, omega_k) & energy weights across
                      default and tau_init checkpoints + FFT/Welch spectrum & ROMI (MJO) / ENSO
                      cross-spectral coherence of learned modal amplitudes.
  m9_spatial    M9 Regional alert-area rank histograms + spatial correlation vs distance (km) curves
                      comparing ensemble perturbations against actual forecast errors.
  m10_rs        M10(c) Quantitative OISST vs CoralTemp discrepancy decomposition across 516 reef cells.

Usage:
  python scripts/tgrs_major_diagnostics.py --task m5_refs
  python scripts/tgrs_major_diagnostics.py --task all
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import signal, stats
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import auc_bootstrap as AB  # noqa: E402
import crw_outlook as CW  # noqa: E402
import rev_members as RM  # noqa: E402
import train as T  # noqa: E402
from coral.data import RegionData  # noqa: E402
from coral.lim import LIM  # noqa: E402
from coral.metrics import DHW_WINDOW, fair_crps, forecast_dhw  # noqa: E402

REGIONS = ["SCS", "CT", "GBR", "CAR"]
SEEDS = [2026, 2027, 2028]
LEADS = [28, 56, 84]
N_MEMBERS = 16
FULL_STEM = "eaai_itransformer_L84_S84_anom_crps_seed{seed}_smd16_lr0.001_wd0_doNone_dm256"
DET_STEM = "eaai_itransformer_L84_S84_anom_stress_seed{seed}_lr0.001_wd0_doNone_dm256"
GNOISE_STEM = "eaai_itransformer_L84_S84_anom_crps_seed{seed}_smd16_gaussnoise_lr0.001_wd0_doNone_dm256"
NORES_STEM = "eaai_itransformer_L84_S84_anom_crps_seed{seed}_smd16_nores_lr0.001_wd0_doNone_dm256"
NSGEO_STEM = "eaai_itransformer_L84_S84_anom_crps_seed{seed}_smd16_nsgeo_lr0.001_wd0_doNone_dm256"
GHEAD_STEM = "eaai_itransformer_L84_S84_anom_crps_seed{seed}_gausshead_lr0.001_wd0_doNone_dm256"
TOKN_STEM = "eaai_itransformer_L84_S84_anom_crps_seed{seed}_tokn_lr0.001_wd0_doNone_dm256"
NS2_STEM = "eaai_itransformer_L84_S84_anom_crps_seed{seed}_smd16_ns2_lr0.001_wd0_doNone_dm256"
NS8_STEM = "eaai_itransformer_L84_S84_anom_crps_seed{seed}_smd16_ns8_lr0.001_wd0_doNone_dm256"


def fair_crps_np(ens: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """ens [..., M], obs [...] -> [...]."""
    M = ens.shape[-1]
    if M == 1:
        return np.abs(ens[..., 0] - obs)
    t1 = np.abs(ens - obs[..., None]).mean(axis=-1)
    s = np.sort(ens, axis=-1)
    w = (2 * np.arange(1, M + 1, dtype=np.float64) - M - 1)
    t2 = (s * w).sum(axis=-1) / (M * (M - 1))
    return t1 - t2


def export_paths_for(region: str) -> dict[str, list[Path]]:
    """Collect available rev_*.npz exports for core models (auto-includes new M3b/M3a runs if present)."""
    ed = ROOT / "exports" / region
    pats = {
        "full": [ed / f"rev_ens_{FULL_STEM.format(seed=s)}.npz" for s in SEEDS],
        "det": [ed / f"rev_pt_{DET_STEM.format(seed=s)}.npz" for s in SEEDS],
        "dp_ar": [ed / "rev_ar_dampedpersist_S84.npz"],
        "lim": [ed / "rev_lim_S84.npz"],
        "gaussnoise": [ed / f"rev_ens_{GNOISE_STEM.format(seed=s)}.npz" for s in SEEDS],
        "nores": [ed / f"rev_ens_{NORES_STEM.format(seed=s)}.npz" for s in SEEDS],
        "nsgeo": [ed / f"rev_ens_{NSGEO_STEM.format(seed=s)}.npz" for s in SEEDS],
        "gausshead": [ed / f"rev_ens_{GHEAD_STEM.format(seed=s)}.npz" for s in SEEDS],
        "tokn": [ed / f"rev_ens_{TOKN_STEM.format(seed=s)}.npz" for s in SEEDS],
        "m3b_direct_emos_dp": [ed / "rev_m3b_direct_emos_dp.npz"],
        "m3b_emos_schaake_dp": [ed / "rev_m3b_emos_schaake_dp.npz"],
        "m3b_emos_ecc_dp": [ed / "rev_m3b_emos_ecc_dp.npz"],
        "m3b_analog_dp": [ed / "rev_m3b_analog_ens_dp.npz"],
        "m3b_emos_schaake_mu": [ed / f"rev_m3b_emos_schaake_modal_mu_s{s}.npz" for s in SEEDS],
        "m3b_direct_emos_mu": [ed / f"rev_m3b_direct_emos_modal_mu_s{s}.npz" for s in SEEDS],
    }
    return {k: [p for p in v if p.exists()] for k, v in pats.items() if any(p.exists() for p in v)}


# ==============================================================================
# M5(a): Warming-adjusted reference climatologies
# ==============================================================================
def task_m5_refs() -> dict:
    """Compute fixed, linearly-detrended, causal rolling-30yr, and DHW-persistence references."""
    out = {"by_region": {}, "mean_skill": {}}
    skill_acc = {}

    for region in REGIONS:
        print(f"[m5_refs] {region}...", flush=True)
        a = T.parse(["--model=dampedpersist", "--pred_len=84", f"--region={region}"])
        d = RM.region_data(region, a)
        reef = torch.nonzero(T.reef_mask(d)).squeeze(1).cpu().numpy()
        sst = d.sst[:, reef].cpu().numpy().astype(np.float64)        # [T_all, R]
        mmm = d.mmm[reef].astype(np.float64)                         # [R]
        dates = d.dates
        years = dates.year.values
        doy = np.minimum(dates.dayofyear.values, 365) - 1            # 0..364 (map 366->365)
        R = len(reef)

        # Full daily observed DHW series [T_all, R]
        hs_all = np.where((sst - mmm[None, :]) >= 1.0, sst - mmm[None, :], 0.0)
        cs_hs = np.vstack([np.zeros((1, R)), np.cumsum(hs_all, axis=0)])
        dhw_all = np.zeros_like(sst)
        dhw_all[DHW_WINDOW - 1:] = (cs_hs[DHW_WINDOW:] - cs_hs[:-DHW_WINDOW]) / 7.0

        # Fit strictly causal linear SST warming trend on 1982-2012 per reef cell (degC / year)
        tr_mask = (years >= 1982) & (years <= 2012)
        t_yr = (dates - pd.Timestamp("1982-01-01")).days.values / 365.25
        tx = t_yr[tr_mask]
        tx_c = tx - tx.mean()
        slope = ((sst[tr_mask] - sst[tr_mask].mean(0)) * tx_c[:, None]).sum(0) / (tx_c ** 2).sum()  # [R] degC/yr

        # Map (year, doy) -> index in dates for fast climatology lookup
        yd_to_idx = {}
        for idx, (y, dy) in enumerate(zip(years, doy)):
            if (y, dy) not in yd_to_idx:
                yd_to_idx[(int(y), int(dy))] = idx

        test_starts = d.splits["test"].starts.cpu().numpy()
        T_te = len(test_starts)
        # Observed DHW at issue day (t0 = s - 1) and at target days (s + L - 1)
        dhw_issue = dhw_all[test_starts - 1]                         # [T_te, R]
        dhw_obs = np.stack([dhw_all[test_starts + L - 1] for L in LEADS], axis=1)  # [T_te, 3, R]

        ref_scores = {ref: {str(L): {} for L in LEADS}
                      for ref in ("clim_fixed", "clim_detrend", "clim_roll30", "dhw_persist")}

        for li, L in enumerate(LEADS):
            tgt_idx = test_starts + L - 1
            tgt_yr = years[tgt_idx]
            tgt_doy = doy[tgt_idx]
            obs_l = dhw_obs[:, li]                                   # [T_te, R]
            o4 = (obs_l >= 4.0).astype(np.float64)
            o8 = (obs_l >= 8.0).astype(np.float64)

            # 1) Fixed 1983-2012 climatology (30 members)
            fixed_yrs = list(range(1983, 2013))
            ens_fixed = np.empty((T_te, R, len(fixed_yrs)), dtype=np.float64)
            for mi, hy in enumerate(fixed_yrs):
                hidx = np.array([yd_to_idx[(hy, int(dy))] for dy in tgt_doy])
                ens_fixed[:, :, mi] = dhw_all[hidx]

            # 2) Linearly-detrended/extrapolated warming climatology (shift 84-d SST window by slope * (tgt_yr - hy))
            ens_detr = np.empty((T_te, R, len(fixed_yrs)), dtype=np.float64)
            for mi, hy in enumerate(fixed_yrs):
                hidx = np.array([yd_to_idx[(hy, int(dy))] for dy in tgt_doy])
                dt_yr = (tgt_yr - hy).astype(np.float64)[:, None, None]  # [T_te, 1, 1]
                # Gather 84-day SST window ending at hidx
                win_idx = hidx[:, None] - np.arange(DHW_WINDOW - 1, -1, -1)[None, :]  # [T_te, 84]
                w_sst = sst[win_idx] + dt_yr * slope[None, None, :]       # [T_te, 84, R]
                w_hs = np.where((w_sst - mmm[None, None, :]) >= 1.0, w_sst - mmm[None, None, :], 0.0)
                ens_detr[:, :, mi] = w_hs.sum(axis=1) / 7.0

            # 3) Strictly causal rolling 30-year climatology ([Y-30 .. Y-1] for each test year Y)
            ens_roll = np.empty((T_te, R, 30), dtype=np.float64)
            for off in range(30):
                hidx = np.array([yd_to_idx[(int(ty) - 30 + off, int(dy))] for ty, dy in zip(tgt_yr, tgt_doy)])
                ens_roll[:, :, off] = dhw_all[hidx]

            # 4) DHW persistence (1-member deterministic: dhw at t0)
            ens_pers = dhw_issue[:, :, None]

            for rname, ens in (("clim_fixed", ens_fixed), ("clim_detrend", ens_detr),
                               ("clim_roll30", ens_roll), ("dhw_persist", ens_pers)):
                crps = float(fair_crps_np(ens, obs_l).mean())
                p4 = (ens >= 4.0).mean(axis=-1)
                p8 = (ens >= 8.0).mean(axis=-1)
                bs4 = float(np.mean((p4 - o4) ** 2))
                bs8 = float(np.mean((p8 - o8) ** 2))
                ref_scores[rname][str(L)] = {
                    "crps": crps, "bs4_x100": bs4 * 100.0, "bs8_x100": bs8 * 100.0,
                    "mean_dhw": float(ens.mean()), "obs_mean_dhw": float(obs_l.mean()),
                }

        # Score available models against all 4 references
        exports = export_paths_for(region)
        mod_scores = {}
        for mname, paths in exports.items():
            # Average metrics across seeds
            per_lead = {str(L): {"crps": [], "bs4_x100": [], "bs8_x100": []} for L in LEADS}
            for p in paths:
                z = np.load(p)
                zleads = list(z["leads"])
                for L in LEADS:
                    li = zleads.index(L)
                    ob = z["dhw_obs"][:, li]
                    o4 = (ob >= 4.0).astype(np.float64)
                    o8 = (ob >= 8.0).astype(np.float64)
                    per_lead[str(L)]["crps"].append(float(np.mean(z["dhw_crps"][:, li])))
                    per_lead[str(L)]["bs4_x100"].append(float(np.mean((z["p4"][:, li] - o4) ** 2) * 100.0))
                    per_lead[str(L)]["bs8_x100"].append(float(np.mean((z["p8"][:, li] - o8) ** 2) * 100.0))
            mod_scores[mname] = {}
            for L in LEADS:
                sL = str(L)
                c_m = float(np.mean(per_lead[sL]["crps"]))
                b4_m = float(np.mean(per_lead[sL]["bs4_x100"]))
                b8_m = float(np.mean(per_lead[sL]["bs8_x100"]))
                entry = {"crps": c_m, "bs4_x100": b4_m, "bs8_x100": b8_m}
                for rname in ref_scores:
                    rf = ref_scores[rname][sL]
                    entry[f"crpss_{rname}"] = 1.0 - c_m / max(rf["crps"], 1e-12)
                    entry[f"bss4_{rname}"] = 1.0 - b4_m / max(rf["bs4_x100"], 1e-12)
                    entry[f"bss8_{rname}"] = 1.0 - b8_m / max(rf["bs8_x100"], 1e-12)
                mod_scores[mname][sL] = entry
                skill_acc.setdefault(mname, {}).setdefault(sL, []).append(entry)

        out["by_region"][region] = {
            "mean_sst_trend_degC_per_decade": float(slope.mean() * 10.0),
            "references": ref_scores,
            "models": mod_scores,
        }

    # 4-region averages
    for mname, by_l in skill_acc.items():
        out["mean_skill"][mname] = {}
        for sL, rows in by_l.items():
            out["mean_skill"][mname][sL] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    return out


# ==============================================================================
# M5(b): Zero-inflation metrics (exact twCRPS@2/4, conditional DHW>0, randomized PIT)
# ==============================================================================
@torch.no_grad()
def task_m5_zero() -> dict:
    """Compute exact twCRPS (DHW>=2 and DHW>=4), conditional DHW>0 scores, and zero-inflated PIT."""
    out = {"by_region": {}, "mean": {}}
    acc_all = {}

    for region in REGIONS:
        print(f"[m5_zero] {region}...", flush=True)
        a_ref = T.parse(["--model=dampedpersist", "--pred_len=84", f"--region={region}"])
        d = RM.region_data(region, a_ref)
        reef = torch.nonzero(T.reef_mask(d)).squeeze(1)
        mmm = d.mmm_t[reef]
        li = torch.as_tensor([h - 1 for h in LEADS], device=d.device)

        def eval_member_fn(mfn, n_mem):
            sums = {k: np.zeros(3, dtype=np.float64) for k in
                    ("crps", "tw2", "tw4", "pos_crps", "pos_se", "pos_b4", "pos_n", "tot_n")}
            rank_all = np.zeros((3, n_mem + 1), dtype=np.int64)
            rank_pos = np.zeros((3, n_mem + 1), dtype=np.int64)
            gen_rk = torch.Generator(device=d.device).manual_seed(4242)
            for starts in d.iterate("test", 8, shuffle=False):
                hist = d.observed_history(starts, DHW_WINDOW)[..., reef]
                true = d.truth_degc(starts)[..., reef]
                d_obs = forecast_dhw(hist, true, mmm)[:, li]              # [B, 3, R]
                mem = mfn(starts)[..., reef]                              # [B, M, S, R]
                d_m = torch.stack([forecast_dhw(hist, mem[:, m], mmm)[:, li] for m in range(mem.shape[1])], dim=1)
                c = fair_crps(d_m, d_obs) if n_mem > 1 else (d_m[:, 0] - d_obs).abs()
                tw2 = fair_crps(d_m.clamp_min(2.0), d_obs.clamp_min(2.0)) if n_mem > 1 else (
                    d_m[:, 0].clamp_min(2.0) - d_obs.clamp_min(2.0)).abs()
                tw4 = fair_crps(d_m.clamp_min(4.0), d_obs.clamp_min(4.0)) if n_mem > 1 else (
                    d_m[:, 0].clamp_min(4.0) - d_obs.clamp_min(4.0)).abs()
                dm = d_m.mean(1)
                p4 = (d_m >= 4.0).float().mean(1)
                o4 = (d_obs >= 4.0).float()
                pos = d_obs > 0.0

                # Zero-inflation randomized rank
                o = d_obs.unsqueeze(1)
                below = (d_m < o).sum(1)
                ties = (d_m == o).sum(1)
                u = torch.rand(below.shape, device=d.device, generator=gen_rk)
                rk = (below + torch.floor(u * (ties + 1))).long().clamp(0, n_mem)

                for j in range(3):
                    sums["crps"][j] += float(c[:, j].sum().item())
                    sums["tw2"][j] += float(tw2[:, j].sum().item())
                    sums["tw4"][j] += float(tw4[:, j].sum().item())
                    sums["tot_n"][j] += int(d_obs[:, j].numel())
                    pj = pos[:, j]
                    if pj.any():
                        sums["pos_crps"][j] += float(c[:, j][pj].sum().item())
                        sums["pos_se"][j] += float(((dm[:, j][pj] - d_obs[:, j][pj]) ** 2).sum().item())
                        sums["pos_b4"][j] += float(((p4[:, j][pj] - o4[:, j][pj]) ** 2).sum().item())
                        sums["pos_n"][j] += int(pj.sum().item())
                    rank_all[j] += np.bincount(rk[:, j].cpu().numpy().ravel(), minlength=n_mem + 1)
                    if pj.any():
                        rank_pos[j] += np.bincount(rk[:, j][pj].cpu().numpy().ravel(), minlength=n_mem + 1)
            res_m = {}
            for j, h in enumerate(LEADS):
                pn = max(sums["pos_n"][j], 1.0)
                tn = max(sums["tot_n"][j], 1.0)
                res_m[str(h)] = {
                    "crps": sums["crps"][j] / tn,
                    "twcrps2": sums["tw2"][j] / tn,
                    "twcrps4": sums["tw4"][j] / tn,
                    "pos_share": sums["pos_n"][j] / tn,
                    "pos_crps": sums["pos_crps"][j] / pn,
                    "pos_rmse": math.sqrt(sums["pos_se"][j] / pn),
                    "pos_bs4_x100": sums["pos_b4"][j] / pn * 100.0,
                    "rank_hist_all": rank_all[j].tolist(),
                    "rank_hist_pos": rank_pos[j].tolist(),
                }
            return res_m

        reg_out = {}
        # Core neural models (seed-averaged)
        for mkey, stem_tpl, is_stoch in (
            ("full", FULL_STEM, True),
            ("gaussnoise", GNOISE_STEM, True),
            ("nores", NORES_STEM, True),
            ("gausshead", GHEAD_STEM, True),
            ("tokn", TOKN_STEM, True),
            ("det", DET_STEM, False),
        ):
            seed_res = []
            for seed in SEEDS:
                st = stem_tpl.format(seed=seed)
                if not (ROOT / "checkpoints" / region / f"{st}.pt").exists():
                    continue
                aa = RM.args_of(region, st)
                aa.eval_members = N_MEMBERS
                mod = RM.load_model(region, st, aa, d)
                gen = torch.Generator(device=d.device).manual_seed(777)
                if is_stoch:
                    mfn = lambda s, _aa=aa, _m=mod, _g=gen: T.forecast_ensemble(_aa, d, _m, s, _g)
                    seed_res.append(eval_member_fn(mfn, N_MEMBERS))
                else:
                    mfn = lambda s, _aa=aa, _m=mod: T.forecast(_aa, d, _m, s).unsqueeze(1)
                    seed_res.append(eval_member_fn(mfn, 1))
                del mod
            if seed_res:
                agg = {}
                for h in LEADS:
                    sL = str(h)
                    agg[sL] = {k: float(np.mean([r[sL][k] for r in seed_res]))
                               for k in ("crps", "twcrps2", "twcrps4", "pos_share", "pos_crps", "pos_rmse", "pos_bs4_x100")}
                    agg[sL]["rank_hist_all"] = np.sum([r[sL]["rank_hist_all"] for r in seed_res], axis=0).tolist()
                    agg[sL]["rank_hist_pos"] = np.sum([r[sL]["rank_hist_pos"] for r in seed_res], axis=0).tolist()
                reg_out[mkey] = agg

        # Statistical baselines: DP+AR and LIM
        d.rho = d.damped_persistence(84)
        base_dp = lambda s: T.forecast(a_ref, d, None, s)
        sig, rho = RM.fit_ar(base_dp, d)
        gen_ar = torch.Generator(device=d.device).manual_seed(12345)
        reg_out["dp_ar"] = eval_member_fn(lambda s: RM.ar_members(base_dp(s), sig, rho, N_MEMBERS, gen_ar), N_MEMBERS)

        lim = LIM(d, n_eof=30, tau0=7)
        gen_lim = torch.Generator(device=d.device).manual_seed(777)
        reg_out["lim"] = eval_member_fn(lambda s: T.members_degc(d, lim.members(s, 84, N_MEMBERS, gen_lim), s), N_MEMBERS)

        out["by_region"][region] = reg_out
        for mkey, md in reg_out.items():
            for sL, vals in md.items():
                acc_all.setdefault(mkey, {}).setdefault(sL, []).append(vals)

    for mkey, by_l in acc_all.items():
        out["mean"][mkey] = {}
        for sL, rows in by_l.items():
            out["mean"][mkey][sL] = {
                k: float(np.mean([r[k] for r in rows]))
                for k in ("crps", "twcrps2", "twcrps4", "pos_share", "pos_crps", "pos_rmse", "pos_bs4_x100")
            }
            out["mean"][mkey][sL]["rank_hist_all"] = np.sum([r["rank_hist_all"] for r in rows], axis=0).tolist()
            out["mean"][mkey][sL]["rank_hist_pos"] = np.sum([r["rank_hist_pos"] for r in rows], axis=0).tolist()
    return out


# ==============================================================================
# M6(b): Newey-West HAC Diebold-Mariano + Benjamini-Hochberg FDR
# ==============================================================================
def dm_hac(d_series: np.ndarray, lag: int) -> dict:
    """Two-sided Diebold-Mariano test with Newey-West Bartlett HAC variance (bandwidth = lag)."""
    x = np.asarray(d_series, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return {"mean_diff": float("nan"), "t_stat": float("nan"), "p_val": float("nan"), "n": n}
    mu = x.mean()
    xc = x - mu
    g0 = np.dot(xc, xc) / n
    var = g0
    L = min(max(int(lag), 1), n - 1)
    for k in range(1, L + 1):
        w = 1.0 - k / (L + 1.0)
        gk = np.dot(xc[k:], xc[:-k]) / n
        var += 2.0 * w * gk
    var = max(var, 1e-18)
    se = math.sqrt(var / n)
    t_stat = float(mu / se)
    p_val = float(2.0 * stats.norm.sf(abs(t_stat)))
    return {"mean_diff": float(mu), "se_hac": float(se), "t_stat": t_stat, "p_val": p_val, "n": n}


def bh_fdr(pvals: list[float]) -> list[float]:
    """Benjamini-Hochberg FDR-adjusted q-values."""
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    q = np.empty(m, dtype=np.float64)
    prev = 1.0
    for rank_rev in range(m - 1, -1, -1):
        idx = order[rank_rev]
        val = min(prev, p[idx] * m / (rank_rev + 1.0))
        q[idx] = val
        prev = val
    return q.tolist()


def task_m6_dm_fdr() -> dict:
    """Newey-West HAC DM tests + BH-FDR across all 12 (region, lead) cells for core pairwise comparisons."""
    comparators = ["dp_ar", "lim", "det", "gaussnoise", "nores", "nsgeo", "gausshead", "tokn",
                   "m3b_direct_emos_dp", "m3b_emos_schaake_dp", "m3b_emos_ecc_dp", "m3b_analog_dp",
                   "m3b_emos_schaake_mu", "m3b_direct_emos_mu"]
    metrics = ("crps", "bs4", "bs8", "area4_crps")

    def daily_series(paths: list[Path], li: int) -> dict[str, np.ndarray]:
        acc = {m: [] for m in metrics}
        for p in paths:
            z = np.load(p)
            ob = z["dhw_obs"][:, li]
            o4 = (ob >= 4.0).astype(np.float64)
            o8 = (ob >= 8.0).astype(np.float64)
            acc["crps"].append(z["dhw_crps"][:, li].mean(axis=1))
            acc["bs4"].append(((z["p4"][:, li] - o4) ** 2).mean(axis=1) * 100.0)
            acc["bs8"].append(((z["p8"][:, li] - o8) ** 2).mean(axis=1) * 100.0)
            if "area4_crps" in z:
                acc["area4_crps"].append(z["area4_crps"][:, li])
        return {m: np.mean(v, axis=0) for m, v in acc.items() if v}

    rows = []
    for region in REGIONS:
        ex = export_paths_for(region)
        if "full" not in ex:
            continue
        for li, L in enumerate(LEADS):
            s_full = daily_series(ex["full"], li)
            for comp in comparators:
                if comp not in ex:
                    continue
                s_comp = daily_series(ex[comp], li)
                for m in metrics:
                    if m not in s_full or m not in s_comp:
                        continue
                    diff = s_full[m] - s_comp[m]   # negative = ModalCast better
                    res = dm_hac(diff, lag=L)
                    rows.append({
                        "region": region, "lead": L, "comparator": comp, "metric": m,
                        **res, "modalcast_better": bool(res["mean_diff"] < 0),
                    })

    # Apply BH-FDR within each (comparator, metric) family of 12 cells AND globally across all tests
    df = pd.DataFrame(rows)
    if len(df):
        df["q_fdr_family12"] = np.nan
        for (comp, m), grp in df.groupby(["comparator", "metric"]):
            df.loc[grp.index, "q_fdr_family12"] = bh_fdr(grp["p_val"].tolist())
        df["q_fdr_global"] = bh_fdr(df["p_val"].tolist())

    summary = {}
    if len(df):
        for (comp, m), grp in df.groupby(["comparator", "metric"]):
            sig_raw = int(((grp["mean_diff"] < 0) & (grp["p_val"] < 0.05)).sum())
            sig_fdr12 = int(((grp["mean_diff"] < 0) & (grp["q_fdr_family12"] < 0.05)).sum())
            sig_fdr_all = int(((grp["mean_diff"] < 0) & (grp["q_fdr_global"] < 0.05)).sum())
            summary.setdefault(comp, {})[m] = {
                "mean_diff": float(grp["mean_diff"].mean()),
                "wins_raw_p05": f"{sig_raw}/{len(grp)}",
                "wins_fdr12_q05": f"{sig_fdr12}/{len(grp)}",
                "wins_fdr_global_q05": f"{sig_fdr_all}/{len(grp)}",
            }
    return {"summary": summary, "cells": df.to_dict(orient="records") if len(df) else []}


# ==============================================================================
# M6(d): Reef Check ecological validation audit
# ==============================================================================
def task_m6_reefcheck() -> dict:
    """Site-block bootstrap 95% CIs for AUC and paired AUC differences (>0% and >30%), plus CRW tie test."""
    crw_path = ROOT / "results" / "crw" / "crw_baa.npz"
    zc = np.load(crw_path, allow_pickle=True) if crw_path.exists() else None
    P_crw = CW.p_alert1(zc["baa"]) if zc is not None else None
    ics = zc["ic_dates"].astype("datetime64[D]") if zc is not None else None
    week1 = zc["week1"].astype("datetime64[D]") if zc is not None else None

    out = {"thresholds": {}}
    for thr in (0, 30):
        surveys = AB.load_surveys(thr)
        thr_res = {"cells": [], "pooled": {}}
        pooled = {L: {"y": [], "site": [], "scores": {}} for L in LEADS}

        for region in REGIONS:
            ex = export_paths_for(region)
            if "full" not in ex:
                continue
            z0 = np.load(ex["full"][0])
            lat, lon = z0["reef_lat"], z0["reef_lon"]
            reg_s = AB.region_surveys(surveys, lat, lon)
            cols_crw = np.flatnonzero(zc["region"] == region) if zc is not None else None

            loaded = {}
            for k in ("full", "dp_ar", "lim", "det"):
                if k in ex:
                    loaded[k] = [{"p4": np.array(z["p4"]), "dhw_fc": np.array(z["dhw_fc"])}
                                 for z in (np.load(p) for p in ex[k])]
            dates = z0["issue_dates"].astype("datetime64[D]")

            for li, L in enumerate(LEADS):
                y_l, site_l = [], []
                sc_l = {k: [] for k in ("full_p4", "full_dhw", "full_p4_q10", "dp_ar_p4", "lim_p4", "det_dhw", "crw")}
                for _, q in reg_s.iterrows():
                    sd = np.datetime64(q.date, "D")
                    issue = sd - np.timedelta64(L, "D")
                    k = int(np.searchsorted(dates, issue))
                    if not (k < len(dates) and abs(int((dates[k] - issue).astype(int))) <= 3):
                        continue
                    fp4 = float(np.mean([zz["p4"][k, li, q.cell] for zz in loaded["full"]]))
                    fdhw = float(np.mean([zz["dhw_fc"][k, li, q.cell] for zz in loaded["full"]]))
                    dp4 = float(np.mean([zz["p4"][k, li, q.cell] for zz in loaded["dp_ar"]])) if "dp_ar" in loaded else np.nan
                    lp4 = float(np.mean([zz["p4"][k, li, q.cell] for zz in loaded["lim"]])) if "lim" in loaded else np.nan
                    ddhw = float(np.mean([zz["dhw_fc"][k, li, q.cell] for zz in loaded["det"]])) if "det" in loaded else np.nan

                    pc = np.nan
                    if zc is not None:
                        lead_crw = (sd - (ics + np.timedelta64(6, "D"))).astype(int)
                        m = np.flatnonzero(np.abs(lead_crw - L) <= 3)
                        if len(m):
                            ii = m[0]
                            wk = int((sd - week1[ii]).astype(int) // 7)
                            if 0 <= wk < 20 and q.cell < len(cols_crw):
                                pc = float(P_crw[ii, wk, cols_crw[q.cell]])

                    y_l.append(int(q.label))
                    site_l.append(f"{region}_{q.site}")
                    sc_l["full_p4"].append(fp4)
                    sc_l["full_dhw"].append(fdhw)
                    sc_l["full_p4_q10"].append(round(fp4 * 10.0) / 10.0)  # CRW-like 0.1 discretization tie check
                    sc_l["dp_ar_p4"].append(dp4)
                    sc_l["lim_p4"].append(lp4)
                    sc_l["det_dhw"].append(ddhw)
                    sc_l["crw"].append(pc)

                if len(y_l) < 20:
                    continue
                y_arr = np.array(y_l)
                site_arr = np.array(site_l)
                pooled[L]["y"].append(y_arr)
                pooled[L]["site"].append(site_arr)
                for sk, sv in sc_l.items():
                    pooled[L]["scores"].setdefault(sk, []).append(np.array(sv, dtype=np.float64))

                if y_arr.min() == y_arr.max() or int(y_arr.sum()) < 5:
                    continue
                cell_rec = {"region": region, "lead": L, "n": int(len(y_arr)), "n_pos": int(y_arr.sum()),
                            "n_sites": int(len(np.unique(site_arr))), "comparisons": {}}
                a_main = np.array(sc_l["full_p4"])
                for comp_k in ("dp_ar_p4", "lim_p4", "det_dhw", "crw", "full_dhw", "full_p4_q10"):
                    b = np.array(sc_l[comp_k])
                    ok = np.isfinite(a_main) & np.isfinite(b)
                    if ok.sum() < 20 or len(np.unique(y_arr[ok])) < 2:
                        continue
                    lo, hi, nb, ci_a, ci_b = CW.site_boot(y_arr[ok], a_main[ok], b[ok], site_arr[ok], n=2000, seed=77)
                    auc_a = float(roc_auc_score(y_arr[ok], a_main[ok]))
                    auc_b = float(roc_auc_score(y_arr[ok], b[ok]))
                    cell_rec["comparisons"][comp_k] = {
                        "n": int(ok.sum()), "n_pos": int(y_arr[ok].sum()),
                        "auc_full_p4": auc_a, "auc_comp": auc_b, "diff": auc_a - auc_b,
                        "diff_ci95": [float(lo), float(hi)],
                        "sig_better": bool(lo > 0),
                        "comp_tie_rate": float(1.0 - len(np.unique(b[ok])) / ok.sum()),
                    }
                thr_res["cells"].append(cell_rec)

        # Pooled across all 4 regions per lead
        for L in LEADS:
            if not pooled[L]["y"]:
                continue
            y_all = np.concatenate(pooled[L]["y"])
            site_all = np.concatenate(pooled[L]["site"])
            a_all = np.concatenate(pooled[L]["scores"]["full_p4"])
            p_rec = {"n": int(len(y_all)), "n_pos": int(y_all.sum()), "n_sites": int(len(np.unique(site_all))),
                     "comparisons": {}}
            for comp_k in ("dp_ar_p4", "lim_p4", "det_dhw", "crw", "full_dhw", "full_p4_q10"):
                b_all = np.concatenate(pooled[L]["scores"][comp_k])
                ok = np.isfinite(a_all) & np.isfinite(b_all)
                if ok.sum() < 20 or len(np.unique(y_all[ok])) < 2:
                    continue
                lo, hi, nb, ci_a, ci_b = CW.site_boot(y_all[ok], a_all[ok], b_all[ok], site_all[ok], n=2000, seed=77)
                auc_a = float(roc_auc_score(y_all[ok], a_all[ok]))
                auc_b = float(roc_auc_score(y_all[ok], b_all[ok]))
                p_rec["comparisons"][comp_k] = {
                    "n": int(ok.sum()), "n_pos": int(y_all[ok].sum()),
                    "auc_full_p4": auc_a, "auc_full_ci95": list(ci_a),
                    "auc_comp": auc_b, "auc_comp_ci95": list(ci_b),
                    "diff": auc_a - auc_b, "diff_ci95": [float(lo), float(hi)],
                    "sig_better": bool(lo > 0),
                    "comp_zero_share": float(np.mean(b_all[ok] == 0)),
                    "comp_unique_vals": int(len(np.unique(b_all[ok]))),
                }
            thr_res["pooled"][str(L)] = p_rec
        out["thresholds"][f"gt_{thr}pct"] = thr_res
    return out


# ==============================================================================
# M7(b): Event-based early warning verification (Lead time to first alert, POD@FAR, DHW>=8 reliability)
# ==============================================================================
def pod_at_far(prob: np.ndarray, obs: np.ndarray, far_targets=(0.05, 0.10, 0.20)) -> dict:
    """Compute Hit Rate (POD) at fixed False Alarm Rate (POFD = FP/(FP+TN)) targets."""
    p = np.asarray(prob, dtype=np.float64)
    y = np.asarray(obs, dtype=np.float64) > 0.5
    order = np.argsort(-p)
    y_s = y[order]
    p_s = p[order]
    n_pos = max(y_s.sum(), 1)
    n_neg = max((~y_s).sum(), 1)
    tp = np.cumsum(y_s)
    fp = np.cumsum(~y_s)
    pod = tp / n_pos
    pofd = fp / n_neg
    res = {}
    for ft in far_targets:
        idx = np.searchsorted(pofd, ft, side="right") - 1
        if idx < 0:
            res[f"pod_at_pofd{int(ft * 100)}"] = {"pod": 0.0, "thr": 1.0}
        else:
            res[f"pod_at_pofd{int(ft * 100)}"] = {"pod": float(pod[idx]), "thr": float(p_s[idx])}
    return res


def task_m7_events() -> dict:
    """Major event detection lead-time, POD@FAR, and DHW>=8 tail reliability."""
    out = {"events": [], "pod_at_far": {}, "dhw8_reliability": {}}
    pool_p4 = {m: {L: [] for L in LEADS} for m in ("full", "dp_ar", "lim", "det")}
    pool_o4 = {L: [] for L in LEADS}
    pool_p8 = {m: {L: [] for L in LEADS} for m in ("full", "dp_ar", "lim", "det")}
    pool_o8 = {L: [] for L in LEADS}

    for region in REGIONS:
        ex = export_paths_for(region)
        if "full" not in ex:
            continue
        # Load seed-averaged arrays for full, det, dp_ar, lim
        mod = {}
        for m in ("full", "dp_ar", "lim", "det"):
            if m not in ex:
                continue
            zs = [np.load(p) for p in ex[m]]
            mod[m] = {
                "dates": zs[0]["issue_dates"].astype("datetime64[D]"),
                "dhw_obs": zs[0]["dhw_obs"],
                "p4": np.mean([z["p4"] for z in zs], axis=0),
                "p8": np.mean([z["p8"] for z in zs], axis=0),
                "dhw_fc": np.mean([z["dhw_fc"] for z in zs], axis=0),
            }
        dates = mod["full"]["dates"]
        # Reconstruct daily observed regional AL1 share on target date (issue + 28d gives full daily coverage)
        tgt_dates = dates + np.timedelta64(28, "D")
        obs_dhw28 = mod["full"]["dhw_obs"][:, 0]                 # [T, R]
        obs_area4 = (obs_dhw28 >= 4.0).mean(axis=1)              # [T]
        obs_mean = obs_dhw28.mean(axis=1)

        # Pool cell-level probabilities for POD@FAR and DHW>=8 reliability
        for li, L in enumerate(LEADS):
            o4 = (mod["full"]["dhw_obs"][:, li] >= 4.0).ravel()
            o8 = (mod["full"]["dhw_obs"][:, li] >= 8.0).ravel()
            pool_o4[L].append(o4)
            pool_o8[L].append(o8)
            for m in mod:
                pool_p4[m][L].append(mod[m]["p4"][:, li].ravel())
                pool_p8[m][L].append(mod[m]["p8"][:, li].ravel())

        # Identify major regional bleaching events: contiguous episodes where obs_area4 >= 0.15
        active = obs_area4 >= 0.15
        events = []
        i = 0
        while i < len(active):
            if not active[i]:
                i += 1
                continue
            j = i
            while j < len(active):
                if active[j]:
                    j += 1
                else:
                    # Merge gaps shorter than 45 days
                    nxt = np.flatnonzero(active[j:min(len(active), j + 45)])
                    if len(nxt):
                        j = j + int(nxt[0]) + 1
                    else:
                        break
            peak_idx = i + int(np.argmax(obs_mean[i:j]))
            events.append((i, j - 1, peak_idx))
            i = j

        # For each event, measure lead time to first correct regional warning before onset
        # Using forecasts targeting the event onset/peak window across leads 28, 56, 84
        d_to_i = {dt: idx for idx, dt in enumerate(dates.tolist())}
        for onset_i, end_i, peak_i in events:
            onset_dt = tgt_dates[onset_i]
            peak_dt = tgt_dates[peak_i]
            ev_rec = {
                "region": region,
                "year": int(pd.Timestamp(peak_dt).year),
                "onset_date": str(onset_dt),
                "peak_date": str(peak_dt),
                "peak_area4": float(obs_area4[onset_i:end_i + 1].max()),
                "peak_mean_dhw": float(obs_mean[onset_i:end_i + 1].max()),
                "lead_to_first_alert_days": {},
            }
            for m in mod:
                ev_rec["lead_to_first_alert_days"][m] = {}
                # Check regional alert probability (mean p4 across reef cells) issued k days before peak_dt
                for thr in (0.15, 0.25, 0.35):
                    best_lead = 0
                    for li, L in enumerate(LEADS):
                        iss_dt = (peak_dt - np.timedelta64(L, "D")).tolist()
                        if iss_dt in d_to_i:
                            reg_p4 = float(mod[m]["p4"][d_to_i[iss_dt], li].mean())
                            if reg_p4 >= thr and L > best_lead:
                                best_lead = L
                    ev_rec["lead_to_first_alert_days"][m][f"thr_{thr:.2f}"] = best_lead
            out["events"].append(ev_rec)

    # Pooled POD@FAR and DHW>=8 reliability
    from tgrs_major_crw_realtime import brier_decomposition
    for L in LEADS:
        o4 = np.concatenate(pool_o4[L])
        o8 = np.concatenate(pool_o8[L])
        out["pod_at_far"][str(L)] = {}
        out["dhw8_reliability"][str(L)] = {}
        for m in ("full", "dp_ar", "lim", "det"):
            if not pool_p4[m][L]:
                continue
            p4 = np.concatenate(pool_p4[m][L])
            p8 = np.concatenate(pool_p8[m][L])
            out["pod_at_far"][str(L)][m] = pod_at_far(p4, o4)
            out["dhw8_reliability"][str(L)][m] = brier_decomposition(p8, o8)
    return out


# ==============================================================================
# M8(a)(b): Modal timescale audit + FFT/Welch spectrum & MJO (ROMI) coherence
# ==============================================================================
@torch.no_grad()
def task_m8_physics() -> dict:
    """Extract initial vs learned tau/omega across default & tau_init checkpoints + MJO coherence."""
    out = {"timescale_audit": {}, "mjo_coherence": {}}
    ci_path = ROOT / "data" / "processed" / "climate_indices.csv"
    ci_df = pd.read_csv(ci_path, index_col=0, parse_dates=True) if ci_path.exists() else None

    for region in REGIONS:
        print(f"[m8_physics] {region}...", flush=True)
        ck_dir = ROOT / "checkpoints" / region
        # Collect default ModalCast + any tau_init sensitivity checkpoints
        ck_groups = {
            "default_2to400": (2.0, 400.0, [ck_dir / f"{FULL_STEM.format(seed=s)}.pt" for s in SEEDS]),
            "init_30to30": (30.0, 30.0, sorted(ck_dir.glob("*_smd16*_tau30to30*.pt"))),
            "init_2to30": (2.0, 30.0, sorted(ck_dir.glob("*_smd16*_tau2to30*.pt"))),
            "init_100to400": (100.0, 400.0, sorted(ck_dir.glob("*_smd16*_tau100to400*.pt"))),
        }
        reg_ts = {}
        for gname, (tmin, tmax, paths) in ck_groups.items():
            paths = [p for p in paths if p.exists()]
            if not paths:
                continue
            init_taus = np.exp(np.linspace(math.log(tmin), math.log(tmax), 16))
            per_ckpt = []
            for p in paths:
                sd = torch.load(p, map_location="cpu")
                if "head.log_tau" not in sd:
                    continue
                lt = sd["head.log_tau"].float().numpy()
                om = sd["head.omega"].float().numpy()
                tau = np.exp(lt)
                # Rough mode weight proxy from z0 linear layer norm
                z0w = sd["head.z0.weight"].float().numpy()  # [32, D]
                e_proxy = np.sqrt((z0w[:16] ** 2 + z0w[16:] ** 2).mean(axis=1))
                per_ckpt.append({
                    "stem": p.stem,
                    "init_tau": init_taus.tolist(),
                    "learned_tau": tau.tolist(),
                    "learned_omega": om.tolist(),
                    "abs_log_shift": np.abs(np.log(tau) - np.log(init_taus)).tolist(),
                    "mean_abs_log_shift": float(np.mean(np.abs(np.log(tau) - np.log(init_taus)))),
                    "tau_min_max": [float(tau.min()), float(tau.max())],
                    "z0_rms_weight": e_proxy.tolist(),
                })
            if per_ckpt:
                reg_ts[gname] = per_ckpt
        out["timescale_audit"][region] = reg_ts

        # M8(b): Extract daily region-mean modal amplitude time series on test set & compute MJO coherence
        st_full = FULL_STEM.format(seed=2026)
        if ci_df is not None and (ck_dir / f"{st_full}.pt").exists():
            aa = RM.args_of(region, st_full)
            d = RM.region_data(region, aa)
            mod = RM.load_model(region, st_full, aa, d)
            reef = torch.nonzero(T.reef_mask(d)).squeeze(1)

            amps_r, amps_i = [], []
            for starts in d.iterate("test", 16, shuffle=False):
                x, _ = d.batch(starts)
                y_b = mod.base(x)
                state = torch.cat([x, y_b], dim=1).transpose(1, 2).float()
                h = mod.norm(mod.embed(state) + mod.geo(mod.geo_f))
                zr, zi = mod.head.z0(h).float().chunk(2, dim=-1)  # [B, N, K]
                amps_r.append(zr[:, reef].mean(1).cpu().numpy())
                amps_i.append(zi[:, reef].mean(1).cpu().numpy())
            A_r = np.concatenate(amps_r, axis=0)                  # [T_te, 16]
            A_i = np.concatenate(amps_i, axis=0)
            A_mag = np.sqrt(A_r ** 2 + A_i ** 2)
            tau_g = mod.head.log_tau.exp().detach().cpu().numpy()

            test_dates = d.dates[d.splits["test"].starts.cpu().numpy() - 1]
            ci_al = ci_df.reindex(test_dates)
            mode_info = []
            for k in range(16):
                sig_k = A_r[:, k] - A_r[:, k].mean()
                freqs, psd = signal.welch(sig_k, fs=1.0, nperseg=min(512, len(sig_k)))
                valid = freqs > 1.0 / 250.0
                pk_f = freqs[valid][np.argmax(psd[valid])] if valid.any() else 0.0
                pk_period = float(1.0 / pk_f) if pk_f > 0 else float("nan")
                m_entry = {
                    "mode": k, "tau_days": float(tau_g[k]),
                    "rms_amp": float(np.sqrt(np.mean(A_mag[:, k] ** 2))),
                    "welch_peak_period_days": pk_period,
                    "coherence_mjo_band_30_60d": {},
                    "corr_with_indices": {},
                }
                for col in ("ROMI1", "ROMI2", "NINO34", "DMI"):
                    if col not in ci_al.columns or ci_al[col].isna().any():
                        continue
                    v = ci_al[col].values.astype(np.float64)
                    v = v - v.mean()
                    m_entry["corr_with_indices"][col] = float(np.corrcoef(sig_k, v)[0, 1])
                    f_c, Cxy = signal.coherence(sig_k, v, fs=1.0, nperseg=min(512, len(sig_k)))
                    band = (f_c >= 1.0 / 60.0) & (f_c <= 1.0 / 30.0)
                    m_entry["coherence_mjo_band_30_60d"][col] = float(Cxy[band].mean()) if band.any() else float("nan")
                mode_info.append(m_entry)
            out["mjo_coherence"][region] = mode_info
            del mod
    return out


# ==============================================================================
# M9: Spatial coherence scale diagnostics (Alert-area rank hist + Corr vs Distance)
# ==============================================================================
def haversine_km_matrix(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    la = np.deg2rad(lat)
    lo = np.deg2rad(lon)
    dla = la[:, None] - la[None, :]
    dlo = lo[:, None] - lo[None, :]
    a = np.sin(dla / 2.0) ** 2 + np.cos(la[:, None]) * np.cos(la[None, :]) * np.sin(dlo / 2.0) ** 2
    return 6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


@torch.no_grad()
def task_m9_spatial() -> dict:
    """Regional alert-area rank histograms + spatial correlation vs distance (km) curves."""
    out = {"by_region": {}, "mean_corr_vs_dist": {}}
    dist_bins = [(0, 100), (100, 250), (250, 500), (500, 1000), (1000, 2000)]
    bin_labels = [f"{a}-{b}km" for a, b in dist_bins]
    corr_pool = {}

    for region in REGIONS:
        print(f"[m9_spatial] {region}...", flush=True)
        a_ref = T.parse(["--model=dampedpersist", "--pred_len=84", f"--region={region}"])
        d = RM.region_data(region, a_ref)
        reef = torch.nonzero(T.reef_mask(d)).squeeze(1)
        oy, ox = np.divmod(d.ocean_idx[reef.cpu().numpy()], d.W)
        dist_km = haversine_km_matrix(d.lat[oy], d.lon[ox])
        iu = np.triu_indices(len(reef), k=1)
        d_pair = dist_km[iu]
        bin_masks = [(d_pair >= lo) & (d_pair < hi) for lo, hi in dist_bins]

        # Subsample 400 evenly spaced test dates for spatial correlation curves (exact & fast)
        te_all = d.splits["test"].starts
        idx_sub = torch.linspace(0, len(te_all) - 1, min(400, len(te_all))).round().long()
        te_sub = te_all[idx_sub]

        def eval_spatial(mfn, n_mem):
            # 1) Regional alert-area rank histogram over ALL test dates
            rk4 = np.zeros((3, n_mem + 1), dtype=np.int64)
            rk8 = np.zeros((3, n_mem + 1), dtype=np.int64)
            a4_se = np.zeros(3, dtype=np.float64)
            a4_var = np.zeros(3, dtype=np.float64)
            n_tot = 0
            li = torch.as_tensor([h - 1 for h in LEADS], device=d.device)
            mmm = d.mmm_t[reef]
            gen_rk = torch.Generator(device=d.device).manual_seed(4242)
            for starts in d.iterate("test", 16, shuffle=False):
                hist = d.observed_history(starts, DHW_WINDOW)[..., reef]
                true = d.truth_degc(starts)[..., reef]
                d_obs = forecast_dhw(hist, true, mmm)[:, li]
                mem = mfn(starts)[..., reef]
                d_m = torch.stack([forecast_dhw(hist, mem[:, m], mmm)[:, li] for m in range(mem.shape[1])], dim=1)
                for k, rk_arr in ((4.0, rk4), (8.0, rk8)):
                    am = (d_m >= k).float().mean(-1)   # [B, M, 3]
                    ao = (d_obs >= k).float().mean(-1) # [B, 3]
                    below = (am < ao.unsqueeze(1)).sum(1)
                    ties = (am == ao.unsqueeze(1)).sum(1)
                    u = torch.rand(below.shape, device=d.device, generator=gen_rk)
                    rk = (below + torch.floor(u * (ties + 1))).long().clamp(0, n_mem)
                    for j in range(3):
                        rk_arr[j] += np.bincount(rk[:, j].cpu().numpy().ravel(), minlength=n_mem + 1)
                    if k == 4.0:
                        a4_se += ((am.mean(1) - ao) ** 2).sum(0).double().cpu().numpy()
                        a4_var += am.var(1).sum(0).double().cpu().numpy()
                n_tot += starts.shape[0]
            a4_ssr = [float(math.sqrt(a4_var[j] / n_tot) / max(math.sqrt(a4_se[j] / n_tot), 1e-9)) for j in range(3)]

            # 2) Spatial correlation vs distance at lead 84 (index 83) for errors and perturbations
            errs, perts = [], []
            for i0 in range(0, len(te_sub), 16):
                st = te_sub[i0:i0 + 16]
                true84 = d.truth_degc(st)[:, -1, reef]
                mem84 = mfn(st)[:, :, -1, reef]   # [B, M, R]
                mean84 = mem84.mean(1)
                errs.append((true84 - mean84).cpu().numpy())
                perts.append((mem84 - mean84.unsqueeze(1)).reshape(-1, len(reef)).cpu().numpy())
            E = np.concatenate(errs, axis=0)      # [T_sub, R]
            P = np.concatenate(perts, axis=0)     # [T_sub*M, R]
            C_err = np.corrcoef(E, rowvar=False)[iu]
            C_prt = np.corrcoef(P, rowvar=False)[iu]
            err_curve = [float(np.nanmean(C_err[m])) if m.any() else float("nan") for m in bin_masks]
            prt_curve = [float(np.nanmean(C_prt[m])) if m.any() else float("nan") for m in bin_masks]
            return {
                "area4_rank_hist": {str(L): rk4[j].tolist() for j, L in enumerate(LEADS)},
                "area8_rank_hist": {str(L): rk8[j].tolist() for j, L in enumerate(LEADS)},
                "area4_ssr": {str(L): a4_ssr[j] for j, L in enumerate(LEADS)},
                "dist_bins": bin_labels,
                "error_spatial_corr_84d": err_curve,
                "pert_spatial_corr_84d": prt_curve,
            }

        reg_res = {}
        # Checkpoints to compare: full (ns=4), ns=2, ns=8, plus time_only / space_only if present
        candidates = [
            ("modalcast_ns4", FULL_STEM.format(seed=2026)),
            ("modalcast_ns2", NS2_STEM.format(seed=2026)),
            ("modalcast_ns8", NS8_STEM.format(seed=2026)),
        ]
        # Auto-include M3a time_only / space_only checkpoints if already trained
        for label, pat in (
            ("time_only_fmean", "*_smd16_timeonly*_fmean*.pt"),
            ("space_only_fmean", "*_smd16_spaceonly*_fmean*.pt"),
        ):
            hits = sorted((ROOT / "checkpoints" / region).glob(pat))
            if hits:
                candidates.append((label, hits[0].stem))

        for label, st in candidates:
            if not (ROOT / "checkpoints" / region / f"{st}.pt").exists():
                continue
            aa = RM.args_of(region, st)
            aa.eval_members = N_MEMBERS
            mod = RM.load_model(region, st, aa, d)
            gen = torch.Generator(device=d.device).manual_seed(777)
            reg_res[label] = eval_spatial(lambda s, _a=aa, _m=mod, _g=gen: T.forecast_ensemble(_a, d, _m, s, _g), N_MEMBERS)
            del mod

        # LIM and DP+AR
        lim = LIM(d, n_eof=30, tau0=7)
        gen_lim = torch.Generator(device=d.device).manual_seed(777)
        reg_res["lim"] = eval_spatial(lambda s: T.members_degc(d, lim.members(s, 84, N_MEMBERS, gen_lim), s), N_MEMBERS)

        d.rho = d.damped_persistence(84)
        base_dp = lambda s: T.forecast(a_ref, d, None, s)
        sig, rho = RM.fit_ar(base_dp, d)
        gen_ar = torch.Generator(device=d.device).manual_seed(12345)
        reg_res["dp_ar"] = eval_spatial(lambda s: RM.ar_members(base_dp(s), sig, rho, N_MEMBERS, gen_ar), N_MEMBERS)

        out["by_region"][region] = reg_res
        for label, rv in reg_res.items():
            corr_pool.setdefault(label, {"err": [], "prt": [], "a4_ssr84": []})
            corr_pool[label]["err"].append(rv["error_spatial_corr_84d"])
            corr_pool[label]["prt"].append(rv["pert_spatial_corr_84d"])
            corr_pool[label]["a4_ssr84"].append(rv["area4_ssr"]["84"])

    for label, d_p in corr_pool.items():
        out["mean_corr_vs_dist"][label] = {
            "dist_bins": bin_labels,
            "error_spatial_corr_84d": np.nanmean(d_p["err"], axis=0).tolist(),
            "pert_spatial_corr_84d": np.nanmean(d_p["prt"], axis=0).tolist(),
            "mean_area4_ssr_84d": float(np.mean(d_p["a4_ssr84"])),
        }
    return out


# ==============================================================================
# M10(c): OISST vs CoralTemp remote-sensing cross-product discrepancy decomposition
# ==============================================================================
def task_m10_rs() -> dict:
    """Quantitative comparison of OISST weekly AL1 vs CoralTemp 5-km AL1 across 516 reef cells."""
    ct_path = ROOT / "results" / "crw" / "coraltemp_reef.npz"
    if not ct_path.exists():
        return {"error": "results/crw/coraltemp_reef.npz missing"}
    ct = np.load(ct_path, allow_pickle=True)
    ct_dates = ct["dates"].astype("datetime64[D]")
    ct_pos = {d: i for i, d in enumerate(ct_dates.tolist())}
    out = {"by_region": {}, "pooled": {}}
    all_o, all_c, all_cs = [], [], []

    for region in REGIONS:
        ex = export_paths_for(region)
        if "full" not in ex:
            continue
        z0 = np.load(ex["full"][0])
        if "al1w_obs" not in z0:
            continue
        dates = z0["issue_dates"].astype("datetime64[D]")
        # Target date for lead 28 (index 0) gives daily OISST 7-day max AL1 truth
        tgt_dates = dates + np.timedelta64(28, "D")
        oisst_al1w = z0["al1w_obs"][:, 0]  # [T, R]

        key = lambda la, lo: (round(float(la), 3), round(float(lo), 3))
        cpos = {key(la, lo): j for j, (la, lo) in enumerate(zip(ct["lat"], ct["lon"])) if ct["region"][j] == region}
        cols = np.array([cpos.get(key(la, lo), -1) for la, lo in zip(z0["reef_lat"], z0["reef_lon"])])
        okc = cols >= 0

        o_list, c_list, cs_list = [], [], []
        for ti, td in enumerate(tgt_dates.tolist()):
            if td not in ct_pos:
                continue
            cs = np.full(len(cols), np.nan, np.float32)
            cs[okc] = ct["al1_share"][ct_pos[td], cols[okc]]
            ok = np.isfinite(cs) & np.isfinite(oisst_al1w[ti])
            if ok.any():
                o_list.append(oisst_al1w[ti][ok] >= 0.5)
                c_list.append(cs[ok] >= 0.5)
                cs_list.append(cs[ok])
        if not o_list:
            continue
        o_arr = np.concatenate(o_list)
        c_arr = np.concatenate(c_list)
        cs_arr = np.concatenate(cs_list)
        all_o.append(o_arr); all_c.append(c_arr); all_cs.append(cs_arr)

        def stats_pair(oa, ca, csa):
            n = len(oa)
            agree = float(np.mean(oa == ca))
            p_o = float(oa.mean())
            p_c = float(ca.mean())
            pe = p_o * p_c + (1 - p_o) * (1 - p_c)
            kappa = (agree - pe) / max(1.0 - pe, 1e-12)
            # Disagreement rate = lower bound on Brier score shift if a perfect OISST model is scored on CoralTemp
            return {
                "n_cell_weeks": int(n),
                "oisst_al1_rate": p_o,
                "coraltemp_al1_rate": p_c,
                "coraltemp_mean_pixel_share": float(csa.mean()),
                "rate_diff_ct_minus_oisst": p_c - p_o,
                "agreement": agree,
                "disagreement_brier_floor_x100": (1.0 - agree) * 100.0,
                "cohen_kappa": float(kappa),
                "oisst_only_rate": float(np.mean(oa & ~ca)),
                "coraltemp_only_rate": float(np.mean(~oa & ca)),
            }

        out["by_region"][region] = stats_pair(o_arr, c_arr, cs_arr)

    if all_o:
        oa, ca, csa = np.concatenate(all_o), np.concatenate(all_c), np.concatenate(all_cs)
        n = len(oa)
        agree = float(np.mean(oa == ca))
        p_o, p_c = float(oa.mean()), float(ca.mean())
        pe = p_o * p_c + (1 - p_o) * (1 - p_c)
        out["pooled"] = {
            "n_cell_weeks": int(n),
            "oisst_al1_rate": p_o,
            "coraltemp_al1_rate": p_c,
            "coraltemp_mean_pixel_share": float(csa.mean()),
            "rate_diff_ct_minus_oisst": p_c - p_o,
            "agreement": agree,
            "disagreement_brier_floor_x100": (1.0 - agree) * 100.0,
            "cohen_kappa": float((agree - pe) / max(1.0 - pe, 1e-12)),
            "oisst_only_rate": float(np.mean(oa & ~ca)),
            "coraltemp_only_rate": float(np.mean(~oa & ca)),
        }
    return out


TASKS = {
    "m5_refs": task_m5_refs,
    "m5_zero": task_m5_zero,
    "m6_dm_fdr": task_m6_dm_fdr,
    "m6_reefcheck": task_m6_reefcheck,
    "m7_events": task_m7_events,
    "m8_physics": task_m8_physics,
    "m9_spatial": task_m9_spatial,
    "m10_rs": task_m10_rs,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["all", *TASKS.keys()])
    ap.add_argument("--out_dir", default=str(ROOT / "results" / "tgrs_major" / "diagnostics"))
    ap.add_argument("--force", action="store_true")
    c = ap.parse_args()
    out_dir = Path(c.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_list = list(TASKS.keys()) if c.task == "all" else [c.task]
    for name in run_list:
        out_file = out_dir / f"{name}.json"
        if out_file.exists() and not c.force:
            print(f"[SKIP] {out_file.name} exists", flush=True)
            continue
        t0 = time.time()
        print(f"\n=== Running diagnostic task: {name} ===", flush=True)
        res = TASKS[name]()
        res["_seconds"] = round(time.time() - t0, 1)
        out_file.write_text(json.dumps(res, indent=2))
        print(f"=== Saved {out_file} ({res['_seconds']}s) ===", flush=True)


if __name__ == "__main__":
    main()
