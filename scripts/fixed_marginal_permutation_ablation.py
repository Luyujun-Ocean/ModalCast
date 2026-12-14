#!/usr/bin/env python3
"""Exact fixed-marginal rank/member permutation ablation on trained ModalCast checkpoints.

Preserves the exact set of M=16 daily SST member values at every (issue_date, day, reef_cell)
while breaking:
  - original: intact ModalCast spatiotemporal coherence
  - time_shuffled: same random permutation across all cells at each day s (space preserved, time broken)
  - space_shuffled: independent random permutation per cell applied across all days (time preserved, space broken)
  - full_shuffled: independent random permutation per (day, cell) (both time and space broken)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train as T  # noqa: E402
from coral.data import RegionData  # noqa: E402
from coral.metrics import DHW_WINDOW, forecast_dhw  # noqa: E402


def fair_crps_torch(ens: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
    """ens: [B, M, ...], obs: [B, ...] -> [...] per-sample fair CRPS."""
    M = ens.shape[1]
    term1 = (ens - obs.unsqueeze(1)).abs().mean(dim=1)
    # pairwise |u_m - u_m'|
    diff = (ens.unsqueeze(2) - ens.unsqueeze(1)).abs().sum(dim=(1, 2))
    term2 = diff / (2.0 * M * (M - 1))
    return term1 - term2


def eval_variant(d_m: torch.Tensor, d_obs: torch.Tensor) -> dict[str, list[float]]:
    """d_m: [B, M, L, R], d_obs: [B, L, R] -> accumulated sums for exact pooling over B."""
    B, M, L, R = d_m.shape
    d_mean = d_m.mean(dim=1)  # [B, L, R]
    d_var = d_m.var(dim=1, unbiased=True)  # [B, L, R]
    se = (d_mean - d_obs) ** 2  # [B, L, R]
    crps = fair_crps_torch(d_m, d_obs)  # [B, L, R]
    p4 = (d_m >= 4.0).float().mean(dim=1)
    p8 = (d_m >= 8.0).float().mean(dim=1)
    o4 = (d_obs >= 4.0).float()
    o8 = (d_obs >= 8.0).float()
    bs4 = (p4 - o4) ** 2
    bs8 = (p8 - o8) ** 2

    # Regional alert-area fraction (DHW >= 4)
    a4_m = (d_m >= 4.0).float().mean(dim=3)  # [B, M, L]
    a4_obs = (d_obs >= 4.0).float().mean(dim=2)  # [B, L]
    a4_crps = fair_crps_torch(a4_m, a4_obs)  # [B, L]
    a4_se = (a4_m.mean(dim=1) - a4_obs) ** 2  # [B, L]
    a4_var = a4_m.var(dim=1, unbiased=True)  # [B, L]

    return {
        "n_cells": int(B * R),
        "n_days": int(B),
        "se_sum": se.sum(dim=(0, 2)).cpu().numpy(),
        "var_sum": d_var.sum(dim=(0, 2)).cpu().numpy(),
        "crps_sum": crps.sum(dim=(0, 2)).cpu().numpy(),
        "bs4_sum": bs4.sum(dim=(0, 2)).cpu().numpy(),
        "bs8_sum": bs8.sum(dim=(0, 2)).cpu().numpy(),
        "a4_crps_sum": a4_crps.sum(dim=0).cpu().numpy(),
        "a4_se_sum": a4_se.sum(dim=0).cpu().numpy(),
        "a4_var_sum": a4_var.sum(dim=0).cpu().numpy(),
    }


def permute_members(mem_r: torch.Tensor, mode: str, perm_gen: torch.Generator) -> torch.Tensor:
    """mem_r: [B, M, S, R]. Returns tensor with identical per-(b,s,r) multiset of M values."""
    if mode == "original":
        return mem_r
    B, M, S, R = mem_r.shape
    dev = mem_r.device
    if mode == "time_shuffled":
        # Same permutation across all R cells for each (b, s) -> preserves spatial corr, breaks temporal corr
        idx = torch.rand((B, M, S, 1), generator=perm_gen, device=dev).argsort(dim=1).expand(B, M, S, R)
    elif mode == "space_shuffled":
        # Independent permutation per (b, r), constant across S -> preserves temporal corr, breaks spatial corr
        idx = torch.rand((B, M, 1, R), generator=perm_gen, device=dev).argsort(dim=1).expand(B, M, S, R)
    elif mode == "full_shuffled":
        # Independent permutation per (b, s, r) -> breaks both temporal and spatial corr
        idx = torch.rand((B, M, S, R), generator=perm_gen, device=dev).argsort(dim=1)
    else:
        raise ValueError(mode)
    return torch.gather(mem_r, dim=1, index=idx)


def main():
    t0 = time.time()
    regions = ["SCS", "CT", "GBR", "CAR"]
    seeds = [2026, 2027, 2028]
    modes = ["original", "space_shuffled", "time_shuffled", "full_shuffled"]
    results = {m: {reg: [] for reg in regions} for m in modes}
    max_marginal_diff = 0.0

    for reg in regions:
        for seed in seeds:
            stem = f"eaai_itransformer_L84_S84_anom_crps_seed{seed}_smd16_lr0.001_wd0_doNone_dm256"
            rec_path = ROOT / "results" / reg / f"{stem}.json"
            ckpt_path = ROOT / "checkpoints" / reg / f"{stem}.pt"
            rec = json.loads(rec_path.read_text(encoding="utf-8"))
            a = argparse.Namespace(**{**vars(T.parse_defaults()), **rec["args"]})
            a.eval_members = 16

            d = RegionData(reg, a.seq_len, a.pred_len, norm=a.norm, test_stride=1,
                           drop_drivers=("ROMI1", "ROMI2") if a.no_mjo else ())
            model = T.build_model(a, d).cuda()
            model.load_state_dict(torch.load(ckpt_path, map_location="cuda"))
            model.eval()

            gen = torch.Generator(device="cuda").manual_seed(777)
            perm_gen = torch.Generator(device="cuda").manual_seed(12345 + seed)

            reef = T.reef_mask(d)
            reef_idx = torch.nonzero(reef).squeeze(1)
            mmm_r = d.mmm_t[reef_idx]
            leads = [28, 56, 84]
            li = torch.as_tensor([h - 1 for h in leads], device="cuda")

            acc = {m: None for m in modes}
            with torch.no_grad():
                for starts in d.iterate("test", 16, shuffle=False):
                    members = T.forecast_ensemble(a, d, model, starts, gen)  # [B, M, S, N]
                    mem_r = members[:, :, :, reef_idx]  # [B, M, S, R]
                    true_r = d.truth_degc(starts)[:, :, reef_idx]
                    hist_r = d.observed_history(starts, DHW_WINDOW)[:, :, reef_idx]
                    d_obs = forecast_dhw(hist_r, true_r, mmm_r)[:, li]  # [B, L, R]

                    # Verify exact marginal preservation on first batch
                    orig_sorted = mem_r.sort(dim=1).values
                    for m in modes:
                        mp = permute_members(mem_r, m, perm_gen)
                        if acc[m] is None:
                            diff = float((mp.sort(dim=1).values - orig_sorted).abs().max().item())
                            max_marginal_diff = max(max_marginal_diff, diff)
                        d_m = torch.stack([forecast_dhw(hist_r, mp[:, k], mmm_r)[:, li] for k in range(mp.shape[1])], dim=1)
                        st = eval_variant(d_m, d_obs)
                        if acc[m] is None:
                            acc[m] = st
                        else:
                            for k in st:
                                acc[m][k] = acc[m][k] + st[k]

            for m in modes:
                s = acc[m]
                nc, nd = s["n_cells"], s["n_days"]
                rmse = np.sqrt(s["se_sum"] / nc)
                spread = np.sqrt(s["var_sum"] / nc)
                crps = s["crps_sum"] / nc
                bs4 = s["bs4_sum"] / nc
                bs8 = s["bs8_sum"] / nc
                a4_crps = s["a4_crps_sum"] / nd
                a4_rmse = np.sqrt(s["a4_se_sum"] / nd)
                a4_spread = np.sqrt(s["a4_var_sum"] / nd)
                results[m][reg].append({
                    "seed": seed,
                    "crps_28": float(crps[0]), "crps_56": float(crps[1]), "crps_84": float(crps[2]),
                    "rmse_84": float(rmse[2]),
                    "ssr_84": float(spread[2] / rmse[2]),
                    "bs4_84": float(bs4[2]),
                    "bs8_84": float(bs8[2]),
                    "area_crps_84": float(a4_crps[2]),
                    "area_ssr_84": float(a4_spread[2] / a4_rmse[2]),
                })
            print(f"[{time.time()-t0:.1f}s] {reg} seed={seed} orig_crps84={results['original'][reg][-1]['crps_84']:.4f} "
                  f"space_shuf_area={results['space_shuffled'][reg][-1]['area_crps_84']:.4f} "
                  f"time_shuf_crps84={results['time_shuffled'][reg][-1]['crps_84']:.4f}", flush=True)

    summary = {}
    for m in modes:
        keys = ["crps_28", "crps_56", "crps_84", "rmse_84", "ssr_84", "bs4_84", "bs8_84", "area_crps_84", "area_ssr_84"]
        reg_means = {reg: {k: float(np.mean([r[k] for r in results[m][reg]])) for k in keys} for reg in regions}
        four_reg = {k: float(np.mean([reg_means[reg][k] for reg in regions])) for k in keys}
        summary[m] = {"four_region_mean": four_reg, "by_region": reg_means}

    out = {"max_marginal_diff": max_marginal_diff, "summary": summary, "runs": results}
    dest = ROOT / "output" / "pdf" / "ModalCast_TGRS_v3" / "final_review_20261207" / "fixed_marginal_permutation.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== FOUR-REGION 3-SEED SUMMARY (max_marginal_diff =", max_marginal_diff, ") ===")
    for m in modes:
        f = summary[m]["four_region_mean"]
        print(f"{m:16s}: CRPS(28/56/84)={f['crps_28']:.3f}/{f['crps_56']:.3f}/{f['crps_84']:.3f}  "
              f"BS4={f['bs4_84']*100:.2f}  RMSE={f['rmse_84']:.3f}  SSR={f['ssr_84']:.2f}  "
              f"AreaCRPS={f['area_crps_84']:.4f}  AreaSSR={f['area_ssr_84']:.2f}")


if __name__ == "__main__":
    main()
