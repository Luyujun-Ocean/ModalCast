#!/usr/bin/env python3
"""Comprehensive quantitative analyses for the ModalCast IEEE TGRS upgrade.

100% real checkpoints, cached test-set exports, CRW v5 operational outlooks, and Reef Check surveys:
  1. Geophysical interpretability of learned ocean modes (4 regions x 3 seeds = 12 ModalCast checkpoints)
  2. 2024 Great Barrier Reef 4th global bleaching event: 4-panel hook maps + SST/DHW trajectories + pre-onset plumes
  3. True Deep Ensemble benchmarks (3-seed homogeneous iTransformer & 12-model 4-backbone heterogeneous ensemble)
  4. Ecological validation across bleaching severity tiers (>0%, >=10%, >=20%, >30%) vs NOAA CRW Outlook

Outputs -> results/tgrs_upgrade/
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import train as T  # noqa: E402
import eaai_analysis as A  # noqa: E402
import auc_bootstrap as AB  # noqa: E402
import crw_outlook as CW  # noqa: E402
from coral.data import RegionData  # noqa: E402
from coral.metrics import DHW_WINDOW, fair_crps, forecast_dhw  # noqa: E402

OUT = ROOT / "results" / "tgrs_upgrade"
OUT.mkdir(parents=True, exist_ok=True)

REGIONS = ("SCS", "CT", "GBR", "CAR")
SEEDS = (2026, 2027, 2028)
LEADS = (28, 56, 84)


def build_modalcast_args(region: str, seed: int, noise: str = "modal", decoder: str = "modal", loss: str = "crps"):
    a = T.parse_defaults()
    a.region = region
    a.model = "itransformer"
    a.seq_len = 84
    a.pred_len = 84
    a.norm = "anom"
    a.loss = loss
    a.seed = seed
    a.d_model = 256
    a.lr = 1e-3
    a.wd = 0.0
    a.modes = 16
    a.noise_scale = 4
    a.decoder = decoder
    a.noise = noise
    a.members = 8 if decoder != "none" else 0
    a.eval_members = 16 if decoder != "none" else 0
    return a


# ==============================================================================
# 1. Learned Ocean Modes Interpretability
# ==============================================================================
def run_modes_analysis():
    print("=== [1/4] Extracting learned physical modes across 4 regions x 3 seeds ===", flush=True)
    tau_init = np.exp(np.linspace(np.log(2.0), np.log(400.0), 16))
    mode_rows = []
    spatial_maps = {}

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for reg in REGIONS:
        d = RegionData(reg, 84, 84, norm="anom", device=dev, test_stride=7)
        reef = T.reef_mask(d).cpu().numpy()
        starts_test = d.splits["test"].starts  # weekly stride across 2016-2025 (~510 issue dates)

        reg_alpha = []
        reg_slow_var = []
        reg_fast_var = []

        for seed in SEEDS:
            a = build_modalcast_args(reg, seed, noise="modal", decoder="modal", loss="crps")
            ckpt = ROOT / "checkpoints" / reg / f"eaai_itransformer_L84_S84_anom_crps_seed{seed}_smd16_lr0.001_wd0_doNone_dm256.pt"
            model = T.build_model(a, d).to(dev)
            model.load_state_dict(torch.load(ckpt, map_location=dev))
            model.eval()

            tau_g = model.head.log_tau.detach().exp().cpu().numpy()     # [16] days
            om_g = model.head.omega.detach().cpu().numpy()              # [16] rad/d

            # Precompute exact squared bilinear interpolation weights W^2 [P, N] for independent coarse cells
            Hc, Wc, sc = model.noise.Hc, model.noise.Wc, model.noise.scale
            P_tot = Hc * Wc
            eye_c = torch.eye(P_tot, device=d.sst.device, dtype=torch.float32).view(P_tot, 1, Hc, Wc)
            W_up = F.interpolate(eye_c, size=(Hc * sc, Wc * sc), mode="bilinear", align_corners=False)[..., :d.H, :d.W]
            W2_oc = (W_up.reshape(P_tot, d.H * d.W)[:, d.ocean_idx]) ** 2   # [P, N]

            # Evaluate state-dependent quantities over test issue dates in batches
            var_k_28 = np.zeros(16, dtype=np.float64)
            var_k_56 = np.zeros(16, dtype=np.float64)
            var_k_84 = np.zeros(16, dtype=np.float64)
            var_k_warm = np.zeros(16, dtype=np.float64)
            var_k_cool = np.zeros(16, dtype=np.float64)
            n_warm, n_cool = 0, 0
            res_amp_k = np.zeros(16, dtype=np.float64)
            tau_mod_reef = np.zeros(16, dtype=np.float64)
            alpha_sum = np.zeros(d.N, dtype=np.float64)
            coarse_slow_sum = np.zeros(d.N, dtype=np.float64)
            coarse_fast_sum = np.zeros(d.N, dtype=np.float64)
            n_tot = 0

            with torch.no_grad():
                for i in range(0, len(starts_test), 32):
                    st = starts_test[i:i + 32]
                    x, _ = d.batch(st)
                    yb = model.base(x)                                              # [B, S, N]
                    state = torch.cat([x, yb], dim=1).transpose(1, 2).float()       # [B, N, L+S]
                    h = model.norm(model.embed(state) + model.geo(model.geo_f))     # [B, N, D]

                    # Modal residual amplitudes & modulated timescales
                    zr, zi = model.head.z0(h).float().chunk(2, dim=-1)              # [B, N, K]
                    z_mag = (zr ** 2 + zi ** 2).sqrt()                              # [B, N, K]
                    tau_nk, om_nk = model.head.timescales(h.float())                # [B, N, K]

                    # Coarse-grid stochastic forcing parameters
                    hc = model.noise.coarse(h.float())                              # [B, P, D]
                    sig = F.softplus(model.noise.sigma(hc))                         # [B, P, K]
                    cr, ci = model.noise.coef(hc).chunk(2, dim=-1)                  # [B, P, K]
                    c2 = cr ** 2 + ci ** 2                                          # [B, P, K]
                    alpha = F.softplus(model.noise.amp(h.float())).squeeze(-1)      # [B, N]

                    # Exact stationary / lead-s variance per mode before upsampling: 0.5 * |c|^2 * sigma^2 * (1 - e^{-2s/tau}) / (1 - e^{-2/tau})
                    tau_t = model.head.log_tau.exp().view(1, 1, -1)                 # [1, 1, K]
                    denom = (1.0 - torch.exp(-2.0 / tau_t)).clamp_min(1e-8)
                    base_v = 0.5 * c2 * (sig ** 2) / denom                          # [B, P, K]
                    v28 = base_v * (1.0 - torch.exp(-2.0 * 28.0 / tau_t))
                    v56 = base_v * (1.0 - torch.exp(-2.0 * 56.0 / tau_t))
                    v84 = base_v * (1.0 - torch.exp(-2.0 * 84.0 / tau_t))

                    B = x.shape[0]
                    # Native ocean-grid physical SST variance share (degC^2): propagate coarse variance via W^2, alpha^2, and scale^2
                    oc_scale2 = (alpha ** 2) * (d.scale.unsqueeze(0) ** 2)          # [B, N]
                    g_bp = (oc_scale2 @ W2_oc.T) / float(len(d.ocean_idx))          # [B, P]
                    v28_oc = (v28 * g_bp.unsqueeze(-1)).sum(1)                      # [B, K] mean degC^2 across ocean cells
                    v56_oc = (v56 * g_bp.unsqueeze(-1)).sum(1)
                    v84_oc = (v84 * g_bp.unsqueeze(-1)).sum(1)
                    var_k_28 += v28_oc.sum(0).cpu().numpy()
                    var_k_56 += v56_oc.sum(0).cpu().numpy()
                    var_k_84 += v84_oc.sum(0).cpu().numpy()

                    # Warm vs cool initial reef anomaly states (native ocean-grid degC^2)
                    init_anom = x[:, -14:, reef].mean((1, 2))                       # [B]
                    w_mask = init_anom > 0.5
                    c_mask = init_anom < -0.2
                    if w_mask.any():
                        var_k_warm += v84_oc[w_mask].sum(0).cpu().numpy()
                        n_warm += int(w_mask.sum())
                    if c_mask.any():
                        var_k_cool += v84_oc[c_mask].sum(0).cpu().numpy()
                        n_cool += int(c_mask.sum())

                    res_amp_k += z_mag[:, reef].mean(1).sum(0).cpu().numpy()
                    tau_mod_reef += tau_nk[:, reef].mean(1).sum(0).cpu().numpy()
                    alpha_sum += (alpha * d.scale.unsqueeze(0)).sum(0).cpu().numpy()

                    # Upsample slow (tau >= 30d) vs fast (tau < 30d) std to native ocean grid in degC
                    # Independent coarse cells propagate variance via squared bilinear weights: Var(sum_p w_np U_p) = sum_p w_np^2 Var(U_p)
                    slow_mask = (model.head.log_tau.exp() >= 30.0).float().view(1, 1, -1)
                    v_slow_p = (v84 * slow_mask).sum(-1)                            # [B, P]
                    v_fast_p = (v84 * (1.0 - slow_mask)).sum(-1)                    # [B, P]
                    for vp, acc in ((v_slow_p, coarse_slow_sum), (v_fast_p, coarse_fast_sum)):
                        v_oc = (vp @ W2_oc).clamp_min(0.0).sqrt()                   # [B, N]
                        u_oc = v_oc * alpha * d.scale.unsqueeze(0)
                        acc += u_oc.sum(0).cpu().numpy()

                    n_tot += B

            var_k_28 /= n_tot
            var_k_56 /= n_tot
            var_k_84 /= n_tot
            share_84 = var_k_84 / max(var_k_84.sum(), 1e-12)
            for k in range(16):
                period = (2.0 * np.pi / abs(om_g[k])) if abs(om_g[k]) > 1e-4 else np.inf
                regime = "Synoptic (<14 d)" if tau_g[k] < 14.0 else ("Intraseasonal (14-60 d)" if tau_g[k] < 60.0 else "Seasonal (>=60 d)")
                mode_rows.append(dict(
                    region=reg, seed=seed, mode_idx=k,
                    tau_init=float(tau_init[k]), tau_global=float(tau_g[k]),
                    tau_reef_mean=float(tau_mod_reef[k] / n_tot),
                    omega_rad_d=float(om_g[k]), period_d=float(period),
                    regime=regime,
                    var28=float(var_k_28[k]), var56=float(var_k_56[k]), var84=float(var_k_84[k]),
                    var84_share=float(share_84[k]),
                    var84_warm=float(var_k_warm[k] / max(n_warm, 1)),
                    var84_cool=float(var_k_cool[k] / max(n_cool, 1)),
                    res_amp_reef=float(res_amp_k[k] / n_tot),
                ))

            reg_alpha.append(alpha_sum / n_tot)
            reg_slow_var.append(coarse_slow_sum / n_tot)
            reg_fast_var.append(coarse_fast_sum / n_tot)
            del model
            torch.cuda.empty_cache()

        spatial_maps[f"{reg}_lat"] = np.asarray(d.lat)
        spatial_maps[f"{reg}_lon"] = np.asarray(d.lon)
        spatial_maps[f"{reg}_ocean_idx"] = d.ocean_idx
        spatial_maps[f"{reg}_H"] = d.H
        spatial_maps[f"{reg}_W"] = d.W
        spatial_maps[f"{reg}_reef"] = reef
        spatial_maps[f"{reg}_alpha_degc"] = np.mean(reg_alpha, axis=0)
        spatial_maps[f"{reg}_slow_sd_degc"] = np.mean(reg_slow_var, axis=0)
        spatial_maps[f"{reg}_fast_sd_degc"] = np.mean(reg_fast_var, axis=0)
        del d
        torch.cuda.empty_cache()

    df_modes = pd.DataFrame(mode_rows)
    df_modes.to_csv(OUT / "learned_modes.csv", index=False)
    np.savez_compressed(OUT / "modes_spatial.npz", **spatial_maps)

    # Summary by timescale regime
    reg_sum = df_modes.groupby(["region", "regime"])["var84_share"].sum().unstack(fill_value=0.0) / 3.0 * 100.0
    overall_sum = df_modes.groupby("regime")["var84_share"].sum() / 12.0 * 100.0
    warm_ratio = (df_modes.groupby(["region", "seed"])["var84_warm"].sum() /
                  df_modes.groupby(["region", "seed"])["var84_cool"].sum())

    md_lines = [
        "# Learned Ocean Modes Interpretability Summary\n",
        "## 84-day Stochastic Variance Share (%) by Physical Timescale Regime\n",
        reg_sum.round(1).to_markdown(),
        "\n### Four-region mean variance share (%):\n",
        overall_sum.round(1).to_markdown(),
        f"\n### Warm vs Cool State Variance Ratio (mean across regions/seeds): {warm_ratio.mean():.3f} "
        f"(by region: {warm_ratio.groupby('region').mean().round(3).to_dict()})\n",
        "\n### Mode tau range across all 12 runs:\n",
        f"Min learned tau: {df_modes.tau_global.min():.2f} d, Max learned tau: {df_modes.tau_global.max():.2f} d\n",
        f"Mean oscillation periods of top-5 variance modes per run (median): "
        f"{df_modes.sort_values('var84_share', ascending=False).groupby(['region','seed']).head(5)['period_d'].median():.1f} d\n",
    ]
    (OUT / "modes_report.md").write_text("\n".join(md_lines), encoding="utf-8")
    print("\n".join(md_lines), flush=True)


# ==============================================================================
# 2. 2024 GBR Hook (Fig. 1) + Pre-Onset Lead-Time Plumes
# ==============================================================================
def run_gbr2024_case():
    print("=== [2/4] Computing 2024 GBR 4th Global Bleaching hook fields & pre-onset plumes ===", flush=True)
    reg = "GBR"
    d = RegionData(reg, 84, 84, norm="anom", device="cuda", test_stride=1)
    reef = T.reef_mask(d).cpu().numpy()

    # Load existing fig1_maps.npz for PiFormer reference so exact consistency is preserved
    z_orig = np.load(ROOT / "results" / "diagnostics" / "fig1_maps.npz")
    piformer_map = z_orig["PiFormer"]
    cell = int(z_orig["cell"])  # exact peak observed reef cell on 2024-01-01 + 84d

    # Load 3 seeds of ModalCast, w/o coherent forcing (gaussnoise), and Point iTransformer
    models_mc, models_gn, models_pt = [], [], []
    for seed in SEEDS:
        a_mc = build_modalcast_args(reg, seed, noise="modal", decoder="modal", loss="crps")
        m_mc = T.build_model(a_mc, d).cuda()
        m_mc.load_state_dict(torch.load(ROOT / "checkpoints" / reg /
            f"eaai_itransformer_L84_S84_anom_crps_seed{seed}_smd16_lr0.001_wd0_doNone_dm256.pt", map_location="cuda"))
        m_mc.eval()
        models_mc.append(m_mc)

        a_gn = build_modalcast_args(reg, seed, noise="gauss", decoder="modal", loss="crps")
        m_gn = T.build_model(a_gn, d).cuda()
        m_gn.load_state_dict(torch.load(ROOT / "checkpoints" / reg /
            f"eaai_itransformer_L84_S84_anom_crps_seed{seed}_smd16_gaussnoise_lr0.001_wd0_doNone_dm256.pt", map_location="cuda"))
        m_gn.eval()
        models_gn.append(m_gn)

        a_pt = build_modalcast_args(reg, seed, noise="none", decoder="none", loss="stress")
        m_pt = T.build_model(a_pt, d).cuda()
        m_pt.load_state_dict(torch.load(ROOT / "checkpoints" / reg /
            f"eaai_itransformer_L84_S84_anom_stress_seed{seed}_lr0.001_wd0_doNone_dm256.pt", map_location="cuda"))
        m_pt.eval()
        models_pt.append(m_pt)

    def eval_issue(issue_str: str):
        # s0 is index of first forecast day t0 + 1
        s0 = int(np.searchsorted(d.dates.values, np.datetime64(issue_str))) + 1
        st = torch.as_tensor([s0], device="cuda")
        with torch.no_grad():
            hist = d.observed_history(st, DHW_WINDOW)                 # [1, 84, N]
            truth = d.truth_degc(st)                                  # [1, 84, N]
            obs_dhw = forecast_dhw(hist, truth, d.mmm_t)[0].cpu().numpy()  # [84, N]
            x, _ = d.batch(st)

            mc_dhw_seeds, mc_md_seeds, mc_sst_m0, mc_dhw_m0 = [], [], None, None
            gn_dhw_seeds, gn_sst_m0, gn_dhw_m0 = [], None, None
            pt_dhw_seeds, pt_sst_seeds = [], []

            for si, (m_mc, m_gn, m_pt) in enumerate(zip(models_mc, models_gn, models_pt)):
                gen1 = torch.Generator(device="cuda").manual_seed(777 + si)
                mem_mc = T.members_degc(d, m_mc(x, n_members=16, generator=gen1), st)[0]   # [16, 84, N]
                dhw_mc = torch.stack([forecast_dhw(hist, mem_mc[m:m + 1], d.mmm_t)[0] for m in range(16)])  # [16, 84, N]
                dhw_mc_md = forecast_dhw(hist, mem_mc.mean(0, keepdim=True), d.mmm_t)[0]   # [84, N]
                mc_dhw_seeds.append(dhw_mc.cpu().numpy())
                mc_md_seeds.append(dhw_mc_md.cpu().numpy())
                if si == 0:
                    mc_sst_m0 = mem_mc.cpu().numpy()
                    mc_dhw_m0 = dhw_mc.cpu().numpy()

                gen2 = torch.Generator(device="cuda").manual_seed(777 + si)
                mem_gn = T.members_degc(d, m_gn(x, n_members=16, generator=gen2), st)[0]
                dhw_gn = torch.stack([forecast_dhw(hist, mem_gn[m:m + 1], d.mmm_t)[0] for m in range(16)])
                gn_dhw_seeds.append(dhw_gn.cpu().numpy())
                if si == 0:
                    gn_sst_m0 = mem_gn.cpu().numpy()
                    gn_dhw_m0 = dhw_gn.cpu().numpy()

                pred_pt = d.to_degc(m_pt(x), st)                                           # [1, 84, N]
                dhw_pt = forecast_dhw(hist, pred_pt, d.mmm_t)[0]                           # [84, N]
                pt_dhw_seeds.append(dhw_pt.cpu().numpy())
                pt_sst_seeds.append(pred_pt[0].cpu().numpy())

            return dict(
                s0=s0,
                obs_sst=truth[0].cpu().numpy(),
                hist_sst=hist[0].cpu().numpy(),
                obs_dhw=obs_dhw,
                mc_dhw_all=np.stack(mc_dhw_seeds),     # [3, 16, 84, N]
                mc_md_all=np.stack(mc_md_seeds),       # [3, 84, N]
                gn_dhw_all=np.stack(gn_dhw_seeds),     # [3, 16, 84, N]
                pt_dhw_all=np.stack(pt_dhw_seeds),     # [3, 84, N]
                pt_sst_all=np.stack(pt_sst_seeds),     # [3, 84, N]
                mc_sst_seed0=mc_sst_m0,                # [16, 84, N]
                gn_sst_seed0=gn_sst_m0,                # [16, 84, N]
                mc_dhw_seed0=mc_dhw_m0,                # [16, 84, N]
                gn_dhw_seed0=gn_dhw_m0,                # [16, 84, N]
            )

    # Evaluate main hook issue date (2024-01-01) and three pre-onset milestones
    res_jan01 = eval_issue("2024-01-01")
    milestones = ["2023-12-10", "2024-01-01", "2024-01-20"]
    plumes = {ms: eval_issue(ms) for ms in milestones}

    # Continuous observed GBR reef-mean DHW and Alert Level 1 fraction from 2023-11-15 to 2024-05-15
    t_start = int(np.searchsorted(d.dates.values, np.datetime64("2023-11-15")))
    t_end = int(np.searchsorted(d.dates.values, np.datetime64("2024-05-15")))
    obs_dates = d.dates.values[t_start:t_end + 1].astype("datetime64[D]")
    with torch.no_grad():
        seq = d.sst[t_start - 83:t_end + 1] - d.mmm_t
        hs = torch.where(seq >= 1.0, seq, torch.zeros_like(seq))
        c = torch.cumsum(torch.cat([torch.zeros((1, d.N), device="cuda"), hs], 0), 0)
        idx = torch.arange(84, 84 + len(obs_dates), device="cuda")
        dhw_full = ((c[idx] - c[idx - 84]) / 7.0).cpu().numpy()  # [T_win, N]

    save_dict = dict(
        lat=np.asarray(d.lat), lon=np.asarray(d.lon), ocean_idx=d.ocean_idx,
        H=d.H, W=d.W, reef=reef, cell=cell, mmm=d.mmm,
        # 2024-01-01 84-day spatial maps (3-seed means or seed 2026 member 0)
        map_obs=res_jan01["obs_dhw"][83],
        map_piformer=piformer_map,
        map_pt_itr=res_jan01["pt_dhw_all"].mean(0)[83],
        map_mc_meandec=res_jan01["mc_md_all"].mean(0)[83],
        map_mc_exp=res_jan01["mc_dhw_all"].mean((0, 1))[83],
        map_mc_p4=(res_jan01["mc_dhw_all"][:, :, 83] >= 4.0).mean((0, 1)),
        map_mc_p8=(res_jan01["mc_dhw_all"][:, :, 83] >= 8.0).mean((0, 1)),
        map_gn_exp=res_jan01["gn_dhw_all"].mean((0, 1))[83],
        map_gn_p4=(res_jan01["gn_dhw_all"][:, :, 83] >= 4.0).mean((0, 1)),
        map_mc_m0=res_jan01["mc_dhw_seed0"][0, 83],
        map_gn_m0=res_jan01["gn_dhw_seed0"][0, 83],
        # Peak cell trajectories for 2024-01-01
        cell_hist_sst=res_jan01["hist_sst"][:, cell],
        cell_obs_sst=res_jan01["obs_sst"][:, cell],
        cell_pt_sst=res_jan01["pt_sst_all"].mean(0)[:, cell],
        cell_mc_sst_m=res_jan01["mc_sst_seed0"][:, :, cell],
        cell_gn_sst_m=res_jan01["gn_sst_seed0"][:, :, cell],
        cell_obs_dhw=res_jan01["obs_dhw"][:, cell],
        cell_mc_dhw_m=res_jan01["mc_dhw_seed0"][:, :, cell],
        cell_gn_dhw_m=res_jan01["gn_dhw_seed0"][:, :, cell],
        cell_pt_dhw=res_jan01["pt_dhw_all"].mean(0)[:, cell],
        # Continuous GBR observed timeline
        timeline_dates=obs_dates.astype(str),
        timeline_reef_dhw=dhw_full[:, reef].mean(1),
        timeline_reef_al1=(dhw_full[:, reef] >= 4.0).mean(1),
        timeline_reef_al2=(dhw_full[:, reef] >= 8.0).mean(1),
        timeline_cell_dhw=dhw_full[:, cell],
    )
    for k_i, ms in enumerate(milestones):
        r = plumes[ms]
        target_dates = d.dates.values[r["s0"]:r["s0"] + 84].astype("datetime64[D]").astype(str)
        save_dict[f"ms{k_i}_issue"] = ms
        save_dict[f"ms{k_i}_dates"] = target_dates
        # Reef-mean DHW per member [16, 84] (3-seed mean per member slot or all 48 members [48, 84])
        all48_mc = r["mc_dhw_all"][:, :, :, reef].mean(-1).reshape(48, 84)
        all48_gn = r["gn_dhw_all"][:, :, :, reef].mean(-1).reshape(48, 84)
        save_dict[f"ms{k_i}_mc_reef_dhw_m"] = r["mc_dhw_seed0"][:, :, reef].mean(-1)   # [16, 84] seed 2026
        save_dict[f"ms{k_i}_mc_reef_dhw_48"] = all48_mc
        save_dict[f"ms{k_i}_gn_reef_dhw_m"] = r["gn_dhw_seed0"][:, :, reef].mean(-1)
        save_dict[f"ms{k_i}_gn_reef_dhw_48"] = all48_gn
        save_dict[f"ms{k_i}_pt_reef_dhw"] = r["pt_dhw_all"][:, :, reef].mean((0, 2))
        save_dict[f"ms{k_i}_mc_reef_al1_m"] = (r["mc_dhw_seed0"][:, :, reef] >= 4.0).mean(-1)
        save_dict[f"ms{k_i}_mc_p4_mean"] = (r["mc_dhw_all"][:, :, :, reef] >= 4.0).mean((0, 1, 3))
        save_dict[f"ms{k_i}_gn_p4_mean"] = (r["gn_dhw_all"][:, :, :, reef] >= 4.0).mean((0, 1, 3))
        save_dict[f"ms{k_i}_pt_p4_mean"] = (r["pt_dhw_all"][:, :, reef] >= 4.0).mean((0, 2))

    np.savez_compressed(OUT / "gbr2024_hook_and_plume.npz", **save_dict)
    print(f"GBR 2024-01-01 84d reef means -> Obs: {save_dict['map_obs'][reef].mean():.2f}, "
          f"PiFormer: {piformer_map[reef].mean():.2f}, Point iTr: {save_dict['map_pt_itr'][reef].mean():.2f}, "
          f"Mean-dec: {save_dict['map_mc_meandec'][reef].mean():.2f}, "
          f"ModalCast exp: {save_dict['map_mc_exp'][reef].mean():.2f}", flush=True)

    for m in models_mc + models_gn + models_pt:
        del m
    del d
    torch.cuda.empty_cache()


# ==============================================================================
# 3. True Deep Ensemble Benchmarks (3-seed homogeneous & 12-model multi-arch)
# ==============================================================================
def fair_crps_np(ens: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """Exact fair CRPS on numpy arrays: ens [I, M, ...], obs [I, ...] -> [I, ...]."""
    M = ens.shape[1]
    t1 = np.abs(ens - obs[:, None]).mean(1)
    x = np.sort(ens, axis=1)
    w = (2 * np.arange(1, M + 1, dtype=np.float64) - M - 1).reshape(1, M, *([1] * (ens.ndim - 2)))
    t2 = (x * w).sum(1) / (M * (M - 1))
    return t1 - t2


def run_deep_ensemble_benchmark():
    print("=== [3/4] Evaluating 3-seed & 12-model Multi-Architecture Deep Ensembles ===", flush=True)
    pt_patterns = {
        "itransformer": "rev_pt_eaai_itransformer_L84_S84_anom_stress_seed{s}_lr0.001_wd0_doNone_dm256.npz",
        "timesnet": None,
        "timemixer": None,
        "softs": None,
    }
    w_boot = A.weights()  # [1000, 3570] exact paired moving-block bootstrap weights of the paper!
    thr = np.round(np.r_[0.01, np.arange(1, 65) / 64], 6)

    per_reg = {k: {} for k in ("mc", "de3", "de12", "mcdrop", "tokn")}
    for reg in REGIONS:
        # Load ModalCast from paper cache
        per_reg["mc"][reg] = {
            "crps": A.per_issue(reg, "full", "crps"),
            "b4": A.per_issue(reg, "full", "b4"),
            "b8": A.per_issue(reg, "full", "b8"),
            "se": A.per_issue(reg, "full", "se"),
            "var": A.per_issue(reg, "full", "var"),
            "area4": A.per_issue(reg, "full", "area4_crps"),
        }
        for bname in ("mcdrop", "tokn"):
            per_reg[bname][reg] = {
                "crps": A.per_issue(reg, bname, "crps"),
                "b4": A.per_issue(reg, bname, "b4"),
                "b8": A.per_issue(reg, bname, "b8"),
                "se": A.per_issue(reg, bname, "se"),
                "var": A.per_issue(reg, bname, "var"),
                "area4": A.per_issue(reg, bname, "area4_crps"),
            }

        # Load 3 seeds of iTransformer point forecasts -> 3-member Deep Ensemble
        itr_files = [ROOT / "exports" / reg / pt_patterns["itransformer"].format(s=s) for s in SEEDS]
        zs_itr = [np.load(f) for f in itr_files]
        obs = zs_itr[0]["dhw_obs"].astype(np.float64)                          # [I, 3, C]
        ens3 = np.stack([z["dhw_fc"].astype(np.float64) for z in zs_itr], 1)   # [I, 3_mem, 3_lead, C]

        # Load all 4 backbones x 3 seeds = 12-member Multi-Architecture Deep Ensemble
        all12 = list(zs_itr)
        for bb in ("timesnet", "timemixer", "softs"):
            fs = sorted((ROOT / "exports" / reg).glob(f"rev_pt_eaai_{bb}_L84_S84_anom_stress_seed*.npz"))
            assert len(fs) == 3, f"{reg} {bb}: {fs}"
            all12.extend([np.load(f) for f in fs])
        ens12 = np.stack([z["dhw_fc"].astype(np.float64) for z in all12], 1)   # [I, 12_mem, 3_lead, C]

        for tag, ens in (("de3", ens3), ("de12", ens12)):
            M = ens.shape[1]
            crps_i = np.nanmean(fair_crps_np(ens, obs), axis=-1)               # [I, 3]
            mean_fc = ens.mean(1)                                              # [I, 3, C]
            se_i = np.nanmean((mean_fc - obs) ** 2, axis=-1)                   # [I, 3]
            var_i = np.nanmean(ens.var(1, ddof=1), axis=-1)                    # [I, 3] unbiased sample variance
            p4 = (ens >= 4.0).mean(1)
            p8 = (ens >= 8.0).mean(1)
            b4_i = np.nanmean((p4 - (obs >= 4.0)) ** 2, axis=-1)
            b8_i = np.nanmean((p8 - (obs >= 8.0)) ** 2, axis=-1)
            area_m = (ens >= 4.0).mean(-1)                                     # [I, M, 3]
            area_o = (obs >= 4.0).mean(-1)                                     # [I, 3]
            area4_i = fair_crps_np(area_m, area_o)                             # [I, 3]
            # Contingency counts for REV
            ok = np.isfinite(obs) & np.isfinite(mean_fc)
            e4 = (obs >= 4.0) & ok
            ge4 = p4[..., None] >= thr - 1e-6
            hit4 = (ge4 & e4[..., None]).sum(2)
            fa4 = (ge4 & (ok & ~e4)[..., None]).sum(2)
            ev4 = e4.sum(2)
            n_ok = ok.sum(2)
            per_reg[tag][reg] = dict(crps=crps_i, b4=b4_i, b8=b8_i, se=se_i, var=var_i, area4=area4_i,
                                     hit4=hit4, fa4=fa4, ev4=ev4, n=n_ok)

    # Also compute REV at alpha=0.05 and max REV for de3 and de12
    alpha_grid = np.geomspace(0.01, 1.0, 101)
    idx_005 = int(np.argmin(np.abs(alpha_grid - 0.05)))

    def rev_scores(tag):
        H = sum(per_reg[tag][r]["hit4"].sum(0) for r in REGIONS).astype(float)   # [3, T]
        F_cnt = sum(per_reg[tag][r]["fa4"].sum(0) for r in REGIONS).astype(float)
        E = sum(per_reg[tag][r]["ev4"].sum(0) for r in REGIONS).astype(float)    # [3]
        N = sum(per_reg[tag][r]["n"].sum(0) for r in REGIONS).astype(float)      # [3]
        out_max, out_005 = [], []
        for li in range(3):
            hr = H[li] / N[li]
            far = F_cnt[li] / N[li]
            ob = E[li] / N[li]
            ef = alpha_grid[:, None] * (hr[None] + far[None]) + (ob - hr[None])
            ec = np.minimum(alpha_grid, ob)[:, None]
            ep = (alpha_grid * ob)[:, None]
            rev = ((ec - ef) / np.maximum(ec - ep, 1e-12)).max(axis=1)
            out_max.append(float(rev.max()))
            out_005.append(float(rev[idx_005]))
        return out_max, out_005

    rev_de3_max, rev_de3_005 = rev_scores("de3")
    rev_de12_max, rev_de12_005 = rev_scores("de12")

    rows = []
    for tag, label in (("mc", "ModalCast (1x pass, M=16)"),
                       ("de3", "Deep Ensemble (3x iTransformer)"),
                       ("de12", "Multi-Arch Deep Ensemble (12x, 4 backbones)"),
                       ("mcdrop", "MC dropout (16x passes)"),
                       ("tokn", "Token-noise CRPS ensemble")):
        for li, lead in enumerate(LEADS):
            crps_val = float(np.mean([per_reg[tag][r]["crps"][:, li].mean() for r in REGIONS]))
            b4_val = float(np.mean([per_reg[tag][r]["b4"][:, li].mean() for r in REGIONS])) * 100.0
            b8_val = float(np.mean([per_reg[tag][r]["b8"][:, li].mean() for r in REGIONS])) * 100.0
            rmse_val = float(np.mean([np.sqrt(per_reg[tag][r]["se"][:, li].mean()) for r in REGIONS]))
            ssr_val = float(np.mean([np.sqrt(per_reg[tag][r]["var"][:, li].mean()) /
                                     np.sqrt(per_reg[tag][r]["se"][:, li].mean()) for r in REGIONS]))
            area4_val = float(np.mean([per_reg[tag][r]["area4"][:, li].mean() for r in REGIONS]))

            # Paired bootstrap vs ModalCast on CRPS and BS4
            sig_crps, sig_b4 = False, False
            if tag != "mc":
                b_mc_c = np.mean([w_boot @ per_reg["mc"][r]["crps"][:, li] for r in REGIONS], 0)
                b_tg_c = np.mean([w_boot @ per_reg[tag][r]["crps"][:, li] for r in REGIONS], 0)
                lo_c, hi_c = np.percentile(b_mc_c / b_tg_c - 1.0, [2.5, 97.5])
                sig_crps = bool(hi_c < 0)

                b_mc_b = np.mean([w_boot @ per_reg["mc"][r]["b4"][:, li] for r in REGIONS], 0)
                b_tg_b = np.mean([w_boot @ per_reg[tag][r]["b4"][:, li] for r in REGIONS], 0)
                lo_b, hi_b = np.percentile(b_mc_b / b_tg_b - 1.0, [2.5, 97.5])
                sig_b4 = bool(hi_b < 0)

            rows.append(dict(
                model=label, tag=tag, lead=lead,
                crps=crps_val, sig_crps=sig_crps,
                brier4_x100=b4_val, sig_b4=sig_b4,
                brier8_x100=b8_val,
                rmse=rmse_val, ssr=ssr_val, area4_crps=area4_val,
                rev_max=(rev_de3_max[li] if tag == "de3" else rev_de12_max[li] if tag == "de12" else np.nan),
                rev_005=(rev_de3_005[li] if tag == "de3" else rev_de12_005[li] if tag == "de12" else np.nan),
            ))

    df_de = pd.DataFrame(rows)
    df_de.to_csv(OUT / "deep_ensemble_comparison.csv", index=False)
    md_de = "# Deep Ensemble Benchmark Comparison\n\n" + df_de.round(4).to_markdown(index=False)
    (OUT / "deep_ensemble_report.md").write_text(md_de, encoding="utf-8")
    print(md_de, flush=True)


# ==============================================================================
# 4. Reef Check Bleaching Severity Tiers vs NOAA CRW Outlook
# ==============================================================================
def run_reefcheck_severity():
    print("=== [4/4] Computing Reef Check ROC-AUC across bleaching severity tiers ===", flush=True)
    zc = np.load(ROOT / "results" / "crw" / "crw_baa.npz", allow_pickle=True)
    ics, week1 = zc["ic_dates"].astype("datetime64[D]"), zc["week1"].astype("datetime64[D]")
    P_crw = CW.p_alert1(zc["baa"])

    surveys = AB.load_surveys(0)
    tiers = [
        ("any (>0%)", 0.0, False),
        ("moderate+ (>=10%)", 10.0, True),
        ("substantial+ (>=20%)", 20.0, True),
        ("severe (>30%)", 30.0, False),
    ]

    rows = []
    pooled_records = {t[0]: [] for t in tiers}

    def load_dict(path):
        with np.load(path, allow_pickle=False) as zz:
            return {k: zz[k] for k in ("issue_dates", "leads", "reef_lat", "reef_lon", "dhw_obs", "dhw_fc", "p4")}

    for ri, r in enumerate(REGIONS):
        cols = np.flatnonzero(zc["region"] == r)
        mc_zs = [load_dict(ROOT / "exports" / r /
                 f"rev_ens_eaai_itransformer_L84_S84_anom_crps_seed{s}_smd16_lr0.001_wd0_doNone_dm256.npz")
                 for s in SEEDS]
        pt_zs = [load_dict(ROOT / "exports" / r /
                 f"rev_pt_eaai_itransformer_L84_S84_anom_stress_seed{s}_lr0.001_wd0_doNone_dm256.npz")
                 for s in SEEDS]
        lat, lon = mc_zs[0]["reef_lat"], mc_zs[0]["reef_lon"]
        s = AB.region_surveys(surveys, lat, lon)

        for lead in LEADS:
            mm_mc = AB.match(s, mc_zs, "p4", lead)
            mm_pt = AB.match(s, pt_zs, "dhw_fc", lead)

            matched = []
            for idx, q in s.iterrows():
                if idx not in mm_mc or idx not in mm_pt:
                    continue
                sd = np.datetime64(q.date, "D")
                lead_crw = (sd - (ics + np.timedelta64(6, "D"))).astype(int)
                k = np.flatnonzero(np.abs(lead_crw - lead) <= 3)
                if len(k) == 0:
                    continue
                wk = int((sd - week1[k[0]]).astype(int) // 7)
                if not 0 <= wk < 20:
                    continue
                pc = P_crw[k[0], wk, cols[q.cell]]
                if not np.isfinite(pc):
                    continue
                matched.append(dict(
                    idx=idx, site=q.site, label_any=int(q.label),
                    pct=float(q.bleaching_percent) if pd.notna(q.bleaching_percent) else np.nan,
                    mc=float(mm_mc[idx][0]), pt=float(mm_pt[idx][0]), crw=float(pc),
                    obs_dhw=float(mm_mc[idx][1]),
                ))
            mdf = pd.DataFrame(matched)

            for tname, thr, ge in tiers:
                if thr == 0.0:
                    sub = mdf.copy()
                    y = sub["label_any"].values.astype(int)
                else:
                    sub = mdf[mdf["pct"].notna()].copy()
                    y = (sub["pct"].values >= thr).astype(int) if ge else (sub["pct"].values > thr).astype(int)

                if len(y) < 20 or y.sum() < 5 or y.sum() > len(y) - 5:
                    continue

                a_mc = sub["mc"].values
                a_crw = sub["crw"].values
                a_pt = sub["pt"].values
                sites = f"{r}_" + sub["site"].astype(str).values

                codes, uniq = pd.factorize(sites)
                rng = np.random.default_rng(100 + ri * 10 + lead)
                draws = rng.integers(0, len(uniq), size=(2000, len(uniq)))
                W_mat = np.stack([np.bincount(dr, minlength=len(uniq)) for dr in draws]).astype(float)[:, codes]
                b_mc = AB.wauc(a_mc, y, W_mat)
                b_crw = AB.wauc(a_crw, y, W_mat)
                b_pt = AB.wauc(a_pt, y, W_mat)

                ci_mc = AB.ci(b_mc)[:2]
                ci_crw = AB.ci(b_crw)[:2]
                lo_c, hi_c = AB.ci(b_mc - b_crw)[:2]
                lo_p, hi_p = AB.ci(b_mc - b_pt)[:2]

                rows.append(dict(
                    tier=tname, region=r, lead=lead, n=len(y), n_pos=int(y.sum()),
                    n_sites=int(len(np.unique(sites))),
                    auc_modalcast=float(roc_auc_score(y, a_mc)),
                    auc_crw=float(roc_auc_score(y, a_crw)),
                    auc_pt_itr=float(roc_auc_score(y, a_pt)),
                    mc_lo=ci_mc[0], mc_hi=ci_mc[1],
                    crw_lo=ci_crw[0], crw_hi=ci_crw[1],
                    diff_vs_crw=float(roc_auc_score(y, a_mc) - roc_auc_score(y, a_crw)),
                    diff_crw_lo=float(lo_c), diff_crw_hi=float(hi_c),
                    sig_vs_crw=bool(lo_c > 0),
                    diff_vs_pt=float(roc_auc_score(y, a_mc) - roc_auc_score(y, a_pt)),
                    diff_pt_lo=float(lo_p), diff_pt_hi=float(hi_p),
                    sig_vs_pt=bool(lo_p > 0),
                ))
                if lead == 84:
                    for yy, m_v, c_v, p_v, st_v in zip(y, a_mc, a_crw, a_pt, sites):
                        pooled_records[tname].append((yy, m_v, c_v, p_v, st_v))

    df_rc = pd.DataFrame(rows)
    df_rc.to_csv(OUT / "reefcheck_severity_auc.csv", index=False)

    # Summary means across 4 regions per tier & lead
    piv = df_rc.groupby(["tier", "lead"])[["auc_modalcast", "auc_crw", "auc_pt_itr", "n_pos"]].agg(
        {"auc_modalcast": "mean", "auc_crw": "mean", "auc_pt_itr": "mean", "n_pos": "sum"}
    )
    wins_crw = df_rc.groupby("tier").apply(lambda g: f"{int((g.diff_vs_crw > 0).sum())}/{len(g)} (sig {int(g.sig_vs_crw.sum())})")
    wins_pt = df_rc.groupby("tier").apply(lambda g: f"{int((g.diff_vs_pt > 0).sum())}/{len(g)} (sig {int(g.sig_vs_pt.sum())})")

    md_rc = [
        "# Reef Check Severity Stratification vs NOAA CRW Outlook\n",
        "## Four-Region Mean ROC-AUC by Severity Tier and Lead\n",
        piv.round(3).to_markdown(),
        "\n## Wins (and Significant Wins) out of 12 Region-Lead Cells\n",
        f"- ModalCast vs CRW Outlook: {wins_crw.to_dict()}\n",
        f"- ModalCast vs Point iTransformer: {wins_pt.to_dict()}\n",
        "\n## Full Regional Breakdown\n",
        df_rc.round(3).to_markdown(index=False),
    ]
    (OUT / "reefcheck_severity_report.md").write_text("\n".join(md_rc), encoding="utf-8")
    print("\n".join(md_rc[:10]), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["modes", "gbr", "de", "rc"])
    args = ap.parse_args()
    if "modes" in args.only:
        run_modes_analysis()
    if "gbr" in args.only:
        run_gbr2024_case()
    if "de" in args.only:
        run_deep_ensemble_benchmark()
    if "rc" in args.only:
        run_reefcheck_severity()
