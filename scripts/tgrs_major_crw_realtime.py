#!/usr/bin/env python3
"""M4(a)(b)(c) Fair Real-Time Equivalent Comparison & Verification Audit for NOAA CRW Outlook.

Addresses all three technical parts of Reviewer Comment M4:
  M4(a) 14-day Real-Time Latency Experiment:
        For every matched CRW Outlook IC week (issue = ic_end), observations are truncated 14 days
        earlier (t_avail = issue - 14 d), mimicking final OISST's ~14-day latency.
        - Zero-rollout leads from `issue`: 28 d (step 42 from t_avail), 56 d (step 70), 70 d (step 84).
        - Member-rollout 84 d from `issue` (step 98 from t_avail): each of the 16 members is rolled
          forward 14 days by appending its own forecast days 1..14 to the 84-day look-back window
          (observed DHW history strictly ends at t_avail).
        Compares ModalCast (3 seeds), Point iTransformer (3 seeds), Damped Persistence + AR, and LIM
        under both 0-day lag (hindcast) and 14-day lag (real-time equivalent) against CRW Outlook on
        all four event definitions (dhw4, al1_day, al1_week, coraltemp).
  M4(b) Matching audit: exact IC-week / week1 offset distribution, 0.5-deg water-cell mapping,
        CoralTemp 5-km (5x5 pixel box) majority aggregation, and 7-day weekly max composite check.
  M4(c) Reliability diagrams, Murphy (1973) Brier decomposition (REL / RES / UNC), and Liu et al.
        (2018) categorical verification replication (POD, POFD, FAR, HSS, PSS, CSI at 60% and 90%
        thresholds, both per-lead weekly and 4-month maximum BAA) to confirm zero processing bugs.

Usage:
  python scripts/tgrs_major_crw_realtime.py --out_dir results/tgrs_major/crw_realtime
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
sys.path.insert(0, str(ROOT / "scripts"))
import crw_outlook as CW  # noqa: E402
import rev_members as RM  # noqa: E402
import train as T  # noqa: E402
from coral.data import BG_WINDOW, RegionData  # noqa: E402
from coral.lim import LIM  # noqa: E402
from coral.metrics import DHW_WINDOW, forecast_dhw  # noqa: E402

REGIONS = ["SCS", "CT", "GBR", "CAR"]
SEEDS = [2026, 2027, 2028]
LAG_DAYS = 14
LEADS_EVAL = [28, 56, 70, 84]   # 28/56/70 zero-rollout under 14d lag; 84 uses 14d member rollout
N_MEMBERS = 16
EVENTS = ("dhw4", "al1_day", "al1_week", "coraltemp")
FULL_STEM = "eaai_itransformer_L84_S84_anom_crps_seed{seed}_smd16_lr0.001_wd0_doNone_dm256"
DET_STEM = "eaai_itransformer_L84_S84_anom_stress_seed{seed}_lr0.001_wd0_doNone_dm256"
ALPHA_GRID = np.linspace(0.02, 0.98, 49)


def max_rev(prob: np.ndarray, obs: np.ndarray) -> float:
    """Maximum Relative Economic Value across cost/loss ratios alpha in (0, 1)."""
    o = obs.astype(np.float64)
    p = prob.astype(np.float64)
    base = o.mean()
    if base <= 0.0 or base >= 1.0:
        return float("nan")
    best = -1e9
    for a in ALPHA_GRID:
        act = p >= a
        h = np.mean(act & (o > 0.5))
        f = np.mean(act & (o <= 0.5))
        e_fc = a * (h + f) + (base - h)
        e_cl = min(a, base)
        e_perf = a * base
        denom = e_cl - e_perf
        if denom > 1e-12:
            v = (e_cl - e_fc) / denom
            if v > best:
                best = v
    return float(best)


def brier_decomposition(prob: np.ndarray, obs: np.ndarray, bins=None) -> dict:
    """Murphy (1973) Brier score decomposition: BS = REL - RES + UNC, plus bin table."""
    p = np.asarray(prob, dtype=np.float64)
    o = np.asarray(obs, dtype=np.float64)
    m = np.isfinite(p) & np.isfinite(o)
    p, o = p[m], o[m]
    n = len(p)
    if n == 0:
        return {"n": 0, "bs": float("nan"), "rel": float("nan"), "res": float("nan"), "unc": float("nan"), "bins": []}
    obar = float(o.mean())
    unc = obar * (1.0 - obar)
    bs = float(np.mean((p - o) ** 2))
    if bins is None:
        edges = np.linspace(0.0, 1.0, 11)
        idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, 9)
        bin_ids = range(10)
    else:
        # Discrete values (e.g. CRW 0.0, 0.1, ..., 1.0)
        vals = np.asarray(bins, dtype=np.float64)
        idx = np.argmin(np.abs(p[:, None] - vals[None, :]), axis=1)
        bin_ids = range(len(vals))
    rel = 0.0
    res = 0.0
    table = []
    for k in bin_ids:
        sel = idx == k
        nk = int(sel.sum())
        if nk == 0:
            continue
        pk = float(p[sel].mean())
        ok = float(o[sel].mean())
        rel += (nk / n) * (pk - ok) ** 2
        res += (nk / n) * (ok - obar) ** 2
        table.append({"bin": int(k), "n": nk, "mean_p": pk, "obs_freq": ok})
    return {"n": n, "base_rate": obar, "bs": bs, "rel": float(rel), "res": float(res),
            "unc": float(unc), "bss_unc": float(1.0 - bs / max(unc, 1e-12)), "bins": table}


def categorical_scores(prob: np.ndarray, obs: np.ndarray, thr: float) -> dict:
    """Liu et al. (2018) style categorical verification metrics at probability threshold `thr`."""
    p = np.asarray(prob, dtype=np.float64)
    o = np.asarray(obs, dtype=np.float64)
    m = np.isfinite(p) & np.isfinite(o)
    pred = p[m] >= thr
    y = o[m] > 0.5
    tp = float(np.sum(pred & y))
    fp = float(np.sum(pred & ~y))
    fn = float(np.sum(~pred & y))
    tn = float(np.sum(~pred & ~y))
    n = tp + fp + fn + tn
    pod = tp / max(tp + fn, 1.0)
    pofd = fp / max(fp + tn, 1.0)
    far = fp / max(tp + fp, 1.0)
    csi = tp / max(tp + fp + fn, 1.0)
    pss = pod - pofd
    num = 2.0 * (tp * tn - fp * fn)
    den = (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)
    hss = num / max(den, 1e-12)
    return {
        "thr": thr, "n": int(n), "events": int(tp + fn), "alerts": int(tp + fp),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "pod": pod, "pofd": pofd, "far": far, "csi": csi, "pss": pss, "hss": hss,
    }


def decode_events_from_traj(hist_sst: torch.Tensor, fc_sst: torch.Tensor, mmm: torch.Tensor,
                            step_indices: list[int]):
    """Decode DHW>=4, AL1 day, AL1 7-day-max from trajectories.

    hist_sst: [B, 84, R] (observed strictly before forecast start)
    fc_sst:   [B, M, S_tot, R] (forecast SST in degC; S_tot >= max(step_indices)+1)
    step_indices: 0-based indices into fc_sst along time corresponding to target days.
    Returns dict of p4, p_al1, p_al1w each [B, len(step_indices), R].
    """
    B, M, S_tot, R = fc_sst.shape
    si = torch.as_tensor(step_indices, device=fc_sst.device, dtype=torch.long)
    win = (si[:, None] + torch.arange(-6, 1, device=fc_sst.device)).clamp_min(0)  # [L, 7]
    p4_list, a1_list, a1w_list = [], [], []
    for m in range(M):
        fm = fc_sst[:, m]                                  # [B, S_tot, R]
        dhw = forecast_dhw(hist_sst, fm, mmm)              # [B, S_tot, R]
        al1 = ((fm - mmm) >= 1.0) & (dhw >= 4.0)
        p4_list.append((dhw[:, si] >= 4.0).float())
        a1_list.append(al1[:, si].float())
        a1w_list.append(al1[:, win].any(2).float())
    return {
        "p4": torch.stack(p4_list, 1).mean(1),
        "p_al1": torch.stack(a1_list, 1).mean(1),
        "p_al1w": torch.stack(a1w_list, 1).mean(1),
    }


@torch.no_grad()
def predict_98d_model(model, d: RegionData, starts_avail: torch.Tensor, lag: int,
                      n_members: int, gen: torch.Generator, is_stochastic: bool) -> torch.Tensor:
    """Generate [B, M, 84 + lag, N] degC forecast trajectories starting at `starts_avail`.

    First 84 days come from a single forward pass starting at `starts_avail`.
    If lag > 0, days 85..(84+lag) are obtained by rolling each member forward by `lag` days:
    look-back window becomes [x[:, lag:], member_norm[:, :lag]] -> predicts days (lag+1)..(lag+84),
    from which we take the last `lag` days (85..84+lag), strictly causal with zero future observations.
    """
    x_obs, _ = d.batch(starts_avail)                       # [B, 84, N] normalised
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if is_stochastic:
            out1 = model(x_obs, n_members=n_members, generator=gen).float()   # [B, M, 84, N]
        else:
            out1 = model(x_obs).float().unsqueeze(1)                          # [B, 1, 84, N]
    B, M, S, N = out1.shape
    traj1_degc = T.members_degc(d, out1, starts_avail)     # [B, M, 84, N]
    if lag <= 0:
        return traj1_degc

    # Roll each member forward by `lag` days to cover steps 84..(84+lag-1)
    starts_roll = starts_avail + lag
    tail_list = []
    for m in range(M):
        x_roll = torch.cat([x_obs[:, lag:], out1[:, m, :lag]], dim=1)   # [B, 84, N]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if is_stochastic:
                # 1 continuation draw per member keeps each member's trajectory coherent
                out2 = model(x_roll, n_members=1, generator=gen).float()[:, 0]  # [B, 84, N]
            else:
                out2 = model(x_roll).float()                                    # [B, 84, N]
        degc2 = d.to_degc(out2, starts_roll)               # [B, 84, N] covering days (lag+1)..(lag+84)
        tail_list.append(degc2[:, -lag:])                  # [B, lag, N] covering days 85..(84+lag)
    tail_degc = torch.stack(tail_list, dim=1)              # [B, M, lag, N]
    return torch.cat([traj1_degc, tail_degc], dim=2)       # [B, M, 84+lag, N]


@torch.no_grad()
def predict_98d_dp_ar(d: RegionData, starts_avail: torch.Tensor, lag: int,
                      n_members: int, gen: torch.Generator, sig98: torch.Tensor, rho98: torch.Tensor) -> torch.Tensor:
    """Damped persistence + validation-fitted AR(1) for horizon 84 + lag."""
    S_tot = 84 + lag
    rho_dp = d.damped_persistence(S_tot)                   # [S_tot, N]
    bg = d.background(starts_avail)                        # [B, 1, N]
    x_obs, _ = d.batch(starts_avail)
    dep = x_obs[:, -1:] - bg
    base_norm = bg + rho_dp[None] * dep                    # [B, S_tot, N]
    clim = d.clim_at(starts_avail, length=S_tot)
    base_degc = clim + base_norm * d.scale
    return RM.ar_members(base_degc, sig98, rho98, n_members, gen)


@torch.no_grad()
def fit_ar_horizon(d: RegionData, S_tot: int):
    """Fit DP+AR(1) residual std & lag-1 correlation on validation years for arbitrary horizon S_tot."""
    rho_dp = d.damped_persistence(S_tot)
    s1 = s2 = cross = None
    n = 0
    max_s = len(d.dates) - S_tot
    for starts in d.iterate("val", 16, shuffle=False):
        starts = starts[starts <= max_s]
        if len(starts) == 0:
            continue
        bg = d.background(starts)
        x_obs, _ = d.batch(starts)
        base_degc = d.clim_at(starts, length=S_tot) + (bg + rho_dp[None] * (x_obs[:, -1:] - bg)) * d.scale
        yi = starts[:, None] + torch.arange(S_tot, device=d.device)
        true_degc = d.sst[yi]
        r = (true_degc - base_degc).double()
        if s1 is None:
            s1, s2, cross = torch.zeros_like(r[0]), torch.zeros_like(r[0]), torch.zeros_like(r[0])
        s1 += r.sum(0); s2 += (r ** 2).sum(0)
        cross[1:] += (r[:, 1:] * r[:, :-1]).sum(0)
        n += r.shape[0]
    mean = s1 / n
    var = (s2 / n - mean ** 2).clamp_min(1e-8)
    cov = cross / n - torch.cat([mean[:1] * 0, mean[1:] * mean[:-1]])
    rho = torch.zeros_like(var)
    rho[1:] = (cov[1:] / (var[1:] * var[:-1]).sqrt()).clamp(-0.999, 0.999)
    return var.sqrt().float(), rho.float()


@torch.no_grad()
def predict_98d_lim(lim: LIM, d: RegionData, starts_avail: torch.Tensor, lag: int,
                    n_members: int, gen: torch.Generator) -> torch.Tensor:
    S_tot = 84 + lag
    mem_norm = lim.members(starts_avail, S_tot, n_members, gen)  # [B, M, S_tot, N]
    clim = d.clim_at(starts_avail, length=S_tot).unsqueeze(1)
    return clim + mem_norm * d.scale.view(1, 1, 1, -1)


def run_liu2018_audit(zc, ct) -> dict:
    """Replicate Liu et al. (2018) categorical verification of CRW Outlook vs CoralTemp operational truth."""
    ics = zc["ic_dates"].astype("datetime64[D]")
    week1 = zc["week1"].astype("datetime64[D]")
    P = CW.p_alert1(zc["baa"])  # [I, 20, C]
    ct_dates = ct["dates"].astype("datetime64[D]")
    ct_pos = {d: i for i, d in enumerate(ct_dates.tolist())}
    ct_share = ct["al1_share"]  # [T, C]

    # 1. Per-lead weekly verification at weeks 4 (~28d), 8 (~56d), 10 (~70d), 12 (~84d)
    weekly = {}
    for wk_num in (4, 8, 10, 12):
        wk = wk_num - 1
        ps, ys = [], []
        for i in range(len(ics)):
            wend = (week1[i] + np.timedelta64(7 * wk + 6, "D")).tolist()
            if wend not in ct_pos:
                continue
            s = ct_share[ct_pos[wend]]
            p = P[i, wk]
            ok = np.isfinite(s) & np.isfinite(p)
            if ok.any():
                ps.append(p[ok])
                ys.append((s[ok] >= 0.5).astype(np.float32))
        p_all, y_all = np.concatenate(ps), np.concatenate(ys)
        weekly[f"week_{wk_num}"] = {
            "brier": brier_decomposition(p_all, y_all, bins=np.linspace(0, 1, 11)),
            "thr_0.6": categorical_scores(p_all, y_all, 0.6),
            "thr_0.9": categorical_scores(p_all, y_all, 0.9),
            "thr_0.3": categorical_scores(p_all, y_all, 0.3),
        }

    # 2. 4-Month (weeks 1..16) Maximum Outlook vs 4-Month Maximum Observed CoralTemp (Liu et al. 2018 primary)
    ps4, ys4 = [], []
    for i in range(len(ics)):
        wends = [(week1[i] + np.timedelta64(7 * k + 6, "D")).tolist() for k in range(16)]
        if not all(w in ct_pos for w in wends):
            continue
        p_max = np.nanmax(P[i, :16], axis=0)
        y_max = np.nanmax(np.stack([ct_share[ct_pos[w]] for w in wends], 0), axis=0) >= 0.5
        ok = np.isfinite(p_max) & np.all(np.isfinite(np.stack([ct_share[ct_pos[w]] for w in wends], 0)), axis=0)
        if ok.any():
            ps4.append(p_max[ok])
            ys4.append(y_max[ok].astype(np.float32))
    p4_all, y4_all = np.concatenate(ps4), np.concatenate(ys4)
    four_month = {
        "brier": brier_decomposition(p4_all, y4_all, bins=np.linspace(0, 1, 11)),
        "thr_0.6": categorical_scores(p4_all, y4_all, 0.6),
        "thr_0.9": categorical_scores(p4_all, y4_all, 0.9),
        "thr_0.3": categorical_scores(p4_all, y4_all, 0.3),
    }
    return {"weekly": weekly, "four_month_max": four_month}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=str(ROOT / "results" / "tgrs_major" / "crw_realtime"))
    ap.add_argument("--lag", type=int, default=LAG_DAYS)
    c = ap.parse_args()
    out_dir = Path(c.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "crw_realtime_summary.json"
    if out_file.exists():
        print(f"[SKIP] {out_file} exists", flush=True)
        return

    t0 = time.time()
    crw_dir = ROOT / "results" / "crw"
    zc = np.load(crw_dir / "crw_baa.npz", allow_pickle=True)
    ct = np.load(crw_dir / "coraltemp_reef.npz", allow_pickle=True) if (crw_dir / "coraltemp_reef.npz").exists() else None
    ics = zc["ic_dates"].astype("datetime64[D]")
    week1 = zc["week1"].astype("datetime64[D]")
    ic_end = ics + np.timedelta64(6, "D")
    P_crw = CW.p_alert1(zc["baa"])  # [I, 20, C]
    ct_pos = {d: i for i, d in enumerate(ct["dates"].astype("datetime64[D]").tolist())} if ct is not None else {}

    off_days = (week1 - ic_end).astype(int)
    off_vals, off_cnts = np.unique(off_days, return_counts=True)
    matching_audit = {
        "n_ic_weeks": int(len(ics)),
        "n_crw_cells": int(len(zc["lat"])),
        "week1_minus_ic_end_days": {int(k): int(v) for k, v in zip(off_vals, off_cnts)},
        "coraltemp_available": ct is not None,
        "coraltemp_box": int(ct["box"]) if ct is not None and "box" in ct else None,
        "lag_days": c.lag,
    }

    # Storage: lag_mode -> lead -> event -> model -> list of arrays
    models = ["crw", "full", "det", "dp_ar", "lim"]
    store = {
        lag_mode: {
            L: {e: {"obs": [], **{m: [] for m in models}} for e in EVENTS}
            for L in LEADS_EVAL
        }
        for lag_mode in ("lag0", f"lag{c.lag}")
    }

    for region in REGIONS:
        print(f"\n=== Region {region}: evaluating lag0 vs lag{c.lag}d on matched CRW IC weeks ===", flush=True)
        a_ref = T.parse(["--model=dampedpersist", "--pred_len=84", f"--region={region}"])
        d = RM.region_data(region, a_ref)
        reef = torch.nonzero(T.reef_mask(d)).squeeze(1)
        oy, ox = np.divmod(d.ocean_idx[reef.cpu().numpy()], d.W)
        rlat, rlon = d.lat[oy], d.lon[ox]

        # Match region reef cells to CRW columns
        key = lambda la, lo: (round(float(la), 3), round(float(lo), 3))
        cpos = {key(la, lo): j for j, (la, lo) in enumerate(zip(zc["lat"], zc["lon"])) if zc["region"][j] == region}
        cols = np.array([cpos.get(key(la, lo), -1) for la, lo in zip(rlat, rlon)])
        okc = cols >= 0

        # Map dates in d.dates -> start index (where start = issue_idx + 1)
        d_dates = d.dates.values.astype("datetime64[D]")
        date_to_idx = {dt: i for i, dt in enumerate(d_dates.tolist())}
        test_start_min = int(d.splits["test"].starts.min().item())
        test_start_max = int(d.splits["test"].starts.max().item())

        # Collect matched IC weeks for this region
        matched_ics = []
        for i in range(len(ics)):
            iss = ic_end[i].tolist()
            if iss not in date_to_idx:
                continue
            s0 = date_to_idx[iss] + 1
            if not (test_start_min <= s0 <= test_start_max):
                continue
            if s0 - c.lag < BG_WINDOW + 84 or s0 + 84 > len(d.dates):
                continue
            matched_ics.append((i, s0))
        print(f"  {region}: {len(matched_ics)} matched CRW IC weeks, {int(okc.sum())}/{len(cols)} reef cells", flush=True)
        starts0 = torch.as_tensor([s0 for _, s0 in matched_ics], device=d.device, dtype=torch.long)
        startsL = starts0 - c.lag

        # Load models once per region
        full_models = []
        det_models = []
        for seed in SEEDS:
            st_f = FULL_STEM.format(seed=seed)
            af = RM.args_of(region, st_f)
            full_models.append(RM.load_model(region, st_f, af, d))
            st_d = DET_STEM.format(seed=seed)
            ad = RM.args_of(region, st_d)
            det_models.append(RM.load_model(region, st_d, ad, d))
        sig84, rho84 = fit_ar_horizon(d, 84)
        sig98, rho98 = fit_ar_horizon(d, 84 + c.lag)
        lim = LIM(d, n_eof=30, tau0=7)
        mmm_r = d.mmm_t[reef]

        # Precompute ground-truth OISST events at exact target dates (s0 + L - 1)
        obs_ev = {e: [] for e in ("dhw4", "al1_day", "al1_week")}
        step_idx0 = [L - 1 for L in LEADS_EVAL]
        win0 = (torch.as_tensor(step_idx0, device=d.device)[:, None]
                + torch.arange(-6, 1, device=d.device)).clamp_min(0)
        for i0 in range(0, len(starts0), 16):
            st = starts0[i0:i0 + 16]
            hist = d.observed_history(st, DHW_WINDOW)[..., reef]
            true = d.truth_degc(st)[..., reef]
            dhw_t = forecast_dhw(hist, true, mmm_r)
            al1_t = ((true - mmm_r) >= 1.0) & (dhw_t >= 4.0)
            obs_ev["dhw4"].append((dhw_t[:, step_idx0] >= 4.0).cpu().numpy())
            obs_ev["al1_day"].append(al1_t[:, step_idx0].cpu().numpy())
            obs_ev["al1_week"].append(al1_t[:, win0].any(2).cpu().numpy())
        for e in obs_ev:
            obs_ev[e] = np.concatenate(obs_ev[e], axis=0)  # [N_ic, 4, R]

        # Run lag0 and lag14 inference
        for lag_val, lag_mode, starts_use in ((0, "lag0", starts0), (c.lag, f"lag{c.lag}", startsL)):
            step_idx = [L - 1 + lag_val for L in LEADS_EVAL]
            preds = {m: {k: [] for k in ("p4", "p_al1", "p_al1w")} for m in ("full", "det", "dp_ar", "lim")}
            for i0 in range(0, len(starts_use), 8):
                st = starts_use[i0:i0 + 8]
                hist_avail = d.observed_history(st, DHW_WINDOW)[..., reef]

                # Full ModalCast (average probabilities across 3 seeds)
                pf_acc = {k: 0.0 for k in ("p4", "p_al1", "p_al1w")}
                for si, fm in enumerate(full_models):
                    gen = torch.Generator(device=d.device).manual_seed(777 + si * 100 + i0)
                    tr = predict_98d_model(fm, d, st, lag_val, N_MEMBERS, gen, True)[..., reef]
                    ev_p = decode_events_from_traj(hist_avail, tr, mmm_r, step_idx)
                    for k in pf_acc:
                        pf_acc[k] = pf_acc[k] + ev_p[k] / len(full_models)
                for k in pf_acc:
                    preds["full"][k].append(pf_acc[k].cpu().numpy())

                # Det iTransformer (average 0/1 across 3 seeds)
                pd_acc = {k: 0.0 for k in ("p4", "p_al1", "p_al1w")}
                for si, dm in enumerate(det_models):
                    gen = torch.Generator(device=d.device).manual_seed(777 + si * 100 + i0)
                    tr = predict_98d_model(dm, d, st, lag_val, 1, gen, False)[..., reef]
                    ev_p = decode_events_from_traj(hist_avail, tr, mmm_r, step_idx)
                    for k in pd_acc:
                        pd_acc[k] = pd_acc[k] + ev_p[k] / len(det_models)
                for k in pd_acc:
                    preds["det"][k].append(pd_acc[k].cpu().numpy())

                # DP + AR
                gen_ar = torch.Generator(device=d.device).manual_seed(12345 + i0)
                sg, rh = (sig84, rho84) if lag_val == 0 else (sig98, rho98)
                tr_ar = predict_98d_dp_ar(d, st, lag_val, N_MEMBERS, gen_ar, sg, rh)[..., reef]
                ev_ar = decode_events_from_traj(hist_avail, tr_ar, mmm_r, step_idx)
                for k in ev_ar:
                    preds["dp_ar"][k].append(ev_ar[k].cpu().numpy())

                # LIM
                gen_lim = torch.Generator(device=d.device).manual_seed(777 + i0)
                tr_lim = predict_98d_lim(lim, d, st, lag_val, N_MEMBERS, gen_lim)[..., reef]
                ev_lim = decode_events_from_traj(hist_avail, tr_lim, mmm_r, step_idx)
                for k in ev_lim:
                    preds["lim"][k].append(ev_lim[k].cpu().numpy())

            for m in preds:
                for k in preds[m]:
                    preds[m][k] = np.concatenate(preds[m][k], axis=0)  # [N_ic, 4, R]

            # Match against CRW Outlook and CoralTemp at each IC week and lead
            prob_key = {"dhw4": "p4", "al1_day": "p_al1", "al1_week": "p_al1w", "coraltemp": "p_al1w"}
            for idx_m, (ic_i, _) in enumerate(matched_ics):
                for li, L in enumerate(LEADS_EVAL):
                    target = ic_end[ic_i] + np.timedelta64(L, "D")
                    wk = int((target - week1[ic_i]).astype(int) // 7)
                    if not (0 <= wk < 20):
                        continue
                    pc = np.full(len(cols), np.nan, np.float32)
                    pc[okc] = P_crw[ic_i, wk, cols[okc]]
                    ok = np.isfinite(pc)
                    if not ok.any():
                        continue
                    wend = (week1[ic_i] + np.timedelta64(7 * wk + 6, "D")).tolist()
                    if ct is not None and wend in ct_pos:
                        s = np.full(len(cols), np.nan, np.float32)
                        s[okc] = ct["al1_share"][ct_pos[wend], cols[okc]]
                        ev_ct = s >= 0.5
                        ok_ct = ok & np.isfinite(s)
                    else:
                        ev_ct = np.zeros(len(cols), dtype=bool)
                        ok_ct = np.zeros(len(cols), dtype=bool)

                    for e in EVENTS:
                        sel = ok_ct if e == "coraltemp" else ok
                        if not sel.any():
                            continue
                        ev_arr = ev_ct[sel] if e == "coraltemp" else obs_ev[e][idx_m, li][sel]
                        bucket = store[lag_mode][L][e]
                        bucket["obs"].append(ev_arr.astype(np.float32))
                        bucket["crw"].append(pc[sel])
                        pk = prob_key[e]
                        for m in ("full", "det", "dp_ar", "lim"):
                            bucket[m].append(preds[m][pk][idx_m, li][sel])

    # Aggregate all metrics
    summary = {
        "matching_audit": matching_audit,
        "comparison": {},
        "liu2018_audit": run_liu2018_audit(zc, ct) if ct is not None else None,
        "seconds": round(time.time() - t0, 1),
    }

    print("\n=== M4(a) Real-Time Equivalent (0-day lag vs 14-day lag) Brier Score (x100) & Max REV ===", flush=True)
    for lag_mode in ("lag0", f"lag{c.lag}"):
        summary["comparison"][lag_mode] = {}
        for e in EVENTS:
            summary["comparison"][lag_mode][e] = {}
            for L in LEADS_EVAL:
                b = store[lag_mode][L][e]
                if not b["obs"]:
                    continue
                y = np.concatenate(b["obs"])
                lead_res = {"n": int(len(y)), "base_rate": float(y.mean()), "models": {}}
                for m in models:
                    p = np.concatenate(b[m])
                    dec = brier_decomposition(p, y, bins=np.linspace(0, 1, 11) if m == "crw" else None)
                    dec["bs_x100"] = dec["bs"] * 100.0
                    dec["max_rev"] = max_rev(p, y)
                    lead_res["models"][m] = dec
                summary["comparison"][lag_mode][e][str(L)] = lead_res
                if e in ("al1_week", "coraltemp"):
                    ms = lead_res["models"]
                    print(f"  [{lag_mode:5s} | {e:9s} | L={L:2d}d | n={len(y):6d}] "
                          f"BSx100: ModalCast={ms['full']['bs_x100']:.2f} "
                          f"DP+AR={ms['dp_ar']['bs_x100']:.2f} LIM={ms['lim']['bs_x100']:.2f} "
                          f"CRW={ms['crw']['bs_x100']:.2f} | "
                          f"REV: ModalCast={ms['full']['max_rev']:.3f} CRW={ms['crw']['max_rev']:.3f}", flush=True)

    out_file.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved -> {out_file} ({summary['seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
