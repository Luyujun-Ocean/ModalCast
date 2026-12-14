#!/usr/bin/env python3
"""M3(b) Competitive post-processing baselines on the exact ModalCast evaluation protocol.

Evaluates five standard statistical/post-processing competitors across all 4 regions, all daily test
issue dates (2016-2025), all 516 reef cells, and leads 28 / 56 / 84 days:

  1. direct_emos    Direct DHW left-censored Gaussian EMOS (cNGR / Tobit regression minimized by exact
                    analytical censored CRPS on validation years; predictors: surviving observed DHW
                    from the past (84-h) days, first-guess decoded DHW, first-guess mean HotSpot).
  2. direct_qreg    Direct DHW 16-quantile regression (pinball loss on validation years, rearranged for
                    monotonicity and clamped >= 0, same predictors).
  3. emos_schaake   Marginal SST EMOS (per-cell, per-lead linear mean recalibration + spread fitted on
                    validation years) + Schaake Shuffle (Clark et al. 2004) restoring spatiotemporal
                    rank dependence from 16 historical training-period (1982-2012) 84-day trajectories
                    matched by calendar day-of-year, then member-wise DHW & joint decoding.
  4. emos_ecc       Marginal SST EMOS + Ensemble Copula Coupling (ECC-Q, Schefzik et al. 2013) using
                    stochastic LIM 16-member spatiotemporal rank templates, then member-wise decoding.
  5. analog_ens     Non-parametric Analog Ensemble: first guess + 16 nearest training-period 84-day
                    damped-persistence residual trajectories (data/processed/<region>_analogs.npz),
                    carrying observed spatiotemporal coherence, then member-wise decoding.

Every method can be applied to any first-guess source (--source):
  dp        Damped persistence (zero-parameter classical baseline)
  det       Point iTransformer (3 seeds: 2026-2028)
  modal_mu  ModalCast frozen deterministic mean path mu_n (backbone + modal residual, 3 seeds)

Usage:
  python scripts/tgrs_major_postproc.py --region SCS --source dp
  python scripts/tgrs_major_postproc.py --region SCS --source det --seed 2026
  python scripts/tgrs_major_postproc.py --region SCS --source modal_mu --seed 2026
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import rev_members as RM  # noqa: E402
import train as T  # noqa: E402
from coral.data import RegionData  # noqa: E402
from coral.lim import LIM  # noqa: E402
from coral.metrics import DHW_WINDOW, fair_crps, forecast_dhw  # noqa: E402

LEADS = (28, 56, 84)
N_MEMBERS = 16
DET_STEM = "eaai_itransformer_L84_S84_anom_stress_seed{seed}_lr0.001_wd0_doNone_dm256"
FULL_STEM = "eaai_itransformer_L84_S84_anom_crps_seed{seed}_smd16_lr0.001_wd0_doNone_dm256"
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
INV_SQRT_PI = 1.0 / math.sqrt(math.pi)
SQRT_2 = math.sqrt(2.0)


def normal_cdf(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(x / SQRT_2))


def normal_pdf(x: torch.Tensor) -> torch.Tensor:
    return INV_SQRT_2PI * torch.exp(-0.5 * x * x)


def normal_icdf(p: torch.Tensor) -> torch.Tensor:
    return SQRT_2 * torch.erfinv(2.0 * p - 1.0)


def censored_normal_crps(mu: torch.Tensor, sigma: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Exact analytical CRPS for left-censored-at-zero Normal N(mu, sigma^2) (Thorarinsdottir & Gneiting 2010)."""
    sig = sigma.clamp_min(1e-4)
    z = (y - mu) / sig
    z0 = -mu / sig
    phi_z = normal_pdf(z)
    Phi_z = normal_cdf(z)
    phi_z0 = normal_pdf(z0)
    Phi_z0 = normal_cdf(z0)
    term = (
        z * (2.0 * Phi_z - 1.0)
        + 2.0 * phi_z
        - INV_SQRT_PI * normal_cdf(-SQRT_2 * z0)
        - z0 * (Phi_z0 ** 2)
        - 2.0 * phi_z0 * Phi_z0
    )
    return (sig * term).clamp_min(0.0)


def censored_normal_mean(mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    sig = sigma.clamp_min(1e-4)
    a = mu / sig
    return mu * normal_cdf(a) + sig * normal_pdf(a)


def censored_normal_prob_ge(mu: torch.Tensor, sigma: torch.Tensor, thr: float) -> torch.Tensor:
    sig = sigma.clamp_min(1e-4)
    return 1.0 - normal_cdf((thr - mu) / sig)


def tw_fair_crps(ens: torch.Tensor, obs: torch.Tensor, thr: float) -> torch.Tensor:
    return fair_crps(ens.clamp_min(thr), obs.clamp_min(thr))


def load_base(region: str, source: str, seed: int):
    """Return (d, base_fn, label) where base_fn(starts) -> [B, S, N] SST in degC."""
    if source == "dp":
        a = T.parse(["--model=dampedpersist", "--pred_len=84", f"--region={region}"])
        d = RM.region_data(region, a)
        d.rho = d.damped_persistence(a.pred_len)
        fn = lambda st: T.forecast(a, d, None, st)
        return d, fn, "dp"
    stem = (DET_STEM if source == "det" else FULL_STEM).format(seed=seed)
    a = RM.args_of(region, stem)
    d = RM.region_data(region, a)
    model = RM.load_model(region, stem, a, d)
    # ModalDecoder with n_members=0 returns the exact deterministic mean path mu_n (base + modal residual)
    fn = lambda st: T.forecast(a, d, model, st)
    return d, fn, f"{source}_s{seed}"


@torch.no_grad()
def collect_direct_dhw_features(d: RegionData, base_fn, split: str, reef: torch.Tensor, leads: list[int]):
    """Collect predictors & targets for direct DHW post-processing on reef cells.

    Predictors per (sample, lead, reef):
      x0: dhw_past  observed HotSpot accumulation in the last (84 - h) observed days (0 for h=84)
      x1: dhw_fg    first-guess decoded DHW at lead h
      x2: hs_fg     mean positive HotSpot (>= 1 degC) of first-guess SST over leads 1..h
      x3: hs_raw    mean clamped HotSpot (>= 0 degC) of first-guess SST over leads 1..h
    """
    li = torch.as_tensor([h - 1 for h in leads], device=d.device)
    mmm = d.mmm_t[reef]
    feats, obs_list = [], []
    for starts in d.iterate(split, 16, shuffle=False):
        hist = d.observed_history(starts, DHW_WINDOW)[..., reef]        # [B, 84, R]
        fc = base_fn(starts)[..., reef]                                 # [B, S, R]
        true = d.truth_degc(starts)[..., reef]                          # [B, S, R]
        dhw_fg = forecast_dhw(hist, fc, mmm)[:, li]                     # [B, L, R]
        dhw_obs = forecast_dhw(hist, true, mmm)[:, li]                  # [B, L, R]

        hs_h = hist - mmm
        hs_h = torch.where(hs_h >= 1.0, hs_h, torch.zeros_like(hs_h))
        hs_f_raw = (fc - mmm).clamp_min(0.0)
        hs_f = torch.where((fc - mmm) >= 1.0, fc - mmm, torch.zeros_like(fc))

        per_lead = []
        for idx_l, h in enumerate(leads):
            past_days = max(DHW_WINDOW - h, 0)
            dhw_past = hs_h[:, -past_days:].sum(1) / 7.0 if past_days > 0 else torch.zeros_like(dhw_fg[:, idx_l])
            hs_fg_m = hs_f[:, :h].mean(1)
            hs_raw_m = hs_f_raw[:, :h].mean(1)
            per_lead.append(torch.stack([dhw_past, dhw_fg[:, idx_l], hs_fg_m, hs_raw_m], dim=-1))
        feats.append(torch.stack(per_lead, dim=1))                      # [B, L, R, 4]
        obs_list.append(dhw_obs)                                        # [B, L, R]
    return torch.cat(feats, dim=0), torch.cat(obs_list, dim=0)


def fit_and_eval_direct_emos(X_val, y_val, X_te, y_te, leads):
    """Left-censored Gaussian EMOS (cNGR) fitted by minimizing exact censored CRPS on val."""
    device = X_val.device
    probs = (torch.arange(N_MEMBERS, device=device, dtype=torch.float32) + 0.5) / N_MEMBERS
    z_q = normal_icdf(probs)  # [M]
    n_te, L, R, F = X_te.shape
    ens_all = torch.empty((n_te, N_MEMBERS, L, R), device=device, dtype=torch.float32)
    ana_crps = torch.empty((n_te, L, R), device=device, dtype=torch.float32)
    ana_mean = torch.empty((n_te, L, R), device=device, dtype=torch.float32)
    ana_p4 = torch.empty((n_te, L, R), device=device, dtype=torch.float32)
    ana_p8 = torch.empty((n_te, L, R), device=device, dtype=torch.float32)
    params_out = {}

    for li, h in enumerate(leads):
        xv = X_val[:, li].reshape(-1, F).float()
        yv = y_val[:, li].reshape(-1).float()
        # Standardize predictors for smooth optimization (keep raw dhw_fg for log-spread)
        xm = xv.mean(0, keepdim=True)
        xs = xv.std(0, keepdim=True).clamp_min(1e-4)
        xvn = (xv - xm) / xs
        log_fg_v = torch.log1p(xv[:, 1].clamp_min(0.0))

        w = nn.Parameter(torch.zeros(F, device=device))
        b = nn.Parameter(torch.tensor(0.0, device=device))
        c0 = nn.Parameter(torch.tensor(0.0, device=device))
        c1 = nn.Parameter(torch.tensor(0.3, device=device))
        # Initialize close to identity on dhw_fg
        with torch.no_grad():
            w[1] = xs[0, 1]
            b.fill_(float(xm[0, 1]))
        opt = torch.optim.LBFGS([w, b, c0, c1], lr=0.5, max_iter=150, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            mu = xvn @ w + b
            sig = torch.exp((c0 + c1 * log_fg_v).clamp(-4.0, 3.5))
            loss = censored_normal_crps(mu, sig, yv).mean() + 1e-4 * (w.pow(2).sum() + c1.pow(2))
            loss.backward()
            return loss

        opt.step(closure)
        params_out[str(h)] = {
            "w": w.detach().cpu().tolist(), "b": float(b.item()),
            "c0": float(c0.item()), "c1": float(c1.item()),
            "val_crps": float(closure().item()),
        }

        with torch.no_grad():
            xt = X_te[:, li].reshape(-1, F).float()
            xtn = (xt - xm) / xs
            log_fg_t = torch.log1p(xt[:, 1].clamp_min(0.0))
            mu_t = (xtn @ w + b).view(n_te, R)
            sig_t = torch.exp((c0 + c1 * log_fg_t).clamp(-4.0, 3.5)).view(n_te, R)
            ana_crps[:, li] = censored_normal_crps(mu_t, sig_t, y_te[:, li])
            ana_mean[:, li] = censored_normal_mean(mu_t, sig_t)
            ana_p4[:, li] = censored_normal_prob_ge(mu_t, sig_t, 4.0)
            ana_p8[:, li] = censored_normal_prob_ge(mu_t, sig_t, 8.0)
            q_mem = (mu_t.unsqueeze(1) + sig_t.unsqueeze(1) * z_q.view(1, -1, 1)).clamp_min(0.0)
            ens_all[:, :, li] = q_mem

    return ens_all, {"ana_crps": ana_crps, "ana_mean": ana_mean, "ana_p4": ana_p4, "ana_p8": ana_p8}, params_out


def fit_and_eval_direct_qreg(X_val, y_val, X_te, leads):
    """Direct DHW 16-quantile linear regression (pinball loss on val, clamped >= 0 & sorted)."""
    device = X_val.device
    probs = (torch.arange(N_MEMBERS, device=device, dtype=torch.float32) + 0.5) / N_MEMBERS  # [M]
    n_te, L, R, F = X_te.shape
    ens_all = torch.empty((n_te, N_MEMBERS, L, R), device=device, dtype=torch.float32)

    for li, _ in enumerate(leads):
        xv = X_val[:, li].reshape(-1, F).float()
        yv = y_val[:, li].reshape(-1).float()
        xm = xv.mean(0, keepdim=True)
        xs = xv.std(0, keepdim=True).clamp_min(1e-4)
        xvn = (xv - xm) / xs
        # Augment with nonlinear features [x, log1p(dhw_fg), sqrt(dhw_fg)] for a strong baseline
        def aug(x_raw, x_n):
            fg = x_raw[:, 1:2].clamp_min(0.0)
            return torch.cat([x_n, torch.log1p(fg), torch.sqrt(fg + 1e-6)], dim=1)

        Av = aug(xv, xvn)
        Fa = Av.shape[1]
        W = nn.Parameter(torch.zeros(Fa, N_MEMBERS, device=device))
        B = nn.Parameter(torch.zeros(N_MEMBERS, device=device))
        opt = torch.optim.Adam([W, B], lr=0.05)
        n_v = Av.shape[0]
        bs = min(16384, n_v)
        for ep in range(80):
            perm = torch.randperm(n_v, device=device)
            for i in range(0, n_v, bs):
                idx = perm[i:i + bs]
                pred = Av[idx] @ W + B  # [b, M]
                err = yv[idx].unsqueeze(1) - pred
                loss = torch.maximum(probs * err, (probs - 1.0) * err).mean() + 1e-4 * W.pow(2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()

        with torch.no_grad():
            xt = X_te[:, li].reshape(-1, F).float()
            At = aug(xt, (xt - xm) / xs)
            qt = (At @ W + B).clamp_min(0.0)
            qt, _ = torch.sort(qt, dim=-1)  # monotone rearrangement
            ens_all[:, :, li] = qt.view(n_te, R, N_MEMBERS).permute(0, 2, 1)

    return ens_all


def summarize_dhw_members(ens: torch.Tensor, obs: torch.Tensor, leads: list[int], analytical: dict | None = None):
    """Compute exact Table III + M5(b) metrics from member DHW [T, M, L, R] and obs [T, L, R]."""
    out = {}
    for li, h in enumerate(leads):
        em = ens[:, :, li]          # [T, M, R]
        ob = obs[:, li]             # [T, R]
        c = fair_crps(em, ob)
        tw2 = tw_fair_crps(em, ob, 2.0)
        tw4 = tw_fair_crps(em, ob, 4.0)
        pos = ob > 0.0
        dm = em.mean(1)
        sd = em.std(1)
        p4 = (em >= 4.0).float().mean(1)
        p8 = (em >= 8.0).float().mean(1)
        o4 = (ob >= 4.0).float()
        o8 = (ob >= 8.0).float()
        rmse = float(torch.sqrt(((dm - ob) ** 2).mean()).item())
        spread = float(torch.sqrt((sd ** 2).mean()).item())
        a4_m = (em >= 4.0).float().mean(-1)   # [T, M]
        a4_o = o4.mean(-1)                    # [T]
        a8_m = (em >= 8.0).float().mean(-1)
        a8_o = o8.mean(-1)
        rec = {
            "crps": float(c.mean().item()),
            "twcrps2": float(tw2.mean().item()),
            "twcrps4": float(tw4.mean().item()),
            "pos_crps": float(c[pos].mean().item()) if pos.any() else float("nan"),
            "bs4_x100": float(((p4 - o4) ** 2).mean().item() * 100.0),
            "bs8_x100": float(((p8 - o8) ** 2).mean().item() * 100.0),
            "dhw_rmse": rmse,
            "ssr": float(spread / max(rmse, 1e-9)),
            "area4_crps": float(fair_crps(a4_m, a4_o).mean().item()),
            "area8_crps": float(fair_crps(a8_m, a8_o).mean().item()),
        }
        if analytical is not None:
            ac = analytical["ana_crps"][:, li]
            am = analytical["ana_mean"][:, li]
            ap4 = analytical["ana_p4"][:, li]
            ap8 = analytical["ana_p8"][:, li]
            rec.update({
                "ana_crps": float(ac.mean().item()),
                "ana_pos_crps": float(ac[pos].mean().item()) if pos.any() else float("nan"),
                "ana_bs4_x100": float(((ap4 - o4) ** 2).mean().item() * 100.0),
                "ana_bs8_x100": float(((ap8 - o8) ** 2).mean().item() * 100.0),
                "ana_dhw_rmse": float(torch.sqrt(((am - ob) ** 2).mean()).item()),
            })
        out[str(h)] = rec
    return out


def build_schaake_templates(d: RegionData, n_members: int = N_MEMBERS):
    """Precompute training-period (1982-2012) historical 84-day anomaly trajectories indexed by DOY.

    For each calendar DOY (0..365), pick `n_members` distinct training-period start indices whose
    calendar DOY is closest to that DOY (matching Clark et al. 2004 Schaake Shuffle).
    """
    tr_starts = d.splits["train"].starts.cpu().numpy()
    tr_dates = d.dates[tr_starts]
    tr_doy = tr_dates.dayofyear.values - 1  # 0..365
    tr_yr = tr_dates.year.values
    uniq_yrs = np.unique(tr_yr)
    # Pick n_members evenly spaced historical years from the training period
    pick_yrs = uniq_yrs[np.linspace(0, len(uniq_yrs) - 1, n_members).round().astype(int)]
    table = np.zeros((366, n_members), dtype=np.int64)
    for doy in range(366):
        for mi, yr in enumerate(pick_yrs):
            mask = tr_yr == yr
            idx = tr_starts[mask]
            dd = np.abs(tr_doy[mask] - doy)
            dd = np.minimum(dd, 366 - dd)
            table[doy, mi] = idx[np.argmin(dd)]
    return torch.as_tensor(table, device=d.device, dtype=torch.long)


@torch.no_grad()
def fit_marginal_emos_sst(base_fn, d: RegionData):
    """Per (lead, cell) SST anomaly EMOS: linear mean recalibration + residual std on val years."""
    alpha, beta = RM.fit_recal(base_fn, d)  # [S, N] each
    se = None
    n = 0
    for starts in d.iterate("val", 16, shuffle=False):
        clim = d.clim_at(starts)
        f = base_fn(starts) - clim
        f_cal = alpha + beta * f
        y = d.truth_degc(starts) - clim
        r2 = ((y - f_cal).double() ** 2).sum(0)
        se = r2 if se is None else se + r2
        n += f.shape[0]
    sig = (se / max(n - 1, 1)).clamp_min(1e-6).sqrt().float()
    return alpha, beta, sig


def apply_rank_template(q_sorted: torch.Tensor, template: torch.Tensor) -> torch.Tensor:
    """Reorder sorted marginal quantiles q_sorted [B, M, S, N] to match template ranks [B, M, S, N]."""
    # rank[b, m, s, n] = position of member m in ascending order of template[b, :, s, n]
    order = torch.argsort(template, dim=1)
    ranks = torch.argsort(order, dim=1)
    return torch.gather(q_sorted, 1, ranks)


def summarize_acc_npz(npz_path: Path, leads: list[int]) -> dict:
    z = np.load(npz_path)
    out = {
        "ocean_sst_rmse_1_84": float(np.sqrt(np.nanmean(z["sst_se"][:, :84]))),
        "vs_sst": float(np.nanmean(z["vs_sst"])) if "vs_sst" in z else float("nan"),
    }
    zleads = list(z["leads"])
    for h in leads:
        li = zleads.index(h)
        ob = z["dhw_obs"][:, li]
        fc = z["dhw_fc"][:, li]
        sd = z["dhw_sd"][:, li]
        crps = z["dhw_crps"][:, li]
        p4, p8 = z["p4"][:, li], z["p8"][:, li]
        o4, o8 = (ob >= 4.0).astype(np.float64), (ob >= 8.0).astype(np.float64)
        rmse = float(np.sqrt(np.mean((fc - ob) ** 2)))
        spread = float(np.sqrt(np.mean(sd ** 2)))
        pos = ob > 0.0
        out[str(h)] = {
            "crps": float(np.mean(crps)),
            "pos_crps": float(np.mean(crps[pos])) if pos.any() else float("nan"),
            "bs4_x100": float(np.mean((p4 - o4) ** 2) * 100.0),
            "bs8_x100": float(np.mean((p8 - o8) ** 2) * 100.0),
            "dhw_rmse": rmse,
            "ssr": float(spread / max(rmse, 1e-9)),
            "area4_crps": float(np.mean(z["area4_crps"][:, li])) if "area4_crps" in z else float("nan"),
            "area8_crps": float(np.mean(z["area8_crps"][:, li])) if "area8_crps" in z else float("nan"),
            "pool1_crps": float(np.mean(z["pool1_crps"][:, li])) if "pool1_crps" in z else float("nan"),
            "pool2_crps": float(np.mean(z["pool2_crps"][:, li])) if "pool2_crps" in z else float("nan"),
            "es_dhw": float(np.mean(z["es_dhw"][:, li])) if "es_dhw" in z else float("nan"),
        }
    return out


def run_region_source(region: str, source: str, seed: int, out_dir: Path, save_exports: bool = True):
    t0 = time.time()
    d, base_fn, tag = load_base(region, source, seed)
    out_json = out_dir / f"postproc_{region}_{tag}.json"
    if out_json.exists():
        print(f"[SKIP] {out_json.name} exists", flush=True)
        return json.loads(out_json.read_text())

    reef = torch.nonzero(T.reef_mask(d)).squeeze(1)
    leads = [h for h in LEADS if h <= d.pred_len]
    res = {"region": region, "source": source, "seed": seed, "tag": tag, "methods": {}}

    # ---- 1 & 2: Direct DHW cEMOS and Quantile Regression ----
    print(f"[{region}/{tag}] Collecting direct DHW features...", flush=True)
    Xv, yv = collect_direct_dhw_features(d, base_fn, "val", reef, leads)
    Xt, yt = collect_direct_dhw_features(d, base_fn, "test", reef, leads)

    print(f"[{region}/{tag}] Fitting direct_emos (left-censored NGR)...", flush=True)
    ens_emos, ana_emos, emos_params = fit_and_eval_direct_emos(Xv, yv, Xt, yt, leads)
    res["methods"]["direct_emos"] = summarize_dhw_members(ens_emos, yt, leads, analytical=ana_emos)
    res["direct_emos_params"] = emos_params
    if save_exports:
        acc_e = RM.Accumulator(d, d.pred_len)
        for i in range(0, Xt.shape[0], 256):
            acc_e.dhw_stats(ens_emos[i:i + 256], yt[i:i + 256])
            for k in (4, 8):
                a_m = (ens_emos[i:i + 256] >= k).float().mean(-1)
                a_o = (yt[i:i + 256] >= k).float().mean(-1)
                acc_e.add(f"area{k}_obs", a_o)
                acc_e.add(f"area{k}_fc", a_m.mean(1))
                acc_e.add(f"area{k}_crps", RM.crps_any(a_m, a_o))
        acc_e.out["sst_se"] = [torch.full((Xt.shape[0], d.pred_len), float("nan"))]
        acc_e.save(ROOT / "exports" / region / f"rev_m3b_direct_emos_{tag}.npz",
                   {"method": "direct_emos", "source": source, "seed": seed}, N_MEMBERS)

    print(f"[{region}/{tag}] Fitting direct_qreg (16-quantile regression)...", flush=True)
    ens_qreg = fit_and_eval_direct_qreg(Xv, yv, Xt, leads)
    res["methods"]["direct_qreg"] = summarize_dhw_members(ens_qreg, yt, leads)
    if save_exports:
        acc_q = RM.Accumulator(d, d.pred_len)
        for i in range(0, Xt.shape[0], 256):
            acc_q.dhw_stats(ens_qreg[i:i + 256], yt[i:i + 256])
            for k in (4, 8):
                a_m = (ens_qreg[i:i + 256] >= k).float().mean(-1)
                a_o = (yt[i:i + 256] >= k).float().mean(-1)
                acc_q.add(f"area{k}_obs", a_o)
                acc_q.add(f"area{k}_fc", a_m.mean(1))
                acc_q.add(f"area{k}_crps", RM.crps_any(a_m, a_o))
        acc_q.out["sst_se"] = [torch.full((Xt.shape[0], d.pred_len), float("nan"))]
        acc_q.save(ROOT / "exports" / region / f"rev_m3b_direct_qreg_{tag}.npz",
                   {"method": "direct_qreg", "source": source, "seed": seed}, N_MEMBERS)
    del Xv, yv, Xt, yt, ens_emos, ens_qreg, ana_emos
    torch.cuda.empty_cache()

    # ---- 3 & 4: Marginal SST EMOS + Schaake Shuffle & ECC-Q (LIM rank template) ----
    print(f"[{region}/{tag}] Fitting marginal SST EMOS + Schaake Shuffle & ECC...", flush=True)
    alpha, beta, sig = fit_marginal_emos_sst(base_fn, d)
    probs = (torch.arange(N_MEMBERS, device=d.device, dtype=torch.float32) + 0.5) / N_MEMBERS
    z_q = normal_icdf(probs).view(1, N_MEMBERS, 1, 1)  # ascending quantiles

    schaake_tab = build_schaake_templates(d, N_MEMBERS)
    doy_all = torch.as_tensor(d.dates.dayofyear.values - 1, device=d.device, dtype=torch.long)
    lim = LIM(d, n_eof=30, tau0=7)
    gen_ecc = torch.Generator(device=d.device).manual_seed(777)

    acc_sch = RM.Accumulator(d, d.pred_len)
    acc_ecc = RM.Accumulator(d, d.pred_len)
    lead_arange = torch.arange(d.pred_len, device=d.device)

    with torch.no_grad():
        for starts in d.iterate("test", 8, shuffle=False):
            clim = d.clim_at(starts)
            f_cal = alpha + beta * (base_fn(starts) - clim)  # [B, S, N] calibrated anomaly
            q_anom = f_cal.unsqueeze(1) + sig.unsqueeze(0).unsqueeze(1) * z_q  # [B, M, S, N] sorted along M
            # Schaake template: historical training-period anomalies starting on matched calendar DOY
            doys = doy_all[starts]                           # [B]
            h_starts = schaake_tab[doys]                     # [B, M]
            # Gather historical SST anomalies d.x[h_starts + l] -> [B, M, S, N]
            h_idx = h_starts.unsqueeze(-1) + lead_arange.view(1, 1, -1)  # [B, M, S]
            tmpl_sch = d.x[h_idx]                            # [B, M, S, N]
            mem_sch = clim.unsqueeze(1) + apply_rank_template(q_anom, tmpl_sch)
            acc_sch.members(starts, mem_sch)

            # ECC template: LIM 16-member spatiotemporal trajectories
            tmpl_ecc = lim.members(starts, d.pred_len, N_MEMBERS, gen_ecc)  # [B, M, S, N] normalised
            mem_ecc = clim.unsqueeze(1) + apply_rank_template(q_anom, tmpl_ecc)
            acc_ecc.members(starts, mem_ecc)

    p_sch = ROOT / "exports" / region / f"rev_m3b_emos_schaake_{tag}.npz"
    p_ecc = ROOT / "exports" / region / f"rev_m3b_emos_ecc_{tag}.npz"
    acc_sch.save(p_sch, {"method": "emos_schaake", "source": source, "seed": seed}, N_MEMBERS)
    acc_ecc.save(p_ecc, {"method": "emos_ecc", "source": source, "seed": seed}, N_MEMBERS)
    res["methods"]["emos_schaake"] = summarize_acc_npz(p_sch, leads)
    res["methods"]["emos_ecc"] = summarize_acc_npz(p_ecc, leads)

    # Also compute exact twCRPS for Schaake & ECC from a quick pass? Already in res via CRPS; add twcrps via direct check:
    # ---- 5: Historical Analog Ensemble (if analog table exists) ----
    if d.analog_tab is not None:
        print(f"[{region}/{tag}] Running Historical Analog Ensemble (16 nearest analogs)...", flush=True)
        acc_ana = RM.Accumulator(d, d.pred_len)
        with torch.no_grad():
            for starts in d.iterate("test", 8, shuffle=False):
                base_degc = base_fn(starts)                           # [B, S, N]
                a_starts = d.analog_starts(starts, N_MEMBERS)         # [B, M]
                # analog_residuals returns normalised residuals; convert to degC by multiplying d.scale
                r_degc = d.analog_residuals(a_starts) * d.scale.view(1, 1, 1, -1)
                # Center residuals around 0 so the ensemble preserves the first-guess mean path, or raw?
                # Report standard Analog Ensemble (raw residuals add analog bias correction too!)
                mem_ana = base_degc.unsqueeze(1) + r_degc
                acc_ana.members(starts, mem_ana)
        p_ana = ROOT / "exports" / region / f"rev_m3b_analog_ens_{tag}.npz"
        acc_ana.save(p_ana, {"method": "analog_ens", "source": source, "seed": seed}, N_MEMBERS)
        res["methods"]["analog_ens"] = summarize_acc_npz(p_ana, leads)

    res["seconds"] = round(time.time() - t0, 1)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=2))
    print(f"[{region}/{tag}] DONE in {res['seconds']}s -> {out_json.name}", flush=True)
    for mname, md in res["methods"].items():
        if "84" in md:
            m84 = md["84"]
            print(f"  {mname:15s}: CRPS84={m84['crps']:.4f} BS4={m84['bs4_x100']:.2f} "
                  f"RMSE84={m84['dhw_rmse']:.3f} SSR={m84['ssr']:.2f} "
                  f"Area4_CRPS={m84.get('area4_crps', float('nan')):.4f}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", required=True)
    ap.add_argument("--source", required=True, choices=["dp", "det", "modal_mu"])
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out_dir", default=str(ROOT / "results" / "tgrs_major" / "postproc"))
    ap.add_argument("--no_exports", action="store_true")
    c = ap.parse_args()
    run_region_source(c.region, c.source, c.seed, Path(c.out_dir), save_exports=not c.no_exports)


if __name__ == "__main__":
    main()
