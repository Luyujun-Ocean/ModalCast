#!/usr/bin/env python3
"""Train and evaluate Damped Persistence + Stochastic Modal Decoder (SMD) under the exact ModalCast protocol.

Tests whether a frozen classical damped-persistence first guess paired with the unchanged 27,089-parameter SMD
matches or trails iTransformer + SMD across all four reef regions and three seeds (2026-2028), on all 3,570 daily
test issue dates (2016-2025).
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train as T
from coral.data import RegionData
from coral.metrics import DHW_WINDOW, fair_crps, forecast_dhw
from coral.models.ours import ModalDecoder


class DampedPersistBase(nn.Module):
    """Frozen training-period damped-persistence first guess: bg + rho * (x_t0 - bg)."""

    def __init__(self, rho: torch.Tensor):
        super().__init__()
        self.register_buffer("rho", rho.detach().clone(), persistent=False)

    def forward(self, x: torch.Tensor, bg: torch.Tensor) -> torch.Tensor:
        return bg + self.rho.unsqueeze(0) * (x[:, -1:] - bg)


def fair_crps_np(ens: np.ndarray, obs: np.ndarray) -> np.ndarray:
    M = ens.shape[-1]
    t1 = np.abs(ens - obs[..., None]).mean(axis=-1)
    s = np.sort(ens, axis=-1)
    coef = (2 * np.arange(M) - M + 1).astype(np.float64)
    pair = (s * coef).sum(axis=-1) / (M * (M - 1))
    return t1 - pair


@torch.no_grad()
def eval_val_mae(d: RegionData, model: nn.Module, eval_members: int = 16) -> float:
    model.eval()
    gen = torch.Generator(device="cuda").manual_seed(12345)
    se_sum, n_tot = 0.0, 0
    for starts in d.iterate("val", 16, shuffle=False):
        x, _ = d.batch(starts)
        bg = d.background(starts)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x, n_members=eval_members, generator=gen, bg=bg)
        members = T.members_degc(d, out.float(), starts)
        pred = members.mean(1)
        true = d.truth_degc(starts)
        se_sum += (pred - true).abs().sum().item()
        n_tot += true.numel()
    return se_sum / n_tot


@torch.no_grad()
def eval_test_daily(d: RegionData, model: nn.Module, reef: torch.Tensor, eval_members: int = 16) -> dict:
    """Evaluate on all 3,570 daily test issue dates (2016-2025) matching Table III exact metrics."""
    model.eval()
    gen = torch.Generator(device="cuda").manual_seed(777)
    leads = [28, 56, 84]
    li = torch.as_tensor([h - 1 for h in leads], device="cuda")

    # Accumulators
    sst_ocean_se = 0.0
    sst_ocean_n = 0
    sst_reef_se = 0.0
    sst_reef_n = 0

    crps_sum = np.zeros(3, dtype=np.float64)
    b4_sum = np.zeros(3, dtype=np.float64)
    b8_sum = np.zeros(3, dtype=np.float64)
    dhw_se_sum = np.zeros(3, dtype=np.float64)
    dhw_var_sum = np.zeros(3, dtype=np.float64)
    area4_crps_sum = np.zeros(3, dtype=np.float64)
    n_cell_tot = 0
    n_issue_tot = 0

    for starts in d.iterate("test", 16, shuffle=False):
        x, _ = d.batch(starts)
        bg = d.background(starts)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x, n_members=eval_members, generator=gen, bg=bg)
        members = T.members_degc(d, out.float(), starts)  # [B, M, S, N]
        pred_mean = members.mean(1)                       # [B, S, N]
        true = d.truth_degc(starts)                       # [B, S, N]

        diff = pred_mean - true
        sst_ocean_se += (diff ** 2).sum().item()
        sst_ocean_n += diff.numel()
        diff_r = diff[:, :, reef]
        sst_reef_se += (diff_r ** 2).sum().item()
        sst_reef_n += diff_r.numel()

        hist = d.observed_history(starts, DHW_WINDOW)[:, :, reef]   # [B, 84, R]
        mmm_r = d.mmm_t[reef]                                        # [R]
        obs_dhw = forecast_dhw(hist, true[:, :, reef], mmm_r)[:, li] # [B, 3, R]

        B, M, S, _ = members.shape
        mem_r = members[:, :, :, reef]  # [B, M, S, R]
        dhw_m = torch.stack(
            [forecast_dhw(hist, mem_r[:, m], mmm_r)[:, li] for m in range(M)],
            dim=1,
        )  # [B, M, 3, R]

        dhw_mean = dhw_m.mean(1)                                  # [B, 3, R]
        dhw_var = dhw_m.var(1, unbiased=True)                     # [B, 3, R]
        p4 = (dhw_m >= 4.0).float().mean(1)                       # [B, 3, R]
        p8 = (dhw_m >= 8.0).float().mean(1)                       # [B, 3, R]
        o4 = (obs_dhw >= 4.0).float()
        o8 = (obs_dhw >= 8.0).float()

        # Fair CRPS per [B, 3, R]
        c_val = fair_crps(dhw_m, obs_dhw)                         # [B, 3, R]
        # Regional alert-area CRPS: fraction of reef cells with DHW >= 4
        area4_m = (dhw_m >= 4.0).float().mean(-1)                 # [B, M, 3]
        area4_obs = o4.mean(-1)                                   # [B, 3]
        a4_c = fair_crps(area4_m, area4_obs)                      # [B, 3]

        crps_sum += c_val.sum(dim=(0, 2)).double().cpu().numpy()
        b4_sum += ((p4 - o4) ** 2).sum(dim=(0, 2)).double().cpu().numpy()
        b8_sum += ((p8 - o8) ** 2).sum(dim=(0, 2)).double().cpu().numpy()
        dhw_se_sum += ((dhw_mean - obs_dhw) ** 2).sum(dim=(0, 2)).double().cpu().numpy()
        dhw_var_sum += dhw_var.sum(dim=(0, 2)).double().cpu().numpy()
        area4_crps_sum += a4_c.sum(dim=0).double().cpu().numpy()
        n_cell_tot += B * int(reef.sum().item())
        n_issue_tot += B

    res = {
        "n_issues": n_issue_tot,
        "ocean_sst_rmse_1_84": float(np.sqrt(sst_ocean_se / sst_ocean_n)),
        "reef_sst_rmse_1_84": float(np.sqrt(sst_reef_se / sst_reef_n)),
    }
    for i, h in enumerate(leads):
        rmse = float(np.sqrt(dhw_se_sum[i] / n_cell_tot))
        spread = float(np.sqrt(dhw_var_sum[i] / n_cell_tot))
        res[f"crps_{h}"] = float(crps_sum[i] / n_cell_tot)
        res[f"bs4_{h}_x100"] = float(b4_sum[i] / n_cell_tot * 100.0)
        res[f"bs8_{h}_x100"] = float(b8_sum[i] / n_cell_tot * 100.0)
        res[f"rmse_{h}"] = rmse
        res[f"ssr_{h}"] = float(spread / rmse)
        res[f"area4_crps_{h}"] = float(area4_crps_sum[i] / n_issue_tot)
    return res


def run_one(region: str, seed: int, out_dir: Path, epochs: int = 20, patience: int = 5):
    out_file = out_dir / f"dp_smd_{region}_seed{seed}.json"
    if out_file.exists():
        print(f"[{region} seed={seed}] exists, loading", flush=True)
        return json.loads(out_file.read_text())

    T.set_seed(seed)
    d = RegionData(region, 84, 84, norm="anom", test_stride=1)
    reef = T.reef_mask(d)
    rho = d.dp_rho()
    base = DampedPersistBase(rho)
    model = ModalDecoder(
        base, seq_len=84, pred_len=84, H=d.H, W=d.W, ocean_idx=d.ocean_idx,
        lat=d.lat, lon=d.lon, d_model=64, n_modes=16, noise_scale=4,
        omega_mod=0.05, noise="modal", residual=True, noise_state="state",
        residual_out=True, use_geo=True,
    ).cuda()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    a = argparse.Namespace(loss="crps", norm="anom", lam=1.0, gamma=1.0, beta=0.0, loss_w="obs")

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    bs = 8
    steps = len(range(0, len(d.splits["train"].starts), bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, epochs=epochs,
                                                steps_per_epoch=steps, pct_start=0.3)

    best, best_state, wait = float("inf"), None, 0
    ep_times, history = [], []
    for ep in range(epochs):
        model.train()
        t0, losses = time.time(), []
        for starts in d.iterate("train", bs, shuffle=True):
            x, y = d.batch(starts)
            bg = d.background(starts)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(x, n_members=8, bg=bg)
            loss = T.loss_fn(a, d, pred.float(), y, starts)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
        torch.cuda.synchronize()
        dt = time.time() - t0
        ep_times.append(dt)
        val_mae = eval_val_mae(d, model, eval_members=16)
        history.append({"epoch": ep + 1, "train_loss": float(np.mean(losses)), "val_mae": val_mae, "sec": dt})
        print(f"[{region} s{seed}] ep{ep+1:02d} loss={np.mean(losses):.4f} val_mae={val_mae:.4f} ({dt:.1f}s)", flush=True)
        if val_mae < best:
            best, wait = val_mae, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    t_eval = time.time()
    test_res = eval_test_daily(d, model, reef, eval_members=16)
    eval_sec = time.time() - t_eval
    rec = {
        "region": region, "seed": seed, "params": n_params,
        "best_epoch": int(min(history, key=lambda h: h["val_mae"])["epoch"]),
        "sec_per_epoch": float(np.mean(ep_times)),
        "eval_sec": eval_sec,
        "test": test_res,
        "history": history,
    }
    out_file.write_text(json.dumps(rec, indent=2))
    print(f"[{region} s{seed}] DONE crps84={test_res['crps_84']:.4f} bs4_84={test_res['bs4_84_x100']:.2f} "
          f"rmse84={test_res['rmse_84']:.3f} ssr84={test_res['ssr_84']:.2f} "
          f"sst={test_res['ocean_sst_rmse_1_84']:.3f} ({eval_sec:.1f}s eval)", flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regions", nargs="+", default=["SCS", "CT", "GBR", "CAR"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    args = ap.parse_args()
    out_dir = ROOT / "results" / "tgrs_rev2" / "dp_smd"
    out_dir.mkdir(parents=True, exist_ok=True)
    recs = []
    for reg in args.regions:
        for s in args.seeds:
            recs.append(run_one(reg, s, out_dir))
    if len(recs) == 12:
        keys = ["ocean_sst_rmse_1_84", "reef_sst_rmse_1_84",
                "crps_28", "crps_56", "crps_84",
                "bs4_28_x100", "bs4_56_x100", "bs4_84_x100",
                "rmse_28", "rmse_56", "rmse_84", "ssr_84", "area4_crps_84"]
        agg = {k: float(np.mean([r["test"][k] for r in recs])) for k in keys}
        by_reg = {reg: {k: float(np.mean([r["test"][k] for r in recs if r["region"] == reg])) for k in keys}
                  for reg in ["SCS", "CT", "GBR", "CAR"]}
        by_seed_crps84 = [float(np.mean([r["test"]["crps_84"] for r in recs if r["seed"] == s])) for s in (2026, 2027, 2028)]
        summary = {"mean": agg, "by_region": by_reg, "seed_crps84": by_seed_crps84,
                   "seed_crps84_sd": float(np.std(by_seed_crps84, ddof=1))}
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        print("=== 4-REGION 3-SEED SUMMARY (Damped Persistence + SMD) ===")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
