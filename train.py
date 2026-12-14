#!/usr/bin/env python3
"""Train and evaluate one model on one region / horizon / seed.

Examples
  python train.py --region SCS --model reefformer --pred_len 28
  python train.py --region SCS --model piformer --norm z --loss mae --patch_h 4 --patch_w 4
  python train.py --region SCS --model persistence --pred_len 84
Writes results/<region>/<run name>.json (and the best checkpoint unless --no_ckpt).
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.flop_counter import FlopCounterMode

from coral.data import RegionData
from coral.metrics import DHW_WINDOW, Evaluator, fair_crps
from coral.models.baselines import SOFTS, BandLinear, DLinear, ITransformer, PatchTST, TimeMixer, TimesNet
from coral.data import LAG_INDICES, N_LAGS
from coral.models.ours import (AnalogDecoder, DiffusionDecoder, ModalDecoder, ReefFormer, StaticStochastic, TeleWrap,
                               TokenNoiseITransformer)
from coral.models.piformer import PiFormer

ROOT = Path(__file__).resolve().parent
REEF_CSV = ROOT / "data" / "external" / "global_bleaching_events_v1_main.csv"  # copy of the Reef Check table
NON_LEARNED = {"persistence", "climatology", "dampedpersist"}
N_ANALOGS = 16   # analog years retrieved per sample (module A; scripts/build_analogs.py)


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--region", default="SCS")
    p.add_argument("--model", default="reefformer",
                   choices=["reefformer", "crformer", "piformer", "itransformer", "patchtst", "dlinear", "bandlinear",
                            "timesnet", "timemixer", "softs", "deepar", "mpsgcn",
                            *NON_LEARNED])
    p.add_argument("--seq_len", type=int, default=84)
    p.add_argument("--pred_len", type=int, default=28)
    p.add_argument("--norm", default="anom", choices=["anom", "z"])
    p.add_argument("--loss", default="stress", choices=["mae", "stress", "crps"],
                   help="crps: stress-weighted fair CRPS of the members + CRPS of accumulated HotSpot")
    p.add_argument("--lam", type=float, default=1.0, help="HotSpot weight in the pointwise term")
    p.add_argument("--gamma", type=float, default=1.0, help="weight of the cumulative HotSpot term")
    p.add_argument("--beta", type=float, default=0.0, help="crps loss: weight of the ensemble-mean MAE term")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.0, help="AdamW weight decay")
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--d_model", type=int, default=None)
    p.add_argument("--d_ff", type=int, default=None)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--scales", default="2x2,4x4,8x8")
    p.add_argument("--no_mask", action="store_true")
    p.add_argument("--no_inter", action="store_true")
    p.add_argument("--no_drivers", action="store_true", help="drop climate-index tokens")
    p.add_argument("--no_skip", action="store_true", help="drop the linear skip path")
    p.add_argument("--bands", action="store_true", help="ReefFormer input: causal multi-band decomposition")
    p.add_argument("--head", default="linear", choices=["linear", "modal"], help="ReefFormer output head")
    p.add_argument("--modes", type=int, default=16, help="number of modes for --head modal")
    p.add_argument("--omega_mod", type=float, default=0.05,
                   help="bound of the state-dependent frequency shift of the modes (rad/day)")
    p.add_argument("--members", type=int, default=0, help="training ensemble size (>0: stochastic forcing)")
    p.add_argument("--no_mjo", action="store_true", help="drop the MJO (ROMI) driver tokens")
    p.add_argument("--noise_scale", type=int, default=4, help="coarse-grid cells per noise cell (4 = 1 deg)")
    p.add_argument("--variance_norm", action="store_true", help="normalize exact bilinear interpolation variance")
    p.add_argument("--residual_kind", choices=["modal", "mlp", "linear"], default="modal")
    p.add_argument("--no_revin", action="store_true", help="disable iTransformer window normalization")
    p.add_argument("--basin_rank", type=int, default=0, choices=[0, 5, 10])
    p.add_argument("--data_dir", default="", help="alternate processed dataset, recorded with the run")
    p.add_argument("--margin", action="store_true",
                   help="CRformer: also give the decoder the climatological threshold distance (clim - MMM)")
    p.add_argument("--eval_horizons", default="",
                   help="comma list, e.g. 28,56,84: also score the first h leads of a longer forecast")
    p.add_argument("--noise", default="modal", choices=["modal", "gauss", "analog", "none", "time_only", "space_only"],
                   help="stochastic decoder: modal forcing (ours), independent Gaussian draws (baseline), "
                        "time_only (temporal AR(1), spatially independent), space_only (coarse spatial, "
                        "temporally i.i.d.), or analog-seeded members")
    p.add_argument("--tau_init", default="",
                   help="comma-separated 'lo,hi' initial decay-time range (days) for ModalHead (default 2,400)")
    p.add_argument("--freeze_mean_from", default="",
                   help="ModalDecoder: load base/embed/geo/norm/head from this checkpoint stem (same region), "
                        "freeze them so the deterministic mean path mu_n is identical, and train only noise.*")
    p.add_argument("--freeze_base_from", default="",
                   help="load and freeze model.base from this deterministic checkpoint stem (same region)")
    p.add_argument("--decoder", default="none", choices=["none", "modal", "analog", "gauss", "diffusion"],
                   help="non-CRformer backbones: modal = attach the Stochastic Modal Decoder of CRformer "
                        "(state-dependent modal residual + forcing); with --members 0 only the modal residual; "
                        "with --noise gauss independent Gaussian draws replace the modal forcing (ablation); "
                        "analog = analog-seeded members (module A); gauss = generic parametric probabilistic "
                        "head (state-dependent per-cell, per-lead sigma, independent draws, no modal residual)")
    p.add_argument("--noise_state", default="state", choices=["state", "geo"],
                   help="--decoder modal ablation: geo = forcing parameters from the cell location only "
                        "(the modal residual keeps the state embedding)")
    p.add_argument("--no_residual", action="store_true",
                   help="--decoder modal ablation: drop the modal residual, keep the state-dependent forcing")
    p.add_argument("--no_geo", action="store_true",
                   help="--decoder modal ablation: zero the latitude/longitude features of the decoder")
    p.add_argument("--analog_tokens", action="store_true",
                   help="module A, CRformer backbone: every cell attends over the analog years of the current "
                        "state (recent-anomaly mismatch + what followed), zero-initialised")
    p.add_argument("--token_noise", action="store_true",
                   help="route B, iTransformer + --decoder modal: stochastic token attention (members generated "
                        "inside the encoder, before its last layer); with --noise none no output forcing")
    p.add_argument("--static_noise", action="store_true",
                   help="ReefFormer ablation: deterministic ReefFormer + static (state-independent) noise")
    p.add_argument("--eval_members", type=int, default=16, help="ensemble size for evaluation")
    p.add_argument("--anchor", default="none", choices=["none", "mean", "meanstd", "background"],
                   help="background: any model forecasts the departure from the trailing-365-d "
                        "mean anomaly, which is added back (requires --norm anom)")
    p.add_argument("--dp_base", action="store_true",
                   help="deterministic path = damped persistence (training-period coefficients) + learned "
                        "residual; the residual's output layers start at zero (requires --norm anom)")
    p.add_argument("--warm_aug", default="",
                   help="'lo,hi' in degC: training-time uniform level shift of the look-back window and the "
                        "target (counterfactual warming); empty = off")
    p.add_argument("--stop_metric", default="mae", choices=["mae", "dhw", "crps", "dhw_crps"],
                   help="validation score for early stopping: ensemble-mean MAE (default), (expected) DHW RMSE, "
                        "SST CRPS, or 84-day DHW CRPS (DHW MAE for deterministic point models)")
    p.add_argument("--loss_w", default="obs", choices=["obs", "tw"],
                   help="obs: score weighted by (1 + lam * observed HotSpot) (improper); tw: score + lam * the "
                        "same score of max(., MMM) (threshold-weighted, proper)")
    p.add_argument("--telelag", action="store_true",
                   help="M2 Lagged Teleconnection Pathway: 30-day block means of NINO34/DMI/NTA/ATL3 at lags "
                        "0-12 months -> low-rank, lead-smooth correction (zero at initialisation)")
    p.add_argument("--telelag_free", action="store_true",
                   help="ablation of --telelag: per-cell, per-lead output instead of the low-rank, lead-smooth one")
    p.add_argument("--lag_concat", action="store_true",
                   help="control C2 (CRformer): the same lagged indices added as extra tokens of the inter-area "
                        "attention")
    p.add_argument("--eval_only", action="store_true", help="load this run's checkpoint and score val and test")
    p.add_argument("--weights_from", default="",
                   help="with --eval_only: score the checkpoint of the same run trained in this other region "
                        "(zero-shot spatial transfer); the result file gets the suffix _from<REGION>")
    p.add_argument("--train_end", type=int, default=0,
                   help="last training year (default: the split of scripts/regions.py); normalisation, "
                        "climatology, MMM and damped-persistence coefficients stay on the original training years")
    p.add_argument("--stop_after", type=int, default=0,
                   help="train exactly this many epochs of the --epochs schedule and keep the final weights")
    p.add_argument("--stop_after_from", default="",
                   help="set --stop_after to the best epoch recorded in this result stem (same region)")
    p.add_argument("--no_test", action="store_true", help="development run: evaluate val only")
    p.add_argument("--patch_h", type=int, default=4)
    p.add_argument("--patch_w", type=int, default=4)
    p.add_argument("--max_steps", type=int, default=0, help="debug: cap steps per epoch")
    p.add_argument("--tag", default="main")
    p.add_argument("--no_ckpt", action="store_true")
    p.add_argument("--skip_existing", action="store_true", help="exit if this run's result exists")
    a = p.parse_args(argv)
    if a.model == "crformer":  # paper name; "reefformer" is the internal name used in result files
        a.model = "reefformer"
    if a.model == "piformer" and a.d_model is None:  # here, not in main(), so run_name() agrees everywhere
        a.d_model = 16
    return a


def warm_range(a):
    """(lo, hi) of the warming augmentation in degC, or None."""
    w = getattr(a, "warm_aug", "")
    return tuple(float(v) for v in w.split(",")) if w else None


def parse_defaults():
    return parse([])


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def build_model(a, d: RegionData):
    if a.model == "deepar":
        from coral.models.review_revision import DeepAR
        return DeepAR(a.seq_len, a.pred_len)
    if a.model == "mpsgcn":
        from coral.models.review_revision import OfficialMPSGCN
        return OfficialMPSGCN(a.seq_len, a.pred_len, d.N)
    kw = dict(seq_len=a.seq_len, pred_len=a.pred_len)
    opt = {k: v for k, v in (("d_model", a.d_model), ("d_ff", a.d_ff), ("dropout", a.dropout))
           if v is not None}
    if a.model == "reefformer":
        scales = [tuple(int(v) for v in s.split("x")) for s in a.scales.split(",")]
        if a.static_noise and a.members:
            inner = argparse.Namespace(**{**vars(a), "members": 0, "static_noise": False})
            return StaticStochastic(build_model(inner, d), a.pred_len, d.H, d.W, d.ocean_idx, d.lat, d.lon)
        return ReefFormer(**kw, H=d.H, W=d.W, ocean_idx=d.ocean_idx, lat=d.lat, lon=d.lon,
                          scales=scales, use_mask=not a.no_mask, use_inter=not a.no_inter,
                          n_drivers=0 if a.no_drivers else len(d.driver_names),
                          use_skip=not a.no_skip, n_bands=4 if a.bands else 0,
                          head=a.head, n_modes=a.modes, stochastic=a.members > 0, noise=a.noise,
                          use_margin=a.margin, noise_scale=a.noise_scale,
                          omega_mod=getattr(a, "omega_mod", 0.05),
                          anchor=a.anchor if a.anchor in ("mean", "meanstd") else "none",
                          use_telelag=getattr(a, "telelag", False), telelag_free=getattr(a, "telelag_free", False),
                          lag_concat=getattr(a, "lag_concat", False), n_lag_idx=len(LAG_INDICES), n_lags=N_LAGS,
                          analog_tokens=getattr(a, "analog_tokens", False), layers=a.layers, **opt)
    if a.model == "piformer":   # wrapped below like the other backbones (cross-backbone decoder runs)
        base = PiFormer(**kw, H=d.H, W=d.W, ocean_idx=d.ocean_idx, patch_h=a.patch_h,
                        patch_w=a.patch_w, **opt)
    else:
        base = {"itransformer": TokenNoiseITransformer if getattr(a, "token_noise", False) else ITransformer,
                "patchtst": PatchTST, "dlinear": DLinear, "timesnet": TimesNet, "timemixer": TimeMixer,
                "softs": SOFTS, "bandlinear": BandLinear}[a.model](
            **kw, **opt, **({"n_vars": d.N} if a.model == "timesnet" else {}))
    if getattr(a, "no_revin", False):
        base.disable_revin = True
    if getattr(a, "telelag", False):  # M2 attached to a point forecaster, before any decoder
        base = TeleWrap(base, a.pred_len, d.ocean_idx, d.lat, d.lon, len(LAG_INDICES), N_LAGS,
                        free=getattr(a, "telelag_free", False))
    if getattr(a, "decoder", "none") == "diffusion":          # generative baseline (TMDM-style residual diffusion)
        return DiffusionDecoder(base, a.seq_len, a.pred_len, d.lat, d.lon, d.ocean_idx)
    if getattr(a, "token_noise", False) and getattr(a, "decoder", "none") == "none":
        return base                    # noise-injection ensemble: members from perturbed encoder tokens only
    if getattr(a, "decoder", "none") == "analog" and a.members:   # module A on another backbone
        return AnalogDecoder(base, a.pred_len)
    if getattr(a, "decoder", "none") in ("modal", "gauss"):  # cross-backbone transfer of the decoder
        gauss_head = a.decoder == "gauss"
        tau_min, tau_max = (2.0, 400.0)
        if getattr(a, "tau_init", ""):
            tau_min, tau_max = (float(v) for v in a.tau_init.split(","))
        noise_kind = "gauss" if gauss_head else a.noise
        wrapped = ModalDecoder(base, a.seq_len, a.pred_len, d.H, d.W, d.ocean_idx, d.lat, d.lon,
                            n_modes=a.modes, noise_scale=a.noise_scale, omega_mod=getattr(a, "omega_mod", 0.05),
                            noise=noise_kind,
                            residual=not gauss_head, noise_state=getattr(a, "noise_state", "state"),
                            residual_out=not getattr(a, "no_residual", False),
                            use_geo=not getattr(a, "no_geo", False),
                            tau_min=tau_min, tau_max=tau_max)
        from coral.models.review_revision import BasinNoise, MatchedResidual
        if getattr(a, "residual_kind", "modal") != "modal":
            old_head = wrapped.head
            wrapped.head = MatchedResidual(64, a.pred_len, a.modes, a.residual_kind)
            with torch.no_grad():
                wrapped.head.log_tau.copy_(old_head.log_tau)
                wrapped.head.omega.copy_(old_head.omega)
        if getattr(a, "variance_norm", False) and hasattr(wrapped.noise, "scale"):
            from coral.models.review_revision import interpolation_sd
            noise = wrapped.noise
            noise.variance_norm = True
            noise.register_buffer("interp_sd", interpolation_sd(noise.Hc, noise.Wc, noise.scale, d.H, d.W), persistent=False)
        if getattr(a, "basin_rank", 0):
            path = Path(os.environ.get("MODALCAST_DATA_DIR", str(ROOT / "data" / "processed"))) / f"{d.region}_eof.npz"
            eof = np.load(path)["eof"][:, :a.basin_rank]
            wrapped.noise = BasinNoise(wrapped.noise, eof, 64)
        return wrapped
    if a.members:  # control: same stochastic forcing, but with static (state-independent) parameters
        return StaticStochastic(base, a.pred_len, d.H, d.W, d.ocean_idx, d.lat, d.lon)
    return base


def zero_output(model):
    """--dp_base: start the learned residual at zero, so training starts from damped persistence."""
    m = model.base if isinstance(model, (StaticStochastic, ModalDecoder, AnalogDecoder)) else model
    if isinstance(m, TeleWrap):
        m = m.base
    if isinstance(m, ReefFormer):
        layers = [m.skip, m.head.z0 if m.head_type == "modal" else m.head]
    elif isinstance(m, DLinear):
        layers = [m.seasonal, m.trend]
    else:
        layers = []
    for layer in layers:
        if layer is not None:
            torch.nn.init.zeros_(layer.weight)
            torch.nn.init.zeros_(layer.bias)


def reef_mask(d: RegionData) -> torch.Tensor:
    """Ocean tokens nearest to each Reef Check survey site in the region."""
    df = pd.read_csv(REEF_CSV, usecols=["latitude", "longitude"]).drop_duplicates()
    oy, ox = np.divmod(d.ocean_idx, d.W)
    olat, olon = d.lat[oy], d.lon[ox]
    m = np.zeros(d.N, dtype=bool)
    inside = df[(df.latitude.between(d.lat[0] - 0.125, d.lat[-1] + 0.125))
                & (df.longitude.between(d.lon[0] - 0.125, d.lon[-1] + 0.125))]
    for la, lo in inside.itertuples(index=False):
        m[np.argmin((olat - la) ** 2 + (olon - lo) ** 2)] = True
    return torch.as_tensor(m, device=d.device)


def members_degc(d, members, starts):
    """[B, M, S, N] normalised -> degC."""
    B, M = members.shape[:2]
    return d.to_degc(members.flatten(0, 1), starts.repeat_interleave(M)).view(members.shape)


def mmm_threshold(d, starts, S):
    """MMM in normalised units along the horizon, [B, S, N] (norm="anom")."""
    return (d.mmm_t - d.clim_at(starts, length=S)) / d.scale


def loss_fn(a, d, pred, y, starts):
    tw = getattr(a, "loss_w", "obs") == "tw"
    assert not tw or a.norm == "anom", "--loss_w tw needs --norm anom"
    if a.loss == "crps":  # pred: members [B, M, S, N]
        true_c = d.to_degc(y, starts)
        hs_true = (true_c - d.mmm_t).clamp_min(0)
        if tw:  # CRPS + lam * CRPS of max(., MMM): a threshold-weighted CRPS, still proper
            t = mmm_threshold(d, starts, y.shape[1])
            point = (fair_crps(pred, y)
                     + a.lam * fair_crps(torch.maximum(pred, t.unsqueeze(1)), torch.maximum(y, t))).mean()
        else:
            point = ((1 + a.lam * hs_true) * fair_crps(pred, y)).mean()
        hs_m = (members_degc(d, pred, starts) - d.mmm_t).clamp_min(0).mean(2)   # [B, M, N]
        cum = (fair_crps(hs_m, hs_true.mean(1)) / d.scale).mean()
        mean_term = ((1 + a.lam * hs_true) * (pred.mean(1) - y).abs()).mean() if a.beta else 0.0
        return point + a.gamma * cum + a.beta * mean_term
    err = (pred - y).abs()
    if a.loss == "mae":
        return err.mean()
    true_c = d.to_degc(y, starts)
    pred_c = d.to_degc(pred, starts)
    hs_true = (true_c - d.mmm_t).clamp_min(0)
    hs_pred = (pred_c - d.mmm_t).clamp_min(0)
    if tw:
        t = mmm_threshold(d, starts, y.shape[1])
        point = (err + a.lam * (torch.maximum(pred, t) - torch.maximum(y, t)).abs()).mean()
    else:
        point = ((1 + a.lam * hs_true) * err).mean()
    # mean daily HotSpot over the horizon, expressed in normalised units
    cum = ((hs_pred.mean(1) - hs_true.mean(1)).abs() / d.scale).mean()
    return point + a.gamma * cum


def run_model(model, d, starts, anchor="none", n_members=0, generator=None, dp=False, shift=None):
    """Normalised forecast [B, S, N] (members [B, M, S, N] if n_members); models with driver
    tokens also get the indices.
    anchor="background": the model sees and predicts departures from the trailing 365-day mean
    anomaly of each cell. dp: the model output is a residual added to damped persistence.
    shift [B, 1, N]: level shift (normalised units) of the whole history (warming augmentation);
    the caller shifts the target by the same amount."""
    x, _ = d.batch(starts)
    sh = 0.0 if shift is None else shift
    x = x + sh
    bg = d.background(starts) + sh if (anchor == "background" or dp) else None
    base = bg + d.dp_rho()[None] * (x[:, -1:] - bg) if dp else 0.0       # [B, S, N]
    add_back = bg if anchor == "background" else 0.0
    x_in = x - add_back
    kw = {}
    if getattr(model, "n_drivers", 0):
        kw["drivers"] = d.batch_drivers(starts)
    if getattr(model, "n_bands", 0):
        bands = d.batch_bands(starts)
        level = sh - add_back                       # only the background band carries the level
        if torch.is_tensor(level):
            bands = torch.cat([bands[:, :1] + level.unsqueeze(1), bands[:, 1:]], dim=1)
        kw["bands"] = bands
    if getattr(model, "use_margin", False):
        kw["margin"] = d.margin_at(starts)
    if getattr(model, "needs_lagged", False):
        kw["lagged"] = d.batch_lagged(starts)
    use_members = n_members and getattr(model, "needs_analogs", False)
    if use_members or getattr(model, "analog_tokens", False):      # module A
        a_all = d.analog_starts(starts, N_ANALOGS)                 # [B, K], nearest first
        if getattr(model, "analog_tokens", False):
            kw["analog_ctx"] = d.analog_context(starts, a_all)
        if use_members:   # training: a random subset of the analog years; evaluation: the nearest ones
            assert n_members <= N_ANALOGS, f"at most {N_ANALOGS} analog members"
            pick = torch.randperm(N_ANALOGS, device=a_all.device)[:n_members] if model.training                 else torch.arange(n_members, device=a_all.device)
            kw["analogs"] = d.analog_residuals(a_all[:, pick])
    if n_members:
        kw.update(n_members=n_members, generator=generator)
    out = model(x_in, **kw)
    offset = add_back + base
    if torch.is_tensor(offset):
        offset = offset.expand(-1, out.shape[-2], -1)          # [B, S, N]
        out = out + (offset.unsqueeze(1) if out.dim() == 4 else offset)
    return out


def forecast(a, d, model, starts):
    """Return the forecast in degC [B, S, N]."""
    if a.model in NON_LEARNED:
        clim = d.clim_at(starts)
        if a.model == "climatology":
            return clim
        if a.model == "dampedpersist":  # background + damped departure, in normalised units
            bg = d.background(starts)
            last, _ = d.batch(starts)
            dep = last[:, -1:] - bg
            return d.to_degc(bg + d.rho[None] * dep, starts)
        last = d.observed_history(starts, 1) - d.clim_at(starts, offset=-1, length=1)
        return clim + last
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = run_model(model, d, starts, a.anchor, dp=getattr(a, "dp_base", False))
    return d.to_degc(out.float(), starts)


def forecast_ensemble(a, d, model, starts, generator):
    """Members in degC [B, M, S, N] for stochastic models."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = run_model(model, d, starts, a.anchor, a.eval_members, generator, dp=getattr(a, "dp_base", False))
    return members_degc(d, out.float(), starts)


@torch.no_grad()
def evaluate(a, d, model, split, masks):
    if model is not None:
        model.eval()
    horizons = [int(h) for h in a.eval_horizons.split(",") if h] if getattr(a, "eval_horizons", "") else []
    horizons = [h for h in horizons if h <= a.pred_len] or [a.pred_len]
    evs = {(h, k): Evaluator(h, m) for h in horizons for k, m in masks.items()}
    stochastic = a.members > 0
    gen = torch.Generator(device="cuda").manual_seed(12345) if stochastic else None
    for starts in d.iterate(split, 16, shuffle=False):
        members = forecast_ensemble(a, d, model, starts, gen) if stochastic else None
        pred = members.mean(1) if stochastic else forecast(a, d, model, starts)
        true = d.truth_degc(starts)
        clim = d.clim_at(starts)
        hist = d.observed_history(starts, DHW_WINDOW)
        for (h, _), ev in evs.items():
            ev.update(pred[:, :h], true[:, :h], clim[:, :h], hist, d.mmm_t)
            if stochastic:
                ev.update_ens(members[:, :, :h], true[:, :h], hist, d.mmm_t)
    full = horizons[-1]
    out = {k: ev.result() for (h, k), ev in evs.items() if h == full}          # longest horizon
    if len(horizons) > 1:
        out["by_horizon"] = {str(h): {k: ev.result() for (hh, k), ev in evs.items() if hh == h}
                             for h in horizons}
    return out


def count_macs(a, model, d):
    model.eval()
    # grad stays enabled: FlopCounterMode's module tracker fails under no_grad for
    # modules called without tensor inputs (PiFormer's WeightGenerator)
    with FlopCounterMode(display=False) as fc:
        run_model(model, d, d.splits["test"].starts[:1], a.anchor, dp=getattr(a, "dp_base", False))
    return fc.get_total_flops() / 2


def run_name(a, has_drivers: bool = True) -> str:
    """Result/checkpoint file stem of a run (also used by the cloud scheduler)."""
    has_drivers_flag = has_drivers
    name = f"{a.tag}_{a.model}_L{a.seq_len}_S{a.pred_len}_{a.norm}_{a.loss}_seed{a.seed}"
    if a.model == "reefformer":
        name += (f"_sc{a.scales}{'_nomask' if a.no_mask else ''}{'_nointer' if a.no_inter else ''}"
                 f"{'_nodrv' if a.no_drivers or not has_drivers_flag else ''}"
                 f"{'_noskip' if a.no_skip else ''}{'_bands' if a.bands else ''}"
                 f"{'' if a.head == 'linear' else f'_{a.head}{a.modes}'}"
                 f"{f'_ens{a.members}' if a.members else ''}{f'_beta{a.beta:g}' if a.beta else ''}"
                 f"{'_staticnoise' if a.static_noise else ''}{'_gaussnoise' if a.noise == 'gauss' else ''}"
                 f"{'_nomjo' if a.no_mjo else ''}{'_margin' if a.margin else ''}"
                 f"{'' if a.noise_scale == 4 else f'_ns{a.noise_scale}'}"
                 f"{'' if getattr(a, 'omega_mod', 0.05) == 0.05 else f'_om{a.omega_mod:g}'}")
    if a.anchor != "none":
        name += f"_anc{a.anchor}"
    # revision switches (absent from the names of earlier runs)
    if a.model != "reefformer" and getattr(a, "decoder", "none") == "modal":
        noise_tag = {"gauss": "_gaussnoise", "none": "_nofrc", "time_only": "_timeonly",
                     "space_only": "_spaceonly"}.get(a.noise, "")
        name += (f"_smd{a.modes}{noise_tag}"
                 f"{'_sta' if getattr(a, 'token_noise', False) else ''}"
                 f"{'_nsgeo' if getattr(a, 'noise_state', 'state') == 'geo' else ''}"
                 f"{'_nores' if getattr(a, 'no_residual', False) else ''}"
                 f"{'_nogeo' if getattr(a, 'no_geo', False) else ''}"
                 f"{'_tau' + a.tau_init.replace(',', 'to') if getattr(a, 'tau_init', '') else ''}"
                 f"{'_fmean' if getattr(a, 'freeze_mean_from', '') else ''}")
    if getattr(a, "freeze_base_from", ""):
        name += "_fbase"
    if a.model != "reefformer" and getattr(a, "decoder", "none") == "gauss":
        name += "_gausshead"
    if a.model != "reefformer":   # non-default decoder settings (absent from the names of earlier runs)
        if a.members not in (0, 8):
            name += f"_m{a.members}"
        if a.noise_scale != 4:
            name += f"_ns{a.noise_scale}"
    if a.d_ff is not None:
        name += f"_dff{a.d_ff}"
    if getattr(a, "decoder", "none") == "diffusion":
        name += "_tmdm"
    if getattr(a, "token_noise", False) and getattr(a, "decoder", "none") == "none":
        name += "_tokn"
    if a.model != "reefformer" and getattr(a, "decoder", "none") == "analog":
        name += "_anadec"
    if a.model == "reefformer" and getattr(a, "noise", "modal") == "analog":
        name += "_ana"
    if getattr(a, "analog_tokens", False):
        name += "_anatok"
    if getattr(a, "telelag", False):
        name += "_tlfree" if getattr(a, "telelag_free", False) else "_tl"
    if getattr(a, "lag_concat", False):
        name += "_lagcat"
    if getattr(a, "weights_from", ""):
        name += f"_from{a.weights_from}"
    if getattr(a, "dp_base", False):
        name += "_dp"
    if getattr(a, "warm_aug", ""):
        name += "_warm" + a.warm_aug.replace(",", "to")
    if getattr(a, "stop_metric", "mae") != "mae":
        name += f"_stop{a.stop_metric}"
    if getattr(a, "loss_w", "obs") != "obs":
        name += f"_{a.loss_w}"
    if getattr(a, "train_end", 0):
        name += f"_te{a.train_end}"
    if a.model != "reefformer" and a.beta:   # the CRformer branch above already names beta
        name += f"_beta{a.beta:g}"
    if a.gamma != 1.0 or a.lam != 1.0:  # loss weights must be part of the name
        name += f"_lam{a.lam:g}_gam{a.gamma:g}"
    if a.lr != 1e-3 or a.wd or a.dropout is not None or a.d_model is not None and a.model != "piformer":
        name += f"_lr{a.lr:g}_wd{a.wd:g}_do{a.dropout}_dm{a.d_model}"
    if a.model == "piformer" and a.d_model not in (None, 16):   # 16 is the PiFormer default
        name += f"_dm{a.d_model}"
    if a.model == "piformer":
        name += f"_p{a.patch_h}x{a.patch_w}"
    if getattr(a, "variance_norm", False):
        name += "_vnorm"
    if getattr(a, "no_revin", False):
        name += "_norevin"
    if getattr(a, "residual_kind", "modal") != "modal":
        name += "_" + a.residual_kind
    if getattr(a, "basin_rank", 0):
        name += f"_eof{a.basin_rank}"
    return name


def main():
    a = parse()
    if a.data_dir:
        os.environ["MODALCAST_DATA_DIR"] = a.data_dir
    set_seed(a.seed)
    if a.model == "piformer" and a.d_model is None:
        a.d_model = 16
    assert (a.loss == "crps") == (a.members > 0), "--loss crps goes with --members > 0"
    assert not a.weights_from or a.eval_only, "--weights_from goes with --eval_only"
    assert not a.dp_base or a.norm == "anom", "--dp_base needs --norm anom"
    assert not a.warm_aug or a.norm == "anom", "--warm_aug needs --norm anom"
    assert not a.telelag_free or a.telelag, "--telelag_free modifies --telelag"
    assert not a.lag_concat or a.model == "reefformer", "--lag_concat is the CRformer control"
    assert not a.telelag or a.model not in ("piformer", *NON_LEARNED), "--telelag: CRformer or a TeleWrap backbone"
    analog = a.noise == "analog" or a.decoder == "analog" or a.analog_tokens
    assert not (a.noise == "analog" and a.model != "reefformer"), "--noise analog is CRformer's; else --decoder analog"
    assert not (a.decoder == "analog" and a.model == "reefformer"), "CRformer: --noise analog"
    assert not a.analog_tokens or a.model == "reefformer", "--analog_tokens: CRformer backbone"
    assert a.noise not in ("gauss", "time_only", "space_only") or a.model == "reefformer" or a.decoder == "modal", \
        "--noise gauss/time_only/space_only on another backbone modifies --decoder modal"
    assert a.decoder != "gauss" or (a.members and a.model != "reefformer"), "--decoder gauss: members, not CRformer"
    assert not a.token_noise or (a.model == "itransformer" and a.decoder in ("modal", "none") and a.members), \
        "--token_noise: iTransformer + --members (+ --decoder modal)"
    assert a.decoder != "diffusion" or a.members, "--decoder diffusion: --members (evaluation ensemble)"
    assert a.noise != "none" or a.token_noise, "--noise none: the members come from --token_noise"
    assert not (analog and (a.warm_aug or a.anchor == "background")), "module A: no warming shift / background anchor"
    assert a.noise != "analog" and a.decoder != "analog" or (a.members and a.eval_members <= N_ANALOGS),         f"analog members need --members and --eval_members <= {N_ANALOGS}"
    d = RegionData(a.region, a.seq_len, a.pred_len, norm=a.norm,
                   drop_drivers=("ROMI1", "ROMI2") if a.no_mjo else (), train_end=a.train_end or None)
    assert a.anchor != "background" or a.norm == "anom", "background anchoring needs --norm anom"
    if a.model == "dampedpersist":
        assert a.norm == "anom"
        d.rho = d.damped_persistence(a.pred_len)
    masks = {"ocean": None, "reef": reef_mask(d)}
    name = run_name(a, bool(d.driver_names))
    out_dir = ROOT / "results" / a.region
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / f"{name}.json"
    if a.skip_existing and res_path.exists() and (
            not a.eval_only or "test" in json.loads(res_path.read_text())):
        print(f"{name}: exists, skipped", flush=True)
        return
    print(f"{name}: N_ocean={d.N} reef_cells={int(masks['reef'].sum())} "
          f"train/val/test={[len(s.starts) for s in d.splits.values()]}", flush=True)
    if a.stop_after_from:
        src = json.loads((out_dir / f"{a.stop_after_from}.json").read_text())
        key = {"mae": "val_mae", "dhw": "val_dhw", "crps": "val_crps", "dhw_crps": "val_dhw_crps"}[
            src["args"].get("stop_metric", "mae")]
        a.stop_after = int(min(src["history"], key=lambda h: h[key])["epoch"])
        print(f"  stop_after={a.stop_after} (best epoch of {a.stop_after_from})", flush=True)

    record = {"args": vars(a), "n_ocean": d.N, "drivers": d.driver_names}
    model = None
    if a.model not in NON_LEARNED and a.eval_only:          # score an existing checkpoint
        if res_path.exists():
            old = json.loads(res_path.read_text())
            record.update({k: old[k] for k in ("params", "macs", "history", "sec_per_epoch", "peak_mem_gb")
                           if k in old})
        model = build_model(a, d).cuda()
        src_name = run_name(argparse.Namespace(**{**vars(a), "weights_from": ""}), bool(d.driver_names))
        src_region = a.weights_from or a.region       # grid-dependent tensors are non-persistent buffers
        model.load_state_dict(torch.load(ROOT / "checkpoints" / src_region / f"{src_name}.pt", map_location="cuda"))
    elif a.model not in NON_LEARNED:
        model = build_model(a, d).cuda()
        if a.dp_base:
            zero_output(model)
        if getattr(a, "freeze_mean_from", ""):
            src_sd = torch.load(ROOT / "checkpoints" / a.region / f"{a.freeze_mean_from}.pt", map_location="cuda")
            cur_sd = model.state_dict()
            loaded = []
            for k, v in src_sd.items():
                if not k.startswith("noise.") and k in cur_sd and cur_sd[k].shape == v.shape:
                    cur_sd[k] = v
                    loaded.append(k)
            model.load_state_dict(cur_sd)
            for pname, p in model.named_parameters():
                if not pname.startswith("noise."):
                    p.requires_grad_(False)
            n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"  [freeze_mean_from={a.freeze_mean_from}] loaded {len(loaded)} mean tensors; "
                  f"trainable noise params={n_tr}", flush=True)
        if getattr(a, "freeze_base_from", ""):
            src_sd = torch.load(ROOT / "checkpoints" / a.region / f"{a.freeze_base_from}.pt", map_location="cuda")
            model.base.load_state_dict(src_sd)
            for p in model.base.parameters():
                p.requires_grad_(False)
            n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"  [freeze_base_from={a.freeze_base_from}] froze base; trainable params={n_tr}", flush=True)
        record["params"] = sum(p.numel() for p in model.parameters())
        record["trainable_params"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        record["macs"] = count_macs(a, model, d)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=a.wd)
        steps = len(range(0, len(d.splits["train"].starts), a.bs))
        if a.max_steps:
            steps = min(steps, a.max_steps)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, epochs=a.epochs,
                                                    steps_per_epoch=steps, pct_start=0.3)
        best, best_state, wait, epoch_times, history = float("inf"), None, 0, [], []
        warm = warm_range(a)
        torch.cuda.reset_peak_memory_stats()
        for ep in range(a.stop_after or a.epochs):
            model.train()
            t0, losses = time.time(), []
            for i, starts in enumerate(d.iterate("train", a.bs, shuffle=True)):
                if i >= steps:
                    break
                _, y = d.batch(starts)
                shift = None
                if warm:  # counterfactual warming: one level shift (degC) per sample, in normalised units
                    dc = torch.empty(len(starts), 1, 1, device=y.device).uniform_(*warm)
                    shift = dc / d.scale
                    y = y + shift
                if getattr(model, "diffusion", False):    # generative baseline: point loss + DDPM loss
                    pa = argparse.Namespace(**{**vars(a), "loss": "stress", "members": 0})
                    x_in = d.batch(starts)[0] + (0.0 if shift is None else shift)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss = model.diffusion_loss(x_in, y, lambda yb: loss_fn(pa, d, yb.float(), y, starts))
                else:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        pred = run_model(model, d, starts, a.anchor, a.members, dp=a.dp_base, shift=shift)
                    loss = loss_fn(a, d, pred.float(), y, starts)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                losses.append(loss.item())
            torch.cuda.synchronize()
            epoch_times.append(time.time() - t0)
            if a.stop_after:            # fixed length: no validation-based stopping
                history.append({"epoch": ep + 1, "train_loss": float(np.mean(losses))})
                print(f"  ep{ep + 1:02d} loss={np.mean(losses):.4f} ({epoch_times[-1]:.0f}s)", flush=True)
                best_state = copy.deepcopy(model.state_dict())
                continue
            val = evaluate(a, d, model, "val", {"ocean": None})["ocean"]
            dhw_key = "dhw_exp_rmse" if "dhw_exp_rmse" in val else "dhw_rmse"
            val_dhw_crps = val.get("dhw_crps", val["dhw_mae"])
            history.append({"epoch": ep + 1, "train_loss": float(np.mean(losses)),
                            "val_mae": val["mae"], "val_rmse": val["rmse"], "val_dhw": val[dhw_key],
                            "val_crps": val.get("crps", val["mae"]), "val_dhw_crps": val_dhw_crps})
            score = history[-1][{"mae": "val_mae", "dhw": "val_dhw", "crps": "val_crps",
                                 "dhw_crps": "val_dhw_crps"}[a.stop_metric]]
            print(f"  ep{ep + 1:02d} loss={np.mean(losses):.4f} val_mae={val['mae']:.4f} "
                  f"val_rmse={val['rmse']:.4f} val_dhw={val[dhw_key]:.4f} "
                  f"val_dhw_crps={val_dhw_crps:.4f} ({epoch_times[-1]:.0f}s)", flush=True)
            if score < best:
                best, wait = score, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                wait += 1
                if wait >= a.patience:
                    break
        model.load_state_dict(best_state)
        record.update(history=history, sec_per_epoch=float(np.mean(epoch_times)),
                      peak_mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
        if not a.no_ckpt:
            ck = ROOT / "checkpoints" / a.region
            ck.mkdir(parents=True, exist_ok=True)
            torch.save(best_state, ck / f"{name}.pt")

    record["val"] = evaluate(a, d, model, "val", masks)
    if a.no_test:
        v = record["val"]["ocean"]
        print(f"VAL ocean: rmse={v['rmse']:.4f} mae={v['mae']:.4f} acc={v['acc']:.3f} "
              f"dhw_rmse={v['dhw_rmse']:.3f} dhw4_csi={v['dhw4_csi']:.3f} "
              f"rmse_lead1={v['rmse_lead'][0]:.3f} rmse_last={v['rmse_lead'][-1]:.3f} "
              f"dhw_bias={v['dhw_bias']:+.3f} hs_ratio={v['hs_ratio']:.3f}"
              + (f" | ens: crps={v['crps']:.4f} dhw_exp_rmse={v['dhw_exp_rmse']:.3f} "
                 f"dhw_exp_bias={v['dhw_exp_bias']:+.3f} hs_ratio={v['hs_ratio_ens']:.3f} "
                 f"brier4={v['brier4']:.4f} csi4={v['ens_dhw4_csi']:.3f} spread/skill={v['spread_skill']:.2f}"
                 if "crps" in v else ""), flush=True)
        (out_dir / f"{name}.json").write_text(json.dumps(record, indent=1))
        return
    record["test"] = evaluate(a, d, model, "test", masks)
    t = record["test"]
    print(f"TEST ocean: rmse={t['ocean']['rmse']:.4f} mae={t['ocean']['mae']:.4f} "
          f"acc={t['ocean']['acc']:.3f} dhw_rmse={t['ocean']['dhw_rmse']:.3f} "
          f"dhw4_csi={t['ocean']['dhw4_csi']:.3f} | reef: mae={t['reef']['mae']:.4f} "
          f"dhw4_csi={t['reef']['dhw4_csi']:.3f}", flush=True)
    (out_dir / f"{name}.json").write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
