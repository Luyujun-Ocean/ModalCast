#!/usr/bin/env python3
"""Empirical test of Proposition 1 (Section 3.4): the conversion gap predicted from the Gaussian formula against the
gap measured on real forecasts. Inference only; writes results/theory/<region>/<stem>.json.

Point forecast (deterministic run or non-learned reference):
  sigma_e(l)  RMS error of the forecast SST at the reef cells at forecast day l, from the VALIDATION years only;
  pred_gap    (1/7) sum_{j<=L} mean_test[ E g(x_j) - g(mu_j) ] with mu_j = forecast SST - MMM, sigma = sigma_e(j)
              (Eq. 2: E g = mu Phi(z) + sigma phi(z), z = (mu - 1) / sigma);
  obs_bias    mean_test[ DHW of the point forecast - observed DHW ] at lead L;
  corr_*      bias and RMSE after adding the predicted gap of each sample to its DHW (analytic member-wise decoding).
  Proposition 1 predicts obs_bias ~ -pred_gap when the forecast is close to the conditional mean.
Ensemble (stochastic run, --members draws):
  pred_gap    (1/7) sum_{j<=L} mean_test[ E g(mu_j, sigma_j) - g(mu_j) ], mu, sigma = member mean and SD per day;
  act_gap     mean_test[ mean_m DHW(member m) - DHW(member mean) ], the measured gap of the same ensemble.

  python scripts/theory_check.py --region GBR --run <json stem>
  python scripts/theory_check.py --region GBR --model dampedpersist
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train as T  # noqa: E402
from coral.data import RegionData  # noqa: E402
from coral.metrics import DHW_WINDOW, forecast_dhw  # noqa: E402

LEADS = (28, 56, 84)


def expected_g(mu, sig):
    """E[x 1(x >= 1)] for x ~ N(mu, sig^2) (Eq. 2)."""
    sig = sig.clamp_min(1e-4)
    z = (mu - 1.0) / sig
    return mu * torch.special.ndtr(z) + sig * torch.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)


def g(x):
    return torch.where(x >= 1.0, x, torch.zeros_like(x))


def daily_gap(mu, sig):
    """[B, S, R] per-day conversion gap J(mu, sigma)."""
    return expected_g(mu, sig) - g(mu)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--region", required=True)
    p.add_argument("--run", help="result-file stem of a trained model")
    p.add_argument("--model", help="non-learned reference instead of --run")
    p.add_argument("--pred_len", type=int, default=84)
    p.add_argument("--members", type=int, default=16)
    p.add_argument("--batch", type=int, default=16)
    c = p.parse_args()
    if c.run:
        rec = json.loads((ROOT / "results" / c.region / f"{c.run}.json").read_text())
        a = argparse.Namespace(**{**vars(T.parse_defaults()), **rec["args"]})
        stem = c.run
    else:
        a = T.parse([f"--model={c.model}", f"--pred_len={c.pred_len}", f"--region={c.region}"])
        stem = f"ref_{c.model}_S{c.pred_len}"
    out_path = ROOT / "results" / "theory" / c.region / f"{stem}.json"
    if out_path.exists():
        print("exists", out_path)
        return
    a.eval_members = c.members
    d = RegionData(c.region, a.seq_len, a.pred_len, norm=a.norm, test_stride=1,
                   drop_drivers=("ROMI1", "ROMI2") if a.no_mjo else ())
    model = None
    if a.model == "dampedpersist":
        d.rho = d.damped_persistence(a.pred_len)
    if a.model not in T.NON_LEARNED:
        model = T.build_model(a, d).cuda()
        model.load_state_dict(torch.load(ROOT / "checkpoints" / c.region / f"{stem}.pt", map_location="cuda"))
        model.eval()
    stochastic = a.members > 0
    gen = torch.Generator(device="cuda").manual_seed(777) if stochastic else None
    reef = torch.nonzero(T.reef_mask(d)).squeeze(1)
    mmm = d.mmm_t[reef]
    leads = [L for L in LEADS if L <= a.pred_len]
    S = a.pred_len

    with torch.no_grad():
        # ---- validation: lead-dependent RMS error of the point forecast (ensemble mean for stochastic runs)
        se, n = torch.zeros(S, device="cuda"), 0
        for starts in d.iterate("val", c.batch, shuffle=False):
            fc = (T.forecast_ensemble(a, d, model, starts, gen).mean(1) if stochastic
                  else T.forecast(a, d, model, starts))[:, :, reef]
            err = d.truth_degc(starts)[:, :, reef] - fc
            se += (err ** 2).sum((0, 2))
            n += err.shape[0] * err.shape[2]
        sigma_e = (se / n).sqrt()                                          # [S]

        acc = {L: {k: 0.0 for k in ("pred_gap", "obs_bias", "sq", "corr_bias", "corr_sq", "act_gap",
                                    "pred_gap_ens")} for L in leads}
        m_count = 0
        for starts in d.iterate("test", c.batch, shuffle=False):
            hist = d.observed_history(starts, DHW_WINDOW)
            obs = forecast_dhw(hist, d.truth_degc(starts), d.mmm_t)[:, :, reef]          # [B, S, R]
            if stochastic:
                mem = T.forecast_ensemble(a, d, model, starts, gen)                        # [B, M, S, N]
                mean = mem.mean(1)
                d_mem = torch.stack([forecast_dhw(hist, mem[:, m], d.mmm_t)[:, :, reef]
                                     for m in range(mem.shape[1])], 1).mean(1)             # expected DHW
                d_mean = forecast_dhw(hist, mean, d.mmm_t)[:, :, reef]                     # DHW of mean
                mu = mean[:, :, reef] - mmm
                gap_e = daily_gap(mu, mem[:, :, :, reef].std(1)).cumsum(1) / 7.0
                point = d_mean
            else:
                fc = T.forecast(a, d, model, starts)
                point = forecast_dhw(hist, fc, d.mmm_t)[:, :, reef]
                mu = fc[:, :, reef] - mmm
            gap_p = daily_gap(mu, sigma_e[None, :, None].expand_as(mu)).cumsum(1) / 7.0   # [B, S, R]
            for L in leads:
                i = L - 1
                acc[L]["pred_gap"] += gap_p[:, i].sum().item()
                acc[L]["obs_bias"] += (point[:, i] - obs[:, i]).sum().item()
                acc[L]["sq"] += ((point[:, i] - obs[:, i]) ** 2).sum().item()
                corr = point[:, i] + gap_p[:, i]
                acc[L]["corr_bias"] += (corr - obs[:, i]).sum().item()
                acc[L]["corr_sq"] += ((corr - obs[:, i]) ** 2).sum().item()
                if stochastic:
                    acc[L]["act_gap"] += (d_mem[:, i] - d_mean[:, i]).sum().item()
                    acc[L]["pred_gap_ens"] += gap_e[:, i].sum().item()
            m_count += obs.shape[0] * obs.shape[2]

    res = {"region": c.region, "run": stem, "model": a.model, "stochastic": stochastic,
           "sigma_e": sigma_e.cpu().tolist(), "n": m_count, "leads": {}}
    for L in leads:
        v = acc[L]
        r = {"pred_gap": v["pred_gap"] / m_count, "obs_bias": v["obs_bias"] / m_count,
             "rmse": math.sqrt(v["sq"] / m_count), "corr_bias": v["corr_bias"] / m_count,
             "corr_rmse": math.sqrt(v["corr_sq"] / m_count)}
        if stochastic:
            r.update(act_gap=v["act_gap"] / m_count, pred_gap_ens=v["pred_gap_ens"] / m_count)
        res["leads"][str(L)] = r
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=1))
    print("wrote", out_path, json.dumps(res["leads"]))


if __name__ == "__main__":
    main()
