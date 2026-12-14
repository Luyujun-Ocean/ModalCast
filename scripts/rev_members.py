#!/usr/bin/env python3
"""Member-level export of every ensemble forecast on the daily test issue days (revision).

Every source is decoded the same way: HotSpot and DHW are computed for each member before any
averaging, at the reef cells and the leads 28/56/84 that fit the horizon.

Sources (one per call):
  --run STEM                  stochastic model (16 members, generator seed 777)
  --run STEM --ar             deterministic model + AR(1) residual noise fitted on the validation years
  --runs STEM STEM ...        deep ensemble of deterministic models (one member per model)
  --run STEM --mcdrop         deterministic model with Monte Carlo dropout (dropout kept on at inference)
  --point STEM                deterministic model as a one-member forecast (CRPS = absolute error)
  --ref dampedpersist --ar    damped persistence + AR(1) residual noise fitted on the validation years
        [--recal]             ... after a per-cell, per-lead linear recalibration of the mean fitted on
                              the validation years (EMOS-type)
  --ref lim                   stochastic linear inverse model (coral/lim.py), training years only
  --mos STEM | dampedpersist  DHW model-output statistics of a point forecast (error dressing): the
                              forecast DHW plus the quantiles of the validation-period DHW error at the reef
                              cells, conditional on binned forecast DHW, truncated at zero
  --fm chronos_bolt | moirai  zero-shot time-series foundation model per reef cell (FoundationMembers; other
                              ocean cells are not forecast, so sst_se / sst_var / sst_crps are NaN)
  [--n_members M]             ensemble size of a stochastic / MC-dropout / AR / LIM / foundation source (default 16)
Every export also holds CRW Alert Level 1 decoded member by member (HotSpot >= 1 and DHW >= 4): al1_obs /
p_al1 on the lead day and al1w_obs / p_al1w anywhere in the 7 days ending on it (weekly maximum) [T, L, R].
Every export also decodes a second threshold-accumulated indicator, marine heatwaves (Hobday et al. 2016):
a day belongs to a heatwave when SST exceeds the 90th percentile of the 1983-2012 climatology of its calendar
day (11-day window, 31-day smoothing) for at least five consecutive days (no gap merging; the four observed
days before the issue day continue an event). Over the forecast days 1..h, per reef cell: heatwave days and
cumulative intensity (sum of SST minus the harmonic climatology over heatwave days, degC days), decoded per
member and averaged (mhw_days_fc, mhw_ci_fc), decoded once from the member-mean SST (mhw_days_md, mhw_ci_md),
observed (mhw_days_obs, mhw_ci_obs), fair CRPS (mhw_days_crps, mhw_ci_crps), P(heatwave day) (p_mhw).
DHW is also decoded once from the member mean (dhw_md).
Joint-distribution scores (how members co-vary across reef cells and leads, Proposition 2):
  area4_*, area8_*   share of the region's reef cells under Alert Level 1 / 2 [T, L]: observed (obs), member
                     mean (fc), from the member-mean SST (md), fair CRPS of the members (crps)
  pool1_crps, pool2_crps  fair CRPS of the maximum DHW within 1 / 2 degree boxes of reef cells (max pooling) [T, L]
  es_dhw             energy score of the DHW vector of all reef cells [T, L]
  vs_sst             variogram score (p = 0.5, lags 1, 7, 14, 28 d) of the SST trajectory, mean over reef cells [T]
Writes exports/<region>/rev_<kind>_<name>.npz:
  dhw_obs, dhw_fc (member mean), dhw_sd, dhw_crps (fair), dhw_rank (rank of the observation among the
  members, ties broken at random, 0..M), p4, p8                      [T, L, R]
  sst_se, sst_var, sst_crps (ocean-cell means at every lead; NaN for MOS)   [T, S]
  issue_dates, leads, reef_lat, reef_lon, n_members, meta

  python scripts/rev_members.py --region SCS --run <stem>
  python scripts/rev_members.py --region SCS --ref lim
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train as T  # noqa: E402
from coral.data import RegionData  # noqa: E402
from coral.metrics import DHW_WINDOW, fair_crps, forecast_dhw  # noqa: E402

LEADS = (28, 56, 84)
N_MEMBERS = 16


def args_of(region, stem):
    rec = json.loads((ROOT / "results" / region / f"{stem}.json").read_text())
    return argparse.Namespace(**{**vars(T.parse_defaults()), **rec["args"]})


def region_data(region, a):
    if getattr(a, "data_dir", ""):
        os.environ["MODALCAST_DATA_DIR"] = a.data_dir
    return RegionData(region, a.seq_len, a.pred_len, norm=a.norm, test_stride=1,
                      drop_drivers=("ROMI1", "ROMI2") if a.no_mjo else ())


def load_model(region, stem, a, d):
    model = T.build_model(a, d).cuda()
    model.load_state_dict(torch.load(ROOT / "checkpoints" / region / f"{stem}.pt", map_location="cuda"))
    return model.eval()


@torch.no_grad()
def fit_ar(base_fn, d):
    """Residual std and lead-to-lead correlation per (lead, cell) from the validation years."""
    s1 = s2 = cross = None
    n = 0
    for starts in d.iterate("val", 16, shuffle=False):
        r = (d.truth_degc(starts) - base_fn(starts)).double()                 # [B, S, N]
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
def fit_recal(base_fn, d):
    """Per (lead, cell) linear recalibration y = alpha + beta f of the forecast anomaly (validation years)."""
    acc = None
    n = 0
    for starts in d.iterate("val", 16, shuffle=False):
        clim = d.clim_at(starts)
        f = (base_fn(starts) - clim).double()
        y = (d.truth_degc(starts) - clim).double()
        s = [f.sum(0), y.sum(0), (f * f).sum(0), (f * y).sum(0)]
        acc = s if acc is None else [u + v for u, v in zip(acc, s)]
        n += f.shape[0]
    sf, sy, sff, sfy = acc
    fm, ym = sf / n, sy / n
    beta = ((sfy / n - fm * ym) / (sff / n - fm ** 2).clamp_min(1e-8)).clamp(0.0, 2.0)
    alpha = ym - beta * fm
    return alpha.float(), beta.float()


def ar_members(base, sig, rho, M, gen):
    B, S, N = base.shape
    xi = torch.randn((B, M, S, N), device=base.device, generator=gen)
    e = torch.empty_like(xi)
    e[:, :, 0] = sig[0] * xi[:, :, 0]
    for t in range(1, S):
        e[:, :, t] = (rho[t] * sig[t] / sig[t - 1]) * e[:, :, t - 1] + sig[t] * (1 - rho[t] ** 2).sqrt() * xi[:, :, t]
    return base.unsqueeze(1) + e


def crps_any(ens, obs):
    """Fair CRPS; for a one-member forecast the absolute error."""
    return (ens[:, 0] - obs).abs() if ens.shape[1] == 1 else fair_crps(ens, obs)


def mhw_climatology(d, reef, years=(1983, 2012), half=5, smooth=31):
    """90th-percentile threshold [366, R] by calendar day at the reef cells (Hobday et al. 2016)."""
    sst = d.sst[:, reef].double().cpu().numpy()
    doy = np.minimum(d.dates.dayofyear.values, 366) - 1
    m = (d.dates.year >= years[0]) & (d.dates.year <= years[1])
    thr = np.empty((366, sst.shape[1]))
    for k in range(366):
        dd = np.abs(doy - k)
        w = m & (np.minimum(dd, 366 - dd) <= half)
        thr[k] = np.percentile(sst[w], 90, axis=0)
    pad = smooth // 2
    ext = np.concatenate([thr[-pad:], thr, thr[:pad]])
    ker = np.ones(smooth) / smooth
    thr = np.stack([np.convolve(ext[:, j], ker, mode='valid') for j in range(ext.shape[1])], 1)
    return torch.as_tensor(thr, dtype=torch.float32, device='cuda'), torch.as_tensor(doy, device='cuda')


def mhw_days(sst, thr, n_obs=4, min_len=5):
    """sst, thr [..., T, R] (first n_obs days observed) -> heatwave-day flags of the forecast days."""
    e = (sst > thr).float()
    f, b = torch.zeros_like(e), torch.zeros_like(e)
    T_ = e.shape[-2]
    for t in range(T_):
        f[..., t, :] = (f[..., t - 1, :] + 1) * e[..., t, :] if t else e[..., t, :]
    for t in reversed(range(T_)):
        b[..., t, :] = (b[..., t + 1, :] + 1) * e[..., t, :] if t < T_ - 1 else e[..., t, :]
    return ((f + b - 1) >= min_len).float()[..., n_obs:, :]


class Accumulator:
    def __init__(self, d, S):
        self.d = d
        self.reef = torch.nonzero(T.reef_mask(d)).squeeze(1)
        self.mhw_thr, self.doy = mhw_climatology(d, self.reef.cpu().numpy())
        oy, ox = np.divmod(d.ocean_idx[self.reef.cpu().numpy()], d.W)
        lat, lon = d.lat[oy], d.lon[ox]
        self.pools = {}
        for deg in (1, 2):
            key = np.floor(lat / deg).astype(int) * 10000 + np.floor(lon / deg).astype(int)
            _, inv = np.unique(key, return_inverse=True)
            self.pools[deg] = torch.as_tensor(inv, device='cuda')
        self.leads = [h for h in LEADS if h <= S]
        self.li = torch.as_tensor([h - 1 for h in self.leads], device="cuda")
        self.out = {}
        self.gen = torch.Generator(device="cuda").manual_seed(4242)            # rank tie-breaking

    def add(self, name, v):
        self.out.setdefault(name, []).append(v.float().cpu())

    def alert1(self, sst, dhw_all, mmm):
        """CRW Alert Level 1 or higher (HotSpot >= 1 and DHW >= 4, Skirving et al. 2020) from SST [B, S, R] and
        DHW [B, S, R]: on the lead day [B, L, R] and anywhere in the 7 days ending on it (weekly maximum BAA, as
        the CRW 7-day composite and the weekly outlook) [B, L, R]."""
        a = ((sst - mmm) >= 1.0) & (dhw_all >= 4.0)
        win = (self.li[:, None] + torch.arange(-6, 1, device=a.device)).clamp_min(0)   # [L, 7]
        return a[:, self.li].float(), a[:, win].any(2).float()

    def dhw_stats(self, d_m, d_obs):
        """d_m [B, M, L, R] member DHW, d_obs [B, L, R]."""
        o = d_obs.unsqueeze(1)
        below = (d_m < o).sum(1)
        ties = (d_m == o).sum(1)
        u = torch.rand(below.shape, device=d_m.device, generator=self.gen)
        self.add("dhw_obs", d_obs)
        self.add("dhw_fc", d_m.mean(1))
        self.add("dhw_sd", d_m.std(1) if d_m.shape[1] > 1 else torch.zeros_like(d_obs))
        self.add("dhw_crps", crps_any(d_m, d_obs))
        self.add("dhw_twcrps4", crps_any(d_m.clamp_min(4), d_obs.clamp_min(4)))
        self.add("dhw_rank", below + torch.floor(u * (ties + 1)))
        self.add("p4", (d_m >= 4).float().mean(1))
        self.add("p8", (d_m >= 8).float().mean(1))

    @torch.no_grad()
    def members(self, starts, members):
        """members [B, M, S, N] in degC."""
        d = self.d
        true, hist = d.truth_degc(starts), d.observed_history(starts, DHW_WINDOW)
        mean = members.mean(1)
        self.add("sst_se", ((mean - true) ** 2).mean(-1))
        self.add("sst_var", members.var(1).mean(-1))
        self.add("sst_crps", crps_any(members, true).mean(-1))
        r, mmm = self.reef, d.mmm_t[self.reef]
        hr = hist[..., r]
        d_all = forecast_dhw(hr, true[..., r], mmm)                                   # [B, S, R]
        d_obs = d_all[:, self.li]
        al_o, alw_o = self.alert1(true[..., r], d_all, mmm)
        d_m, al_m, alw_m = [], [], []
        for m in range(members.shape[1]):
            dm_all = forecast_dhw(hr, members[:, m][..., r], mmm)
            d_m.append(dm_all[:, self.li])
            a1, a1w = self.alert1(members[:, m][..., r], dm_all, mmm)
            al_m.append(a1); alw_m.append(a1w)
        d_m = torch.stack(d_m, 1)
        self.dhw_stats(d_m, d_obs)
        self.add("al1_obs", al_o)
        self.add("p_al1", torch.stack(al_m, 1).mean(1))
        self.add("al1w_obs", alw_o)
        self.add("p_al1w", torch.stack(alw_m, 1).mean(1))
        self.add("dhw_md", forecast_dhw(hr, mean[..., r], mmm)[:, self.li])
        self.mhw(starts, members[..., r], true[..., r], hr[:, -4:], mean[..., r])
        self.joint(d_m, d_obs, forecast_dhw(hr, mean[..., r], mmm)[:, self.li], members[..., r], true[..., r])

    @torch.no_grad()
    def joint(self, d_m, d_obs, d_md, m_r, t_r):
        """d_m [B, M, L, R] member DHW, d_obs / d_md [B, L, R]; m_r [B, M, S, R], t_r [B, S, R] SST."""
        for k in (4, 8):
            a_m, a_o = (d_m >= k).float().mean(-1), (d_obs >= k).float().mean(-1)          # [B, M, L], [B, L]
            self.add(f"area{k}_obs", a_o)
            self.add(f"area{k}_fc", a_m.mean(1))
            self.add(f"area{k}_sd", a_m.std(1) if a_m.shape[1] > 1 else torch.zeros_like(a_o))
            self.add(f"area{k}_md", (d_md >= k).float().mean(-1))
            self.add(f"area{k}_crps", crps_any(a_m, a_o))
        for deg, inv in self.pools.items():
            P = int(inv.max()) + 1
            idx_m = inv.view(1, 1, 1, -1).expand_as(d_m)
            pm = d_m.new_full(d_m.shape[:-1] + (P,), -1.0).scatter_reduce(-1, idx_m, d_m, 'amax')
            idx_o = inv.view(1, 1, -1).expand_as(d_obs)
            po = d_obs.new_full(d_obs.shape[:-1] + (P,), -1.0).scatter_reduce(-1, idx_o, d_obs, 'amax')
            self.add(f"pool{deg}_crps", crps_any(pm, po).mean(-1))
        M = d_m.shape[1]
        e1 = (d_m - d_obs.unsqueeze(1)).norm(dim=-1).mean(1)                              # [B, L]
        if M > 1:
            diff = (d_m.unsqueeze(1) - d_m.unsqueeze(2)).norm(dim=-1)                     # [B, M, M, L]
            e2 = diff.sum((1, 2)) / (M * (M - 1))
        else:
            e2 = torch.zeros_like(e1)
        self.add("es_dhw", e1 - 0.5 * e2)
        vs = 0.0
        S = t_r.shape[1]
        for lag in (1, 7, 14, 28):
            if lag >= S:
                continue
            yo = (t_r[:, lag:] - t_r[:, :-lag]).abs().sqrt()                              # [B, S - lag, R]
            ym = (m_r[:, :, lag:] - m_r[:, :, :-lag]).abs().sqrt().mean(1)
            vs = vs + ((yo - ym) ** 2).mean(1)                                            # [B, R]
        self.add("vs_sst", vs.mean(-1))

    @torch.no_grad()
    def mhw(self, starts, m_r, t_r, h4, mean_r):
        """Marine heatwave days and cumulative intensity at the reef cells, per lead."""
        d = self.d
        S = t_r.shape[1]
        idx = starts[:, None] + torch.arange(-4, S, device=starts.device)            # [B, 4 + S]
        thr = self.mhw_thr[self.doy[idx]]                                            # [B, 4 + S, R]
        clim = d.clim[idx][..., self.reef]
        lead_mask = torch.stack([(torch.arange(S, device=t_r.device) < h).float() for h in self.leads])
        def decode(sst):                                                              # [..., S, R]
            hv = h4.view(h4.shape[0], *([1] * (sst.dim() - 3)), *h4.shape[1:])
            full = torch.cat([hv.expand(*sst.shape[:-2], *h4.shape[1:]), sst], -2)
            th = thr.view(thr.shape[0], *([1] * (sst.dim() - 3)), *thr.shape[1:])
            cl = clim[:, 4:].view(clim.shape[0], *([1] * (sst.dim() - 3)), S, clim.shape[-1])
            flag = mhw_days(full, th)
            inten = flag * (sst - cl)
            days = torch.einsum('...sr,ls->...lr', flag, lead_mask)
            ci = torch.einsum('...sr,ls->...lr', inten, lead_mask)
            return days, ci
        do, co = decode(t_r)
        dm, cm = decode(m_r)                                                         # [B, M, L, R]
        dd, cd = decode(mean_r)
        for k, v in (('mhw_days_obs', do), ('mhw_days_fc', dm.mean(1)), ('mhw_days_md', dd),
                     ('mhw_days_crps', crps_any(dm, do)), ('p_mhw', (dm >= 1).float().mean(1)),
                     ('mhw_ci_obs', co), ('mhw_ci_fc', cm.mean(1)), ('mhw_ci_md', cd),
                     ('mhw_ci_crps', crps_any(cm, co))):
            self.add(k, v)

    def save(self, path, meta, n_members):
        d = self.d
        arrays = {k: torch.cat(v).numpy() for k, v in self.out.items()}
        issue = d.dates[d.splits["test"].starts.cpu().numpy() - 1]
        oy, ox = np.divmod(d.ocean_idx[self.reef.cpu().numpy()], d.W)
        arrays.update(issue_dates=issue.values.astype("datetime64[D]"), leads=np.array(self.leads),
                      reef_lat=d.lat[oy], reef_lon=d.lon[ox], n_members=np.array(n_members),
                      meta=np.array(json.dumps(meta)))
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays)
        e = arrays["dhw_fc"] - arrays["dhw_obs"]
        print(f"exported {path.name}: {len(issue)} issue days; expected-DHW RMSE by lead "
              f"{np.sqrt((e ** 2).mean((0, 2))).round(3)}, mean member SD {arrays['dhw_sd'].mean((0, 2)).round(3)}",
              flush=True)


@torch.no_grad()
def point_dhw(d, base_fn, split, acc):
    """Point-forecast and observed DHW at the reef cells and leads, [n, L, R] each."""
    f_all, o_all = [], []
    r, mmm = acc.reef, d.mmm_t[acc.reef]
    for starts in d.iterate(split, 16, shuffle=False):
        hist = d.observed_history(starts, DHW_WINDOW)[..., r]
        f_all.append(forecast_dhw(hist, base_fn(starts)[..., r], mmm)[:, acc.li])
        o_all.append(forecast_dhw(hist, d.truth_degc(starts)[..., r], mmm)[:, acc.li])
    return torch.cat(f_all), torch.cat(o_all)


def mos_quantiles(f, o, n_bins=8, min_count=50):
    """Bin edges (upper) and the quantiles of the error o - f per forecast-DHW bin, for one lead
    (error dressing: members are max(f + quantile, 0)). f, o flattened."""
    o = o - f
    probs = (torch.arange(N_MEMBERS, device=f.device, dtype=torch.float32) + 0.5) / N_MEMBERS
    pos = f > 0.01
    edges = [0.01]
    if pos.sum() >= min_count:
        qs = torch.quantile(f[pos].float(), torch.linspace(0, 1, n_bins + 1, device=f.device)[1:-1])
        edges += sorted(set(float(q) for q in qs if q > 0.01))
    bins, lo = [], -1.0
    for hi in edges + [float("inf")]:
        m = (f > lo) & (f <= hi)
        sample = o[m] if m.sum() >= min_count else o[pos] if lo >= 0.01 else o[~pos]
        if sample.numel() == 0:
            sample = o
        bins.append((hi, torch.quantile(sample.float(), probs)))
        lo = hi
    return bins


class FoundationMembers:
    """Zero-shot time-series foundation model applied to the daily SST of each reef cell separately (raw degC,
    `context` observed days before the issue day, no fine-tuning, no climatology removed).
      chronos_bolt  Chronos-Bolt (Ansari et al. 2024; amazon/chronos-bolt-base): quantile forecasts at the levels
                    (k + 0.5) / M, k = 0..M-1; member k takes level k at every lead (comonotone members, i.e. a
                    rank-coherent trajectory per level). Levels outside the trained 0.1-0.9 range are capped by
                    the pipeline; leads beyond its native 64 days are rolled forward by the pipeline itself.
      moirai        Moirai-1.1-R (Woo et al. 2024; Salesforce/moirai-1.1-R-base): M sample paths."""

    def __init__(self, kind, path, pred_len, n_members, context, bs):
        self.kind, self.S, self.M, self.C, self.bs = kind, pred_len, n_members, context, bs
        if kind == "chronos_bolt":
            from chronos import BaseChronosPipeline
            self.pipe = BaseChronosPipeline.from_pretrained(path or "amazon/chronos-bolt-base", device_map="cuda",
                                                            torch_dtype=torch.float32)
            self.levels = [(k + 0.5) / n_members for k in range(n_members)]
        else:
            from uni2ts.model.moirai import MoiraiForecast, MoiraiModule
            torch.manual_seed(777)
            self.model = MoiraiForecast(module=MoiraiModule.from_pretrained(path or "Salesforce/moirai-1.1-R-base"),
                                        prediction_length=pred_len, context_length=context, patch_size=32,
                                        num_samples=n_members, target_dim=1, feat_dynamic_real_dim=0,
                                        past_feat_dynamic_real_dim=0).cuda().eval()

    @torch.no_grad()
    def __call__(self, ctx):
        """ctx [B, C, R] observed degC -> members [B, M, S, R] degC."""
        B, C, R = ctx.shape
        x = ctx.permute(0, 2, 1).reshape(B * R, C).float()
        out = []
        for i in range(0, len(x), self.bs):
            xb = x[i:i + self.bs]
            if self.kind == "chronos_bolt":
                q, _ = self.pipe.predict_quantiles(xb.cpu(), prediction_length=self.S, quantile_levels=self.levels)
                y = q.permute(0, 2, 1)                                                   # [n, M, S]
            else:
                y = self.model(past_target=xb[..., None], past_observed_target=torch.ones_like(xb[..., None]).bool(),
                               past_is_pad=torch.zeros_like(xb).bool())
                y = y[..., 0] if y.dim() == 4 else y                                     # [n, M, S]
            assert y.shape[1:] == (self.M, self.S), y.shape
            out.append(y.to(ctx.device, torch.float32))
        return torch.cat(out).view(B, R, self.M, self.S).permute(0, 2, 3, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--region", required=True)
    p.add_argument("--run")
    p.add_argument("--runs", nargs="+")
    p.add_argument("--ref", choices=["dampedpersist", "lim"])
    p.add_argument("--mos")
    p.add_argument("--ar", action="store_true")
    p.add_argument("--mcdrop", action="store_true", help="--run of a deterministic model: MC dropout members")
    p.add_argument("--point", help="deterministic model as a one-member forecast")
    p.add_argument("--n_members", type=int, default=16)
    p.add_argument("--recal", action="store_true")
    p.add_argument("--pred_len", type=int, default=84, help="horizon of --ref / --mos dampedpersist")
    p.add_argument("--n_eof", type=int, default=30)
    p.add_argument("--tau0", type=int, default=7)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--name", default="", help="output name (default from the source)")
    p.add_argument("--fm", choices=["chronos_bolt", "moirai"], help="zero-shot foundation-model reference")
    p.add_argument("--fm_path", default="", help="local weight directory of --fm (offline boxes)")
    p.add_argument("--context", type=int, default=512, help="--fm: observed days given as context")
    p.add_argument("--fm_bs", type=int, default=1024, help="--fm: series per forward pass")
    global N_MEMBERS
    c = p.parse_args()
    N_MEMBERS = c.n_members
    t0 = time.time()
    region = c.region

    def ref_args():
        return T.parse([f"--model=dampedpersist", f"--pred_len={c.pred_len}", f"--region={region}"])

    meta = {k: v for k, v in vars(c).items() if v}
    if c.mos:                                                     # ---------------- DHW-MOS of a point forecast
        if c.mos == "dampedpersist":
            a = ref_args(); d = region_data(region, a); d.rho = d.damped_persistence(a.pred_len); model = None
        else:
            a = args_of(region, c.mos); d = region_data(region, a); model = load_model(region, c.mos, a, d)
        fn = lambda st: T.forecast(a, d, model, st)
        acc = Accumulator(d, a.pred_len)
        fv, ov = point_dhw(d, fn, "val", acc)
        fbins = [mos_quantiles(fv[:, l].flatten(), ov[:, l].flatten()) for l in range(len(acc.leads))]
        ft, ot = point_dhw(d, fn, "test", acc)
        q = torch.empty(ft.shape[0], N_MEMBERS, *ft.shape[1:], device=ft.device)
        for l, bins in enumerate(fbins):
            f = ft[:, l]
            lo = torch.full_like(f, -1.0)
            for hi, qv in bins:
                m = (f > lo) & (f <= hi)
                dressed = (f.unsqueeze(1) + qv.view(1, -1, 1)).clamp_min(0)
                q[:, :, l] = torch.where(m.unsqueeze(1), dressed, q[:, :, l])
                lo = torch.full_like(f, hi)
        for i in range(0, ft.shape[0], 256):
            acc.dhw_stats(q[i:i + 256], ot[i:i + 256])
        n = ft.shape[0]
        for k in ("sst_se", "sst_var", "sst_crps"):
            acc.out[k] = [torch.full((n, a.pred_len), float("nan"))]
        name = c.name or f"rev_mos_{c.mos if c.mos != 'dampedpersist' else 'dampedpersist_S%d' % c.pred_len}"
        acc.save(ROOT / "exports" / region / f"{name}.npz", meta, N_MEMBERS)
        return

    gen = torch.Generator(device="cuda")
    sst_nan = False
    if c.fm:                                                      # ---------------- zero-shot foundation model
        a = ref_args(); d = region_data(region, a)
        reef = torch.nonzero(T.reef_mask(d)).squeeze(1)
        fm = FoundationMembers(c.fm, c.fm_path, a.pred_len, N_MEMBERS, c.context, c.fm_bs)

        def member_fn(st):
            # reef cells from the model; the other ocean cells carry climatology and are not scored (sst_* NaN)
            out = d.clim_at(st).unsqueeze(1).repeat(1, N_MEMBERS, 1, 1)
            out[..., reef] = fm(d.observed_history(st, c.context)[..., reef])
            return out
        n_members, name, sst_nan = N_MEMBERS, c.name or f"rev_fm_{c.fm}_S{a.pred_len}", True
    elif c.ref == "lim":                                          # ---------------- stochastic LIM
        from coral.lim import LIM
        a = ref_args(); d = region_data(region, a)
        lim = LIM(d, n_eof=c.n_eof, tau0=c.tau0)
        meta["eof_variance_explained"] = lim.explained
        print(f"LIM: {c.n_eof} EOFs explain {lim.explained:.1%} of the training departure variance", flush=True)
        gen.manual_seed(777)
        member_fn = lambda st: T.members_degc(d, lim.members(st, a.pred_len, N_MEMBERS, gen), st)
        n_members, name = N_MEMBERS, c.name or f"rev_lim_S{a.pred_len}"
    elif c.ref == "dampedpersist" or (c.run and c.ar):             # ---------------- point forecast + AR noise
        if c.ref:
            a = ref_args(); d = region_data(region, a); d.rho = d.damped_persistence(a.pred_len); model = None
        else:
            a = args_of(region, c.run); d = region_data(region, a); model = load_model(region, c.run, a, d)
        base_fn = lambda st: T.forecast(a, d, model, st)
        if c.recal:
            alpha, beta = fit_recal(base_fn, d)
            raw_fn = base_fn
            base_fn = lambda st: d.clim_at(st) + alpha + beta * (raw_fn(st) - d.clim_at(st))
        sig, rho = fit_ar(base_fn, d)
        gen.manual_seed(12345)
        member_fn = lambda st: ar_members(base_fn(st), sig, rho, N_MEMBERS, gen)
        stem = c.run or f"dampedpersist_S{a.pred_len}"
        n_members = N_MEMBERS
        name = c.name or (f"rev_{'emos' if c.recal else 'ar'}_{stem}")
    elif c.point:                                                 # ---------------- one-member point forecast
        a = args_of(region, c.point); d = region_data(region, a); model = load_model(region, c.point, a, d)
        member_fn = lambda st: T.forecast(a, d, model, st).unsqueeze(1)
        n_members, name = 1, c.name or f"rev_pt_{c.point}"
    elif c.run and c.mcdrop:                                      # ---------------- MC dropout
        a = args_of(region, c.run); d = region_data(region, a); model = load_model(region, c.run, a, d)
        for mod in model.modules():
            if isinstance(mod, torch.nn.Dropout) or hasattr(mod, "p"):
                mod.train()
        torch.manual_seed(777)
        member_fn = lambda st: torch.stack([T.forecast(a, d, model, st) for _ in range(N_MEMBERS)], dim=1)
        n_members, name = N_MEMBERS, c.name or f"rev_mcd_{c.run}"
    elif c.runs:                                                  # ---------------- deep ensemble
        a = args_of(region, c.runs[0]); d = region_data(region, a)
        models = [(args_of(region, s), None) for s in c.runs]
        models = [(ai, load_model(region, s, ai, d)) for (ai, _), s in zip(models, c.runs)]
        member_fn = lambda st: torch.stack([T.forecast(ai, d, m, st) for ai, m in models], dim=1)
        n_members, name = len(c.runs), c.name or f"rev_deep_{c.runs[0]}_n{len(c.runs)}"
    else:                                                         # ---------------- stochastic model
        a = args_of(region, c.run); a.eval_members = N_MEMBERS; d = region_data(region, a)
        model = load_model(region, c.run, a, d)
        gen.manual_seed(777)
        member_fn = lambda st: T.forecast_ensemble(a, d, model, st, gen)
        n_members = N_MEMBERS
        name = c.name or (f"rev_ens_{c.run}" if N_MEMBERS == 16 else f"rev_ens{N_MEMBERS}_{c.run}")

    acc = Accumulator(d, a.pred_len)
    with torch.no_grad():
        for starts in d.iterate("test", c.bs, shuffle=False):
            acc.members(starts, member_fn(starts))
    if sst_nan:
        n = sum(len(v) for v in acc.out["dhw_obs"])
        for k in ("sst_se", "sst_var", "sst_crps"):       # ocean-cell means; vs_sst uses the reef cells only
            acc.out[k] = [torch.full((n, a.pred_len), float("nan"))]
    meta["seconds"] = round(time.time() - t0)
    acc.save(ROOT / "exports" / region / f"{name}.npz", meta, n_members)


if __name__ == "__main__":
    main()
