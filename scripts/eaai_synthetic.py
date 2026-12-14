#!/usr/bin/env python3
"""Synthetic check of Propositions 1 and 2 with a known process (numpy only, no training) -> results/eaai/synthetic/.

HotSpot x_t = m_t + a_t: seasonal climatology m_t (peak phase drawn per case in the warm season) plus an AR(1) anomaly
a_t = phi a_{t-1} + e_t with stationary s.d. s. A case is issued at t = 0 with the past 84 days and a_0 known; the
DHW at lead h sums g(x) = x 1[x >= 1] / 7 over the 84-day window ending at day h (84 - h observed days + h forecast
days), as in Eq. (dhw_lead). The true forecast distribution is the AR(1) conditional law; the outcome is one more path.
Three forecasts of 16 members, all with the correct daily marginals N(mu_t, sigma_t^2) except the first:
  mean       DHW of the conditional mean mu_t (one value)
  indep      members drawn independently per day from the correct marginal (coherence removed, as `gaussnoise`)
  coherent   members drawn as AR(1) paths (correct joint law, as the Stochastic Modal Decoder intends)
Reference: Eq. (eg) summed over the window (closed form of the expected DHW) and a 4000-path Monte Carlo per case.
Outputs: props.csv (scores per lead), sweep_phi.csv, sweep_sigma.csv, spatial.csv, figures/fig_synthetic_props.*
  python scripts/eaai_synthetic.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results" / "eaai" / "synthetic"
LEADS, W, M, NREF = (28, 56, 84), 84, 16, 4000
C0, AMP = -0.35, 0.95          # climatological HotSpot: -1.3 .. +0.6 degC over the year


def g(x):
    return np.where(x >= 1.0, x, 0.0)


def clim(t, peak):
    return C0 + AMP * np.cos(2 * np.pi * (t - peak) / 365.0)


def cond_moments(a0, phi, s, h):
    """Mean and s.d. of a_1..a_h given a_0 (AR(1) with stationary s.d. s)."""
    k = np.arange(1, h + 1)
    return a0[:, None] * phi ** k, s * np.sqrt(1 - phi ** (2 * k))[None, :]


def paths(a0, phi, s, h, n, rng):
    """n AR(1) continuations of every a0 -> [cases, n, h]."""
    e = rng.standard_normal((len(a0), n, h)) * s * np.sqrt(1 - phi ** 2)
    a = np.empty_like(e)
    prev = np.repeat(a0[:, None], n, 1)
    for j in range(h):
        prev = phi * prev + e[:, :, j]
        a[:, :, j] = prev
    return a


def crps_ens(ens, y):
    """Fair CRPS of an ensemble [cases, M] against y [cases]."""
    m = ens.shape[1]
    t1 = np.abs(ens - y[:, None]).mean(1)
    t2 = np.abs(ens[:, :, None] - ens[:, None, :]).sum((1, 2)) / (2 * m * (m - 1))
    return t1 - t2


def simulate(n_cases=3000, phi=0.97, s=0.6, seed=0, leads=LEADS, m=M, nref=NREF):
    rng = np.random.default_rng(seed)
    peak = rng.uniform(20, 140, n_cases)                         # warm-season peak 20-140 days after issue
    past = paths(rng.standard_normal(n_cases) * s, phi, s, W, 1, rng)[:, 0]   # 84 observed days, then issue
    a0 = past[:, -1]
    tp = np.arange(-W + 1, 1)
    xpast = clim(tp[None], peak[:, None]) + past                 # days -83..0
    rows, raw = [], {}
    for h in leads:
        tf = np.arange(1, h + 1)
        mc = clim(tf[None], peak[:, None])
        c = g(xpast[:, h:]).sum(1) / 7 if h < W else np.zeros(n_cases)      # observed part of the window
        mu_a, sd = cond_moments(a0, phi, s, h)
        mu = mc + mu_a
        z = (mu - 1) / sd
        exp_closed = c + (mu * norm.cdf(z) + sd * norm.pdf(z)).sum(1) / 7  # Eq. (eg) summed over the window
        dhw_mean = c + g(mu).sum(1) / 7
        y = c + g(mc + paths(a0, phi, s, h, 1, rng)[:, 0]).sum(1) / 7          # outcome
        coh = c[:, None] + g(mc[:, None] + paths(a0, phi, s, h, m, rng)).sum(2) / 7
        ind = c[:, None] + g(mu[:, None] + sd[:, None] * rng.standard_normal((n_cases, m, h))).sum(2) / 7
        # Monte Carlo truth in chunks (cases x 4000 paths)
        ref_mean, ref_var, ref_p4, ref_p8 = (np.empty(n_cases) for _ in range(4))
        for i in range(0, n_cases, 100):
            sl = slice(i, i + 100)
            r = c[sl, None] + g(mc[sl, None] + paths(a0[sl], phi, s, h, nref, rng)).sum(2) / 7
            ref_mean[sl], ref_var[sl] = r.mean(1), r.var(1)
            ref_p4[sl], ref_p8[sl] = (r >= 4).mean(1), (r >= 8).mean(1)
        e4, e8 = (y >= 4).astype(float), (y >= 8).astype(float)
        for name, ens in (("mean", dhw_mean[:, None]), ("indep", ind), ("coherent", coh)):
            ex = ens.mean(1)
            p4, p8 = (ens >= 4).mean(1), (ens >= 8).mean(1)
            rows.append(dict(
                lead=h, forecast=name,
                bias_vs_truth=float(np.mean(ex - ref_mean)),
                rmse_exp_vs_outcome=float(np.sqrt(np.mean((ex - y) ** 2))),
                rmse_exp_vs_truth=float(np.sqrt(np.mean((ex - ref_mean) ** 2))),
                var_ratio=float(np.mean(ens.var(1, ddof=1)) / np.mean(ref_var)) if ens.shape[1] > 1 else 0.0,
                p4_mae_vs_truth=float(np.mean(np.abs(p4 - ref_p4))),
                p4_bias_vs_truth=float(np.mean(p4 - ref_p4)),
                brier4=float(np.mean((p4 - e4) ** 2)), brier8=float(np.mean((p8 - e8) ** 2)),
                crps=float(np.mean(crps_ens(ens, y))) if ens.shape[1] > 1 else float(np.mean(np.abs(ex - y))),
                base_rate4=float(e4.mean())))
        rows.append(dict(lead=h, forecast="closed form Eq. (eg)",
                         bias_vs_truth=float(np.mean(exp_closed - ref_mean)),
                         rmse_exp_vs_truth=float(np.sqrt(np.mean((exp_closed - ref_mean) ** 2))),
                         rmse_exp_vs_outcome=float(np.sqrt(np.mean((exp_closed - y) ** 2)))))
        raw[h] = dict(ref_mean=ref_mean, closed=exp_closed, dhw_mean=dhw_mean, ref_p4=ref_p4,
                      p4_ind=(ind >= 4).mean(1), p4_coh=(coh >= 4).mean(1), ex_ind=ind.mean(1), ex_coh=coh.mean(1))
    return pd.DataFrame(rows), raw


def sweep_phi(phis=(0.0, 0.5, 0.8, 0.9, 0.95, 0.97, 0.99), s=0.6, h=84):
    """Fixed marginal s.d. (stationary s), growing day-to-day persistence."""
    out = []
    for phi in phis:
        df, _ = simulate(n_cases=1500, phi=phi, s=s, seed=1, leads=(h,), nref=2000)
        for _, r in df[df.forecast.isin(["indep", "coherent"])].iterrows():
            out.append(dict(phi=phi, forecast=r.forecast, var_ratio=r.var_ratio, p4_mae=r.p4_mae_vs_truth,
                            brier4=r.brier4, crps=r.crps, rmse_exp=r.rmse_exp_vs_outcome, bias=r.bias_vs_truth))
    return pd.DataFrame(out)


def sweep_sigma(mus=(0.0, 0.5, 0.9, 1.1, 1.5), sigmas=np.linspace(0.05, 1.5, 30), n=400000, seed=2):
    """J(mu, sigma) = E[g(x)] - g(mu): closed form against Monte Carlo (Proposition 1, Eq. gap)."""
    rng = np.random.default_rng(seed)
    u = rng.standard_normal(n)
    out = []
    for mu in mus:
        for sg in sigmas:
            z = (mu - 1) / sg
            closed = mu * norm.cdf(z) + sg * norm.pdf(z) - g(np.array(mu))
            out.append(dict(mu=mu, sigma=sg, J_closed=float(closed), J_mc=float(g(mu + sg * u).mean() - g(np.array(mu))),
                            dJ_dsigma=float(norm.pdf(z) * (1 - (mu - 1) / sg ** 2))))
    return pd.DataFrame(out)


def spatial(n_cases=1200, n_cells=24, rho=0.8, phi=0.97, s=0.6, h=84, seed=3, m=M, nref=400, chunk=20):
    """Reef area under an alert (share of cells with DHW >= 4 at 84 days): members coherent across cells
    (one-factor correlation rho) versus the same members shuffled cell by cell (independent across cells); every
    cell is temporally coherent and has the correct marginals in both. Issued from a_0 = 0 at every cell."""
    rng = np.random.default_rng(seed)
    peak = rng.uniform(20, 140, n_cases)
    tf = np.arange(1, h + 1)

    def area(pk, n):                                                  # [cases, n, cells] -> alert-area [cases, n]
        z0 = np.zeros(len(pk))
        com = paths(z0, phi, s, h, n, rng)[:, :, None]
        loc = np.stack([paths(z0, phi, s, h, n, rng) for _ in range(n_cells)], 2)
        x = clim(tf[None], pk[:, None])[:, None, None] + np.sqrt(rho) * com + np.sqrt(1 - rho) * loc
        return g(x).sum(-1) / 7 >= 4                                  # [cases, n, cells]

    y, coh, ind, ref = [], [], [], []
    for i in range(0, n_cases, chunk):
        pk = peak[i:i + chunk]
        y.append(area(pk, 1)[:, 0].mean(-1))
        a = area(pk, m)
        coh.append(a.mean(-1))
        perm = np.stack([rng.permutation(m) for _ in range(n_cells)], 1)          # [m, cells]
        ind.append(a[:, perm, np.arange(n_cells)[None, :]].mean(-1))
        ref.append(area(pk, nref).mean(-1))
    y, coh, ind, ref = (np.concatenate(v) for v in (y, coh, ind, ref))
    rows = []
    for name, ens in (("coherent", coh), ("indep. across cells", ind)):
        rows.append(dict(forecast=name, area_crps=float(np.mean(crps_ens(ens, y))),
                         area_sd=float(np.mean(ens.std(1, ddof=1))), area_sd_truth=float(np.mean(ref.std(1))),
                         area_mean_bias=float(np.mean(ens.mean(1) - ref.mean(1)))))
    return pd.DataFrame(rows)


def figure(props, raw, sp, ss):
    import matplotlib.pyplot as plt
    from coral.plotstyle import apply, save
    apply(8)
    BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#52514e"
    fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.1))
    a = ax[0]
    for mu, mk in ((0.0, "o"), (0.5, "s"), (0.9, "^"), (1.1, "D")):
        q = ss[ss.mu == mu]
        a.plot(q.sigma, q.J_closed, color=GRAY if mu > 1 else BLUE, lw=1.2, alpha=0.5 + 0.5 * mu / 1.1)
        a.plot(q.sigma[::4], q.J_mc[::4], mk, ms=3, mfc="none", color=GRAY if mu > 1 else BLUE)
        a.annotate(f"$\\mu$={mu:g}", (q.sigma.iloc[-1], q.J_closed.iloc[-1]), fontsize=6, xytext=(2, 0),
                   textcoords="offset points", va="center")
    a.axhline(0, color="#c3c2b7", lw=0.6)
    a.set(xlabel="Forecast s.d. $\\sigma$ (°C)", ylabel="$J(\\mu,\\sigma)$ (°C)", title="(a) Conversion gap")
    a.set_xlim(0, 1.75)
    a = ax[1]
    for h, mk in zip(LEADS, ("o", "s", "^")):
        r = raw[h]
        a.plot(r["ref_mean"], r["dhw_mean"], mk, ms=1.2, color=ORANGE, alpha=0.25, rasterized=True)
    h = 84
    lim = [0, np.percentile(raw[h]["ref_mean"], 99.5)]
    a.plot(lim, lim, color=GRAY, lw=0.8)
    a.set(xlabel="True expected DHW (°C-weeks)", ylabel="DHW of the mean (°C-weeks)",
          title="(b) Mean decoding", xlim=lim, ylim=lim)
    a = ax[2]
    x = np.arange(len(LEADS))
    for k, (name, col, mk) in enumerate((("indep", ORANGE, "s"), ("coherent", BLUE, "o"))):
        q = props[props.forecast == name].set_index("lead").loc[list(LEADS)]
        a.plot(x, q.var_ratio, marker=mk, color=col, lw=1.5, ms=4, label=name)
    a.axhline(1, color=GRAY, lw=0.6, ls="--")
    a.set_xticks(x, [f"{h} d" for h in LEADS])
    a.set(ylabel="Ensemble DHW variance / true", title="(c) Spread of DHW", ylim=(0, 1.2))
    a.legend(frameon=False, fontsize=6.5, loc="lower left")
    a = ax[3]
    for name, col, mk in (("indep", ORANGE, "s"), ("coherent", BLUE, "o")):
        q = sp[sp.forecast == name]
        a.plot(q.phi, q.p4_mae, marker=mk, color=col, lw=1.5, ms=4, label=name)
    a.set(xlabel="Day-to-day persistence $\\phi$", ylabel="|P(DHW$\\geq$4) $-$ truth|, 84 d", title="(d) Alert probability")
    a.legend(frameon=False, fontsize=6.5)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(labelsize=6.5)
    fig.tight_layout(w_pad=0.8)
    save(fig, ROOT / "figures" / "fig_synthetic_props")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    props, raw = simulate()
    props.to_csv(OUT / "props.csv", index=False)
    print(props.round(4).to_string(index=False), flush=True)
    ss = sweep_sigma()
    ss.to_csv(OUT / "sweep_sigma.csv", index=False)
    print("Prop 1 closed form vs MC, max |diff| =", float((ss.J_closed - ss.J_mc).abs().max()))
    print("dJ/dsigma > 0 for every mu < 1:", bool((ss[ss.mu < 1].dJ_dsigma > 0).all()),
          "| J < 0 somewhere for mu = 1.1:", bool((ss[ss.mu == 1.1].J_closed < 0).any()))
    sp = sweep_phi()
    sp.to_csv(OUT / "sweep_phi.csv", index=False)
    print(sp.round(4).to_string(index=False), flush=True)
    spa = spatial()
    spa.to_csv(OUT / "spatial.csv", index=False)
    print(spa.round(4).to_string(index=False))
    figure(props, raw, sp, ss)


if __name__ == "__main__":
    main()
