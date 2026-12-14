#!/usr/bin/env python3
"""Moving-block bootstrap intervals for the relative economic value (REV) of Section 6.7 (Fig. 11, Table rev).

Analysis of existing exports only (no training, no inference). Two parts:

  all   all test issue days, Alert Level 1 / 2 (DHW >= 4 / 8), contingency counts of the analysis cache
        (results/eaai/cache, as in eaai_analysis.rev_model); resampling = the paper's moving-block bootstrap of issue
        days (eaai_analysis.weights: 1000 resamples, blocks of 90 issue days, seed 20261030), shared by every model.
  crw   weeks with a CRW Four-Month Outlook, event = CRW Alert Level 1 within the target week (al1_week) and the
        CoralTemp check (coraltemp), matched samples exactly as crw_fair.matched; resampling = moving blocks of 13
        consecutive outlook initial-condition weeks (about 90 days), 1000 resamples, seed 20261111.

For each resample, REV is computed per seed and averaged over seeds (as in the paper); the point estimate is the
paper's value. Reported: maximum REV and REV at cost/loss 0.05 with 2.5-97.5 % intervals, the paired difference
ModalCast minus each reference with its interval, and the share of the cost/loss grid on which that difference is
significantly positive / negative.

  python scripts/rev_bootstrap.py            -> results/eaai/analysis/rev_boot.{csv,md}
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eaai_analysis as A  # noqa: E402
import crw_fair as CF      # noqa: E402

ALPHA = A.ALPHA
I05 = int(np.argmin(np.abs(ALPHA - 0.05)))
LOG = []


def say(s=""):
    print(s, flush=True)
    LOG.append(s)


def rev_curves(H, F, E, N):
    """H, F [B, S, T]; E, N [B, S] -> REV [B, A], mean over seeds of the per-seed envelope."""
    return A.rev_from_counts(H.astype(np.float64), F.astype(np.float64), E.astype(np.float64),
                             N.astype(np.float64)).mean(1)


def summarise(curves, ref_names, part, event, lead, rows):
    """curves: name -> (point [A], boot [B, A])."""
    fp, fb = curves["full"]
    for n, (p, b) in curves.items():
        mx_b = np.nanmax(b, 1)
        row = dict(part=part, event=event, lead=lead, model=n,
                   max_rev=np.nanmax(p), max_lo=np.percentile(mx_b, 2.5), max_hi=np.percentile(mx_b, 97.5),
                   rev05=p[I05], rev05_lo=np.percentile(b[:, I05], 2.5), rev05_hi=np.percentile(b[:, I05], 97.5))
        if n != "full":
            dmax = np.nanmax(fb, 1) - mx_b
            d = fb - b                                                         # [B, A]
            lo, hi = np.percentile(d, 2.5, 0), np.percentile(d, 97.5, 0)
            row.update(dmax=np.nanmax(fp) - np.nanmax(p), dmax_lo=np.percentile(dmax, 2.5),
                       dmax_hi=np.percentile(dmax, 97.5), d05=fp[I05] - p[I05], d05_lo=lo[I05], d05_hi=hi[I05],
                       share_full_better=np.mean(fp > p), share_sig_better=np.mean(lo > 0),
                       share_sig_worse=np.mean(hi < 0))
        rows.append(row)


# ------------------------------------------------------------------ all issue days
def part_all(rows):
    W = A.weights() * len(A.load("SCS", A.IT, "full")["issue_dates"])        # [NB, I] occurrence counts
    models = ["full", "gaussnoise", "tokn", "det", "ar_persist", "lim"]
    for k in (4, 8):
        data = {}
        for v in models:
            b, vv = A.src(v)
            ds = [A.load(r, b, vv) for r in A.REGIONS]
            hit = sum(d[f"hit{k}"].astype(np.float32) for d in ds)          # [S, I, 3, T]
            fa = sum(d[f"fa{k}"].astype(np.float32) for d in ds)
            ev = sum(d[f"ev{k}"].astype(np.float32) for d in ds)            # [S, I, 3]
            n = sum(d["n"].astype(np.float32) for d in ds)
            data[v] = (hit, fa, ev, n)
        for li, L in enumerate(A.LEADS):
            curves = {}
            for v, (hit, fa, ev, n) in data.items():
                pt = rev_curves(hit[:, :, li].sum(1)[None], fa[:, :, li].sum(1)[None],
                                ev[:, :, li].sum(1)[None], n[:, :, li].sum(1)[None])[0]
                bt = rev_curves(np.einsum("bi,sit->bst", W, hit[:, :, li]), np.einsum("bi,sit->bst", W, fa[:, :, li]),
                                np.einsum("bi,si->bs", W, ev[:, :, li]), np.einsum("bi,si->bs", W, n[:, :, li]))
                curves[v] = (pt, bt)
            summarise(curves, models[1:], "all", f"AL{1 if k == 4 else 2}", L, rows)


# ------------------------------------------------------------------ CRW-matched weeks
def matched_by_ic(names):
    """As crw_fair.matched, but returns per-sample initial-condition index; events al1_week and coraltemp only."""
    import crw_outlook as CW
    zc = np.load(CF.CRW / "crw_baa.npz", allow_pickle=True)
    ics, week1 = zc["ic_dates"].astype("datetime64[D]"), zc["week1"].astype("datetime64[D]")
    P = CW.p_alert1(zc["baa"])
    ic_end = ics + np.timedelta64(6, "D")
    ct = np.load(CF.CRW / "coraltemp_reef.npz", allow_pickle=True)
    ctpos = {d: i for i, d in enumerate(ct["dates"].astype("datetime64[D]").tolist())}
    events = ("al1_week", "coraltemp")
    res = {L: {e: {"ic": [], "ev": [], "crw": [], **{n: [] for n in names}} for e in events} for L in A.LEADS}
    for reg in A.REGIONS:
        files = {n: sorted((ROOT / "exports" / reg).glob(g)) for n, g in names.items()}
        z0 = np.load(files["full"][0])
        dates = z0["issue_dates"].astype("datetime64[D]")
        dpos = {d: i for i, d in enumerate(dates.tolist())}
        key = lambda la, lo: (round(float(la), 3), round(float(lo), 3))
        cpos = {key(la, lo): j for j, (la, lo) in enumerate(zip(zc["lat"], zc["lon"])) if zc["region"][j] == reg}
        cols = np.array([cpos.get(key(la, lo), -1) for la, lo in zip(z0["reef_lat"], z0["reef_lon"])])
        okc = cols >= 0
        prob = {n: [np.load(f)["p_al1w"] for f in fl] for n, fl in files.items()}
        obs_w, obs_d = z0["al1w_obs"], z0["dhw_obs"]
        for li, L in enumerate(A.LEADS):
            for i in range(len(ics)):
                issue = ic_end[i].tolist()
                if issue not in dpos:
                    continue
                target = ic_end[i] + np.timedelta64(L, "D")
                wk = int((target - week1[i]).astype(int) // 7)
                if not 0 <= wk < 20:
                    continue
                pc = np.full(len(cols), np.nan, np.float32)
                pc[okc] = P[i, wk, cols[okc]]
                t = dpos[issue]
                ok = np.isfinite(pc) & np.isfinite(obs_d[t, li])
                if not ok.any():
                    continue
                week_end = (week1[i] + np.timedelta64(7 * wk + 6, "D")).tolist()
                ev = {"al1_week": (obs_w[t, li] >= 0.5, ok)}
                if week_end in ctpos:
                    s = np.full(len(cols), np.nan, np.float32)
                    s[okc] = ct["al1_share"][ctpos[week_end], cols[okc]]
                    ev["coraltemp"] = (s >= 0.5, ok & np.isfinite(s))
                for e, (o, sel) in ev.items():
                    r = res[L][e]
                    r["ic"].append(np.full(sel.sum(), i))
                    r["ev"].append(o[sel])
                    r["crw"].append(pc[sel])
                    for n in names:
                        r[n].append(np.stack([p[t, li][sel] for p in prob[n]]))
    for L in A.LEADS:
        for e in events:
            r = res[L][e]
            for k in ("ic", "ev", "crw"):
                r[k] = np.concatenate(r[k])
            for n in names:
                r[n] = np.concatenate(r[n], 1)
    return res, len(ics)


def counts_by_ic(p, ev, ic, n_ic, thr):
    """p [S, n] -> H, F [S, n_ic, T]; E, N [S, n_ic]."""
    S, T = p.shape[0], len(thr)
    H = np.zeros((S, n_ic, T))
    F = np.zeros((S, n_ic, T))
    for s in range(S):
        ge = p[s][:, None] >= thr[None] - 1e-6
        for t in range(T):
            H[s, :, t] = np.bincount(ic, weights=(ge[:, t] & ev), minlength=n_ic)
            F[s, :, t] = np.bincount(ic, weights=(ge[:, t] & ~ev), minlength=n_ic)
    E = np.tile(np.bincount(ic, weights=ev, minlength=n_ic), (S, 1))
    N = np.tile(np.bincount(ic, minlength=n_ic).astype(float), (S, 1))
    return H, F, E, N


def ic_weights(used, n_ic, block=13, nb=1000, seed=20261111):
    """Moving-block resample counts over the used initial-condition indices (in time order)."""
    rng = np.random.default_rng(seed)
    m = len(used)
    W = np.zeros((nb, n_ic))
    nblk = int(np.ceil(m / block))
    for b in range(nb):
        idx = (rng.integers(0, m - block + 1, nblk)[:, None] + np.arange(block)).ravel()[:m]
        np.add.at(W[b], used[idx], 1.0)
    return W


def part_crw(rows):
    names = {"full": f"rev_ensbaa_{CF.FULL}.npz", "det": f"rev_ptbaa_{CF.DET}.npz",
             "ar_persist": "rev_arbaa_dampedpersist_S84.npz", "lim": "rev_limbaa_S84.npz"}
    res, n_ic = matched_by_ic(names)
    thr = A.load("SCS", A.IT, "full")["thr"]
    for L in A.LEADS:
        for e in ("al1_week", "coraltemp"):
            r = res[L][e]
            used = np.unique(r["ic"])
            W = ic_weights(used, n_ic)
            say(f"  CRW {e} {L} d: {len(r['ev'])} samples, {int(r['ev'].sum())} events, {len(used)} outlook weeks")
            curves = {}
            for n in [*names, "crw"]:
                p = r["crw"][None] if n == "crw" else r[n]
                H, F, E, N = counts_by_ic(p, r["ev"], r["ic"], n_ic, thr)
                pt = rev_curves(H.sum(1)[None], F.sum(1)[None], E.sum(1)[None], N.sum(1)[None])[0]
                bt = rev_curves(np.einsum("bi,sit->bst", W, H), np.einsum("bi,sit->bst", W, F),
                                np.einsum("bi,si->bs", W, E), np.einsum("bi,si->bs", W, N))
                curves[n] = (pt, bt)
            summarise(curves, [*names][1:] + ["crw"], "crw", e, L, rows)


def main():
    rows = []
    say("# Moving-block bootstrap intervals of the relative economic value\n")
    part_all(rows)
    part_crw(rows)
    df = pd.DataFrame(rows)
    df.to_csv(A.OUT / "rev_boot.csv", index=False)
    f = lambda x, lo, hi: f"{x:.3f} [{lo:.3f}, {hi:.3f}]"
    say("\n| part | event | lead | model | max REV [95 %] | REV at 0.05 [95 %] | full - model, max | full - model, 0.05 |"
        " share of cost/loss full sig. better / worse |\n|---|---|---|---|---|---|---|---|---|")
    for _, x in df.iterrows():
        d = "" if x.model == "full" else (f"{f(x.dmax, x.dmax_lo, x.dmax_hi)} | {f(x.d05, x.d05_lo, x.d05_hi)} | "
                                          f"{x.share_sig_better:.2f} / {x.share_sig_worse:.2f}")
        say(f"| {x.part} | {x.event} | {x.lead} | {x.model} | {f(x.max_rev, x.max_lo, x.max_hi)} | "
            f"{f(x.rev05, x.rev05_lo, x.rev05_hi)} | {d} |")
    (A.OUT / "rev_boot.md").write_text("\n".join(LOG) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
