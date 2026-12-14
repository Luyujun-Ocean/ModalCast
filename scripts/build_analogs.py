#!/usr/bin/env python3
"""Analog table of module A (analog retrieval), built with the rule checked in G0-A (scripts/g0_analog.py).

For every sample start s (first forecast day; issue day t = s - 1) the K_MAX analog samples of the
training archive, nearest first:
  key       per reef cell the mean anomaly over the last 7, 30, 90 and 365 days, standardised and
            projected on the first 10 principal components of the library keys (g0_analog.keys / Pc)
  library   training issue days whose 84 forecast days lie in the training years (g0_common.issue_days)
            within +-30 calendar days of the query
  overlap   a library day u is skipped when the days its residual depends on, u-364 .. u+84, overlap the
            query's target days t+1 .. t+84 (no future information for any query, training ones included)
  analogs   the nearest library day of each library year, then the K_MAX nearest of these
Validation and test queries see only training years, whose targets end before their issue day.
Writes data/processed/<region>_analogs.npz: starts [T, K_MAX] int32 (analog sample starts, -1 where no
key exists), dist [T, K_MAX] float32 (key-space distance).

  python scripts/build_analogs.py            # all regions
"""

from __future__ import annotations

import sys

import numpy as np

from g0_analog import N_PC, WIN_DOY, Pc, keys
from g0_common import BG, REGIONS, ROOT, S, TRAIN_YEARS, issue_days, load

K_MAX = 16


def build(region):
    D = load(region)
    T = len(D["dates"])
    doy, yr = D["dates"].dayofyear.values, D["dates"].year.values
    lib = issue_days(D["dates"], TRAIN_YEARS)
    k_lib = keys(D, lib)
    pc = Pc(k_lib)
    z_lib = pc(k_lib)
    starts = np.full((T, K_MAX), -1, np.int32)
    dist = np.full((T, K_MAX), np.nan, np.float32)
    queries = np.arange(BG - 1, T - 1)                         # issue days with a 365-day key
    z_q = pc(keys(D, queries))
    short = 0
    for t, zq in zip(queries, z_q):
        dd = np.abs(doy[lib] - doy[t]); dd = np.minimum(dd, 365 - dd)
        ok = (dd <= WIN_DOY) & ((lib < t - S + 1) | (lib > t + S + BG - 1))
        cand = lib[ok]
        d2 = ((z_lib[ok] - zq) ** 2).sum(1)
        order = np.argsort(d2)
        first = np.sort(np.unique(yr[cand[order]], return_index=True)[1])     # best day of each library year
        best = order[first][:K_MAX]
        short += len(best) < K_MAX
        starts[t + 1, :len(best)] = cand[best] + 1
        dist[t + 1, :len(best)] = np.sqrt(d2[best])
    out = ROOT / "data" / "processed" / f"{region}_analogs.npz"
    np.savez(out, starts=starts, dist=dist, k_max=K_MAX, n_pc=N_PC, win_doy=WIN_DOY)
    print(f"{region}: {len(queries)} queries, {short} with fewer than {K_MAX} analogs -> {out.name}", flush=True)


if __name__ == "__main__":
    for r in sys.argv[1:] or REGIONS:
        build(r)
