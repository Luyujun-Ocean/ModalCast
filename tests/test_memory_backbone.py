#!/usr/bin/env python3
"""Checks of the Lagged Teleconnection Pathway (M2) and its controls; run on the server before the revision:

  python tests/test_memory_backbone.py

1. zero initialisation: CRformer + M2 gives exactly the CRformer forecast at initialisation, and
   DLinear wrapped by TeleWrap gives exactly the DLinear forecast;
2. causality: the lagged inputs of an issue day do not change when every index value after the issue
   day is overwritten, and block 0 equals the mean of the last 30 observed days;
3. the hat functions of the lead axis sum to one at every lead;
4. --lag_concat and --telelag_free build, run and produce forecasts of the right shape.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from coral.data import LAG_BLOCK, LAG_INDICES, N_LAGS, RegionData  # noqa: E402
from coral.models.baselines import DLinear  # noqa: E402
from coral.models.ours import LaggedTeleconnection, ReefFormer, TeleWrap  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def crformer(d, **kw):
    torch.manual_seed(0)
    return ReefFormer(seq_len=84, pred_len=84, H=d.H, W=d.W, ocean_idx=d.ocean_idx, lat=d.lat, lon=d.lon,
                      n_drivers=len(d.driver_names), n_bands=4, head="modal", stochastic=True, **kw).to(DEV).eval()


def inputs(d, starts, lagged=True):
    x, _ = d.batch(starts)
    kw = dict(drivers=d.batch_drivers(starts), bands=d.batch_bands(starts))
    if lagged:
        kw["lagged"] = d.batch_lagged(starts)
    return x, kw


def main():
    d = RegionData("FAKE", 84, 84, device=DEV)
    starts = d.splits["val"].starts[:3]

    # 1. zero initialisation
    with torch.no_grad():
        x, kw = inputs(d, starts)
        base, tele = crformer(d), crformer(d, use_telelag=True)
        missing = tele.load_state_dict(base.state_dict(), strict=False)
        assert all(k.startswith("tele.") for k in missing.missing_keys), missing
        y0 = base(x, **{k: v for k, v in kw.items() if k != "lagged"})
        y1 = tele(x, **kw)
        assert torch.equal(y0, y1), float((y0 - y1).abs().max())
        torch.manual_seed(1)
        dl = DLinear(84, 84).to(DEV).eval()
        tw = TeleWrap(dl, 84, d.ocean_idx, d.lat, d.lon, len(LAG_INDICES), N_LAGS).to(DEV).eval()
        assert torch.equal(dl(x), tw(x, lagged=kw["lagged"]))
    print("zero initialisation ok")

    # 2. causality of the lagged inputs
    lag1 = d.batch_lagged(starts)
    assert lag1.shape == (len(starts), N_LAGS, len(LAG_INDICES))
    t = int(starts[0]) - 1
    col = d.driver_names.index(LAG_INDICES[0])
    ref = d.drivers[t - LAG_BLOCK + 1:t + 1, col].double().mean()
    assert abs(float(lag1[0, 0, 0]) - float(ref)) < 1e-5, (float(lag1[0, 0, 0]), float(ref))
    saved = d.drivers.clone()
    s0 = int(starts[0])                                     # first forecast day of the first sample
    d.drivers[s0:] = torch.randn_like(d.drivers[s0:]) * 10
    d._cl = None
    lag2 = d.batch_lagged(starts[:1])
    assert torch.equal(lag1[:1], lag2), "lagged inputs use data after the issue day"
    d.drivers, d._cl = saved, None
    print("causality ok")

    # 3. hats
    m = LaggedTeleconnection(64, len(LAG_INDICES), N_LAGS, 84)
    assert torch.allclose(m.hats.sum(0), torch.ones(84)), m.hats.sum(0)
    print("hat functions ok")

    # 4. controls and ablation run
    with torch.no_grad():
        x, kw = inputs(d, starts)
        for opts in (dict(lag_concat=True), dict(use_telelag=True, telelag_free=True)):
            out = crformer(d, **opts)(x, **kw, n_members=2)
            assert out.shape == (len(starts), 2, 84, d.N) and torch.isfinite(out).all(), opts
    print("controls ok")
    print("ALL OK")


if __name__ == "__main__":
    main()
