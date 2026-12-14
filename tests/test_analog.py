"""Checks of module A (analog retrieval: coral/models/ours.py AnalogNoise / AnalogAttention / AnalogDecoder,
coral/data.py analog_*, scripts/build_analogs.py).

  python tests/test_analog.py            # model checks on CPU + table checks of every built region

1. AnalogNoise at initialisation: the member mean equals the forecast (gamma = 0) and the member spread
   equals the analogs' spread corrected for the member count.
2. AnalogDecoder: without members it reproduces the backbone; with members it returns [B, M, S, N].
3. Zero-initialised analog tokens: CRformer with --analog_tokens reproduces the same CRformer without them.
4. Analog tables: every train / val / test sample has 16 analogs from training issue days whose days used
   (background window and future, u-365 .. u+83 in sample-start units) do not overlap the sample's target
   days, at most one analog per year, and validation / test samples only see analogs whose targets end
   before their first forecast day.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from coral.models.baselines import DLinear  # noqa: E402
from coral.models.ours import AnalogDecoder, AnalogNoise, ReefFormer  # noqa: E402
from regions import TEST_YEARS, TRAIN_YEARS, VAL_YEARS  # noqa: E402


def check_models():
    torch.manual_seed(0)
    H, W, L, S, B, M = 12, 16, 84, 28, 2, 6
    mask = np.ones((H, W), bool)
    mask[:3, :4] = False
    ocean_idx = np.flatnonzero(mask.ravel())
    N = len(ocean_idx)
    lat, lon = np.linspace(-20, -9, H), np.linspace(145, 160, W)
    x, r = torch.randn(B, L, N), torch.randn(B, M, S, N)

    noise = AnalogNoise(S)
    with torch.no_grad():
        p = noise(r)
    assert torch.allclose(p.mean(1), torch.zeros(B, S, N), atol=1e-5), "gamma = 0: members centred on the forecast"
    assert torch.allclose(p.std(1), r.std(1) * np.sqrt(M / (M - 1)), atol=1e-4), "alpha = 1 spread"

    base = DLinear(seq_len=L, pred_len=S)
    dec = AnalogDecoder(base, S).eval()
    with torch.no_grad():
        assert torch.allclose(dec(x), base(x)), "AnalogDecoder without members = backbone"
        m = dec(x, n_members=M, analogs=r)
    assert m.shape == (B, M, S, N), m.shape

    kw = dict(seq_len=L, pred_len=S, H=H, W=W, ocean_idx=ocean_idx, lat=lat, lon=lon, head="modal",
              stochastic=True, noise="analog", scales=((2, 2), (4, 4)))
    ref = ReefFormer(**kw).eval()
    tok = ReefFormer(**kw, analog_tokens=True).eval()
    missing, unexpected = tok.load_state_dict(ref.state_dict(), strict=False)
    assert not unexpected and all(k.startswith("analog_attn.") for k in missing), (missing, unexpected)
    ctx = torch.randn(B, 16, N, 3 + S // 7)
    with torch.no_grad():
        y0 = ref(x, n_members=M, analogs=r)
        y1 = tok(x, n_members=M, analogs=r, analog_ctx=ctx)
    assert y1.shape == (B, M, S, N)
    assert torch.allclose(y0, y1, atol=1e-5), "zero-initialised analog tokens must not change the forecast"
    print("model checks passed")


def check_tables(S=84, L=84, BG=365, K=16):
    found = False
    for region in ("SCS", "CT", "GBR", "CAR"):
        path = ROOT / "data" / "processed" / f"{region}_analogs.npz"
        if not path.exists():
            continue
        found = True
        tab = np.load(path)["starts"]
        dates = pd.DatetimeIndex(np.load(ROOT / "data" / "processed" / f"{region}_025.npz")["dates"])
        yr = dates.year.values
        s_all = np.arange(max(L + BG, 84), len(dates) - S + 1)
        first, last = yr[s_all], yr[s_all + S - 1]
        for name, years in (("train", TRAIN_YEARS), ("val", VAL_YEARS), ("test", TEST_YEARS)):
            s = s_all[(first >= years[0]) & (last <= years[1])]
            a = tab[s, :K]
            assert (a >= 0).all(), f"{region} {name}: missing analogs"
            assert (yr[a] >= TRAIN_YEARS[0]).all() and (yr[a + S - 1] <= TRAIN_YEARS[1]).all(), \
                f"{region} {name}: analog targets outside the training years"
            overlap = (a - BG <= s[:, None] + S - 1) & (a + S - 1 >= s[:, None])
            assert not overlap.any(), f"{region} {name}: analog days overlap the target days"
            ay = yr[a - 1]                                         # issue year of the analog
            assert all(len(set(row)) == K for row in ay), f"{region} {name}: two analogs from one year"
            if name != "train":
                assert (a + S - 1 < s[:, None]).all(), f"{region} {name}: analog future after the issue day"
        print(f"{region}: analog table checks passed")
    if not found:
        print("no analog tables found (run scripts/build_analogs.py)")


if __name__ == "__main__":
    check_models()
    check_tables()
