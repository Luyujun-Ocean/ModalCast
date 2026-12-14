"""Checks of the cross-backbone Stochastic Modal Decoder (coral/models/ours.py: ModalDecoder).

  python tests/test_modal_decoder.py

1. At initialisation the modal residual is zero, so without members the wrapped model reproduces the
   backbone forecast exactly (training starts from the backbone).
2. With members the output has shape [B, M, S, N], members differ, and the same generator seed gives the
   same members.
3. The forcing is state-dependent: two different input windows give different member spreads.
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coral.models.baselines import DLinear, ITransformer  # noqa: E402
from coral.models.ours import ModalDecoder, ModalNoise, TokenNoiseITransformer  # noqa: E402


def main():
    torch.manual_seed(0)
    H, W, L, S, B, M = 12, 16, 84, 28, 2, 4
    mask = np.ones((H, W), bool)
    mask[:3, :4] = False                                   # some land
    ocean_idx = np.flatnonzero(mask.ravel())
    N = len(ocean_idx)
    lat, lon = np.linspace(-20, -9, H), np.linspace(145, 160, W)
    base = DLinear(seq_len=L, pred_len=S)
    model = ModalDecoder(base, L, S, H, W, ocean_idx, lat, lon).eval()
    x = torch.randn(B, L, N)

    with torch.no_grad():
        y0, yb = model(x), base(x)
    assert y0.shape == (B, S, N), y0.shape
    assert torch.allclose(y0, yb, atol=1e-6), "zero-initialised decoder must reproduce the backbone"

    with torch.no_grad():
        g1, g2 = torch.Generator().manual_seed(1), torch.Generator().manual_seed(1)
        m1, m2 = model(x, n_members=M, generator=g1), model(x, n_members=M, generator=g2)
    assert m1.shape == (B, M, S, N), m1.shape
    assert torch.allclose(m1, m2), "same generator seed must give the same members"
    assert m1.std(1).mean() > 0, "members must differ"

    with torch.no_grad():
        x2 = x * 3 + 1
        s1 = model(x, n_members=M, generator=torch.Generator().manual_seed(2)).std(1).mean()
        s2 = model(x2, n_members=M, generator=torch.Generator().manual_seed(2)).std(1).mean()
    assert not torch.isclose(s1, s2), "spread must depend on the input state"

    # ablation switches: independent Gaussian draws (with and without the modal residual)
    for kw in (dict(noise="gauss"), dict(noise="gauss", residual=False)):
        abl = ModalDecoder(base, L, S, H, W, ocean_idx, lat, lon, **kw).eval()
        with torch.no_grad():
            assert torch.allclose(abl(x), yb, atol=1e-6), f"{kw}: must start from the backbone"
            m = abl(x, n_members=M, generator=torch.Generator().manual_seed(3))
        assert m.shape == (B, M, S, N) and m.std(1).mean() > 0, kw
        assert hasattr(abl, "head") == kw.get("residual", True), kw
        assert not any(isinstance(c, ModalNoise) for c in abl.modules()), f"{kw}: no modal forcing"

    # route B: members generated inside the iTransformer encoder (stochastic token attention)
    for noise in ("none", "modal"):
        it = TokenNoiseITransformer(L, S, d_model=32, d_ff=32, heads=4, layers=2)
        sta = ModalDecoder(it, L, S, H, W, ocean_idx, lat, lon, noise=noise).eval()
        ref = ITransformer(L, S, d_model=32, d_ff=32, heads=4, layers=2).eval()
        ref.load_state_dict({k: v for k, v in it.state_dict().items() if not k.startswith("sigma.")})
        with torch.no_grad():
            assert torch.allclose(sta(x), ref(x), atol=1e-5), f"{noise}: no members = plain iTransformer"
            g1, g2 = torch.Generator().manual_seed(4), torch.Generator().manual_seed(4)
            m1, m2 = sta(x, n_members=M, generator=g1), sta(x, n_members=M, generator=g2)
        assert m1.shape == (B, M, S, N) and torch.allclose(m1, m2), noise
        assert m1.std(1).mean() > 0, f"{noise}: members must differ"
    print("ModalDecoder checks passed")


if __name__ == "__main__":
    main()
