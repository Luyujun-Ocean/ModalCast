"""Unit tests for variance-normalized interpolation, matched residuals, and basin EOF forcing."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from coral.models.baselines import DLinear
from coral.models.ours import ModalDecoder, ModalHead
from coral.models.review_revision import BasinNoise, DeepAR, MatchedResidual, interpolation_sd


def test_interpolation_sd_restores_unit_marginal_variance() -> None:
    torch.manual_seed(0)
    hc, wc, scale = 4, 5, 4
    h, w = 14, 18
    sd = interpolation_sd(hc, wc, scale, h, w)
    assert sd.shape == (h, w)
    assert float(sd.min()) > 0.5 and float(sd.max()) <= 1.0 + 1e-6

    # Empirical variance across independent coarse Gaussian draws must be ~1 everywhere after normalization.
    coarse = torch.randn(4096, 1, hc, wc)
    up = F.interpolate(coarse, size=(hc * scale, wc * scale), mode="bilinear", align_corners=False)[:, 0, :h, :w]
    normalized = up / sd.unsqueeze(0)
    emp_var = normalized.var(dim=0, unbiased=False)
    assert torch.allclose(emp_var, torch.ones_like(emp_var), atol=0.08)


def test_matched_residual_matches_modal_head_parameter_budget() -> None:
    dim, horizon, modes = 64, 84, 16
    modal = ModalHead(dim, horizon, n_modes=modes)
    modal_params = sum(p.numel() for p in modal.parameters())
    for kind in ("mlp", "linear"):
        matched = MatchedResidual(dim, horizon, modes, kind)
        matched_params = sum(p.numel() for p in matched.parameters())
        assert matched_params == modal_params
        h = torch.randn(2, 10, dim)
        out = matched(h)
        assert out.shape == (2, horizon, 10)
        assert torch.allclose(out, torch.zeros_like(out))


def test_variance_normalized_decoder_and_basin_eof_noise() -> None:
    torch.manual_seed(1)
    h, w, seq_len, pred_len = 12, 16, 84, 28
    mask = np.ones((h, w), dtype=bool)
    mask[:2, :3] = False
    ocean_idx = np.flatnonzero(mask.ravel())
    n = len(ocean_idx)
    lat = np.linspace(-20.0, -9.0, h)
    lon = np.linspace(145.0, 160.0, w)

    base = DLinear(seq_len=seq_len, pred_len=pred_len)
    model = ModalDecoder(base, seq_len, pred_len, h, w, ocean_idx, lat, lon, variance_norm=True).eval()
    assert model.noise.variance_norm is True
    assert hasattr(model.noise, "interp_sd")

    x = torch.randn(2, seq_len, n)
    with torch.no_grad():
        m = model(x, n_members=4, generator=torch.Generator().manual_seed(7))
    assert m.shape == (2, 4, pred_len, n)
    assert float(m.std(dim=1).mean()) > 0.0

    # Augment local forcing with 5 orthonormal basin EOF modes
    q, _ = np.linalg.qr(np.random.default_rng(0).standard_normal((n, 5)))
    model.noise = BasinNoise(model.noise, q.astype(np.float32), dim=64).eval()
    with torch.no_grad():
        m_eof = model(x, n_members=4, generator=torch.Generator().manual_seed(7))
    assert m_eof.shape == (2, 4, pred_len, n)
    assert not torch.allclose(m_eof, m)


def test_deepar_baseline_shapes() -> None:
    torch.manual_seed(2)
    net = DeepAR(seq_len=28, pred_len=14, hidden=16).eval()
    x = torch.randn(2, 28, 5)
    with torch.no_grad():
        point = net(x)
        ens = net(x, n_members=3, generator=torch.Generator().manual_seed(3))
    assert point.shape == (2, 14, 5)
    assert ens.shape == (2, 3, 14, 5)
