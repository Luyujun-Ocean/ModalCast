"""Run a fast, self-contained synthetic demonstration of ModalCast on CPU."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coral import DLinear, ModalDecoder, fair_crps, forecast_dhw, interpolation_sd  # noqa: E402


def main() -> None:
    torch.manual_seed(2026)
    rng = np.random.default_rng(2026)

    H, W = 12, 16
    L, S = 84, 84
    B, M = 2, 16

    mask = np.ones((H, W), dtype=bool)
    mask[:3, :4] = False  # synthetic land cells
    ocean_idx = np.flatnonzero(mask.ravel())
    N = len(ocean_idx)
    lat = np.linspace(-20.0, -9.0, H)
    lon = np.linspace(145.0, 160.0, W)

    base = DLinear(seq_len=L, pred_len=S)
    model = ModalDecoder(
        base,
        seq_len=L,
        pred_len=S,
        H=H,
        W=W,
        ocean_idx=ocean_idx,
        lat=lat,
        lon=lon,
        d_model=64,
        n_modes=16,
        noise_scale=4,
        variance_norm=True,
    ).eval()

    decoder_params = sum(p.numel() for n, p in model.named_parameters() if not n.startswith("base."))
    norm_field = interpolation_sd(model.noise.Hc, model.noise.Wc, model.noise.scale, H, W)

    # Synthetic SST anomalies near the coral bleaching threshold (MMM = 29.0 degC)
    mmm = torch.full((N,), 29.0)
    clim_hist = 29.4 + 0.4 * torch.tensor(rng.standard_normal((B, L, N)), dtype=torch.float32)
    x_anom = torch.tensor(rng.standard_normal((B, L, N)) * 0.6 + 0.4, dtype=torch.float32)

    with torch.no_grad():
        gen = torch.Generator().manual_seed(2026)
        members_anom = model(x_anom, n_members=M, generator=gen)  # [B, M, S, N]
        members_sst = 29.6 + members_anom
        mean_sst = members_sst.mean(dim=1)

        # Member-wise DHW decoding vs. mean-SST decoding
        dhw_members = torch.stack(
            [forecast_dhw(clim_hist, members_sst[:, m], mmm)[:, -1] for m in range(M)],
            dim=1,
        )  # [B, M, N]
        dhw_memberwise = dhw_members.mean(dim=1)
        dhw_from_mean = forecast_dhw(clim_hist, mean_sst, mmm)[:, -1]
        prob_alert1 = (dhw_members >= 4.0).float().mean(dim=1)

        # Synthetic target trajectory for CRPS illustration
        obs_sst = 29.6 + 0.7 * torch.tensor(rng.standard_normal((B, S, N)), dtype=torch.float32)
        dhw_obs = forecast_dhw(clim_hist, obs_sst, mmm)[:, -1]
        crps_val = float(fair_crps(dhw_members, dhw_obs).mean())

    assert members_anom.shape == (B, M, S, N)
    assert float(norm_field.min()) > 0.0 and float(norm_field.max()) <= 1.0 + 1e-6

    print(f"Stochastic Modal Decoder parameters: {decoder_params:,}")
    print(f"Ensemble output shape: {tuple(members_anom.shape)}")
    print(f"Interpolation L2-norm range: [{float(norm_field.min()):.4f}, {float(norm_field.max()):.4f}]")
    print(f"Mean-decoded 84-day DHW:       {float(dhw_from_mean.mean()):.3f} degC-weeks")
    print(f"Member-wise 84-day DHW:        {float(dhw_memberwise.mean()):.3f} degC-weeks")
    print(f"Mean Alert Level 1 P(DHW>=4):  {float(prob_alert1.mean()):.3f}")
    print(f"Synthetic 84-day DHW CRPS:     {crps_val:.3f} degC-weeks")


if __name__ == "__main__":
    main()
