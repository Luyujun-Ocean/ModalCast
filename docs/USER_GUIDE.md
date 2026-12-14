# User guide

## Inputs and shapes

The Stochastic Modal Decoder (`ModalDecoder`) wraps any deterministic gridded
SST backbone whose forward pass maps `[B, L, N_ocean]` to `[B, S, N_ocean]`:

- `x`: standardized daily SST anomaly window `[B, L, N_ocean]`;
- `H`, `W`: latitude and longitude grid dimensions of the regional box;
- `ocean_idx`: flattened indices of the `N_ocean` ocean grid cells inside the
  `H * W` grid;
- `lat`, `lon`: 1-D grid coordinates (degrees) used for site features;
- `variance_norm=True`: applies exact analytical L2-norm variance normalization
  (`interpolation_sd`) to bilinearly upsampled coarse-grid complex AR(1)
  forcing, eliminating ~1 cycle/degree checkerboard aliasing.

## Wrap a backbone and decode DHW member by member

```python
import torch
from coral import ITransformer, ModalDecoder, forecast_dhw

base = ITransformer(seq_len=84, pred_len=84)
model = ModalDecoder(
    base,
    seq_len=84,
    pred_len=84,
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

with torch.no_grad():
    # Generate M=16 spatiotemporally coherent SST anomaly trajectories
    gen = torch.Generator().manual_seed(2026)
    members_anom = model(x_anom, n_members=16, generator=gen)  # [B, 16, 84, N]
```

After restoring training-period climatology (`members_sst = members_anom * std + clim`),
decode Degree Heating Weeks on every ensemble member **before** averaging:

```python
dhw_members = torch.stack(
    [forecast_dhw(hist_sst, members_sst[:, m], mmm) for m in range(16)],
    dim=1,
)  # [B, 16, 84, N]

expected_dhw = dhw_members.mean(dim=1)
prob_alert1 = (dhw_members >= 4.0).float().mean(dim=1)
prob_alert2 = (dhw_members >= 8.0).float().mean(dim=1)
```

## Optional basin-scale EOF forcing

To extend spatial coherence beyond mesoscale (~250 km) correlation lengths and
improve regional alert-area calibration, wrap `model.noise` with `BasinNoise`
using orthonormal training-period SST EOFs (`[N_ocean, rank]`, e.g., `rank=5`
or `rank=10`):

```python
from coral import BasinNoise

model.noise = BasinNoise(model.noise, eof_basis, dim=64)
```

## Common errors

- Do not average SST ensemble members before applying the `>= 1 degC` HotSpot
  threshold; averaging before thresholding systematically erases sub-threshold
  warm-tail heat stress.
- Fit all climatologies, anomaly scalings, persistence coefficients, and EOF
  bases strictly on training years (`1982--2012`).
- Pass an explicit `torch.Generator` when reproducible ensemble sampling is
  required.
