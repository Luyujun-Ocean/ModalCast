"""Region data held on the GPU, with chronological windows and two normalisations.

norm="z"    per-cell z-score of raw SST (train mean/std), the PiFormer setting;
norm="anom" SST minus the harmonic daily climatology, divided by the per-cell
            training anomaly std (climatology-anchored setting).
Models see only ocean cells, as tokens [B, L, N_ocean]; `ocean_idx` maps tokens back
onto the H x W grid for grid models and maps.
"""

from __future__ import annotations

import sys
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from regions import TEST_YEARS, TRAIN_YEARS, VAL_YEARS  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
DHW_WINDOW = 84
BG_WINDOW = 365  # trailing window that estimates the slowly varying (warming) background
BAND_WINDOWS = (30, 90, 365)  # causal trailing means that split the anomaly into bands
LAG_INDICES = ("NINO34", "DMI", "NTA", "ATL3")   # interannual drivers of the teleconnection pathway
N_LAGS, LAG_BLOCK = 13, 30                       # lags 0..12 months as 30-day block means


def harmonic_design(dates: pd.DatetimeIndex, n_coef: int) -> np.ndarray:
    phase = 2 * np.pi * (dates.dayofyear.values - 1) / 365.25
    cols = [np.ones_like(phase)]
    for k in range(1, (n_coef - 1) // 2 + 1):
        cols += [np.cos(k * phase), np.sin(k * phase)]
    return np.stack(cols, axis=1)


@dataclass
class Split:
    starts: torch.Tensor  # index of the first forecast day (t0 + 1) for each sample


class RegionData:
    def __init__(self, region: str, seq_len: int, pred_len: int, norm: str = "anom",
                 device: str = "cuda", test_stride: int = 7, val_stride: int = 1,
                 drop_drivers: tuple = (), train_end: int | None = None):
        processed = Path(os.environ.get("MODALCAST_DATA_DIR", str(PROCESSED)))
        z = np.load(processed / f"{region}_025.npz")
        self.region = region
        self.seq_len, self.pred_len, self.norm = seq_len, pred_len, norm
        self.device = device
        self.dates = pd.DatetimeIndex(z["dates"])
        self.ocean = z["ocean"]
        self.H, self.W = self.ocean.shape
        self.lat, self.lon = z["lat"], z["lon"]
        self.ocean_idx = np.flatnonzero(self.ocean.ravel())
        self.N = len(self.ocean_idx)

        t = lambda a: torch.as_tensor(np.ascontiguousarray(a), device=device)
        # The machine has ~8 GB of RAM, so the large [T, N] arrays are built on the
        # device: only the raw grid and one ocean-cell copy ever sit in host memory.
        T = len(self.dates)
        sst = t(z["sst"].reshape(T, -1)[:, self.ocean_idx].astype(np.float32, copy=False))
        coef = t(z["clim_coef"].reshape(z["clim_coef"].shape[0], -1)[:, self.ocean_idx]).double()
        design = t(harmonic_design(self.dates, coef.shape[0]))  # float64, as in preprocessing
        clim = torch.empty_like(sst)
        for j in range(0, self.N, 2048):
            clim[:, j:j + 2048] = (design @ coef[:, j:j + 2048]).float()
        del coef, design
        self.mmm = z["mmm"].ravel()[self.ocean_idx].astype(np.float32)

        yr = self.dates.year
        train = (yr >= TRAIN_YEARS[0]) & (yr <= TRAIN_YEARS[1])
        tr = torch.as_tensor(train, device=device)
        if norm == "z":
            center = sst[tr].mean(0)
            scale = sst[tr].std(0, correction=0)
        elif norm == "anom":
            center = clim
            scale = (sst[tr] - clim[tr]).std(0, correction=0)
        else:
            raise ValueError(norm)
        self.scale_np = scale.cpu().numpy()

        # Climate-mode indices (driver tokens), standardised with training statistics.
        ipath = processed / "climate_indices.csv"
        self.driver_names: list[str] = []
        self.drivers = None
        if ipath.exists():
            ci = pd.read_csv(ipath, index_col=0, parse_dates=True).reindex(self.dates)
            ci = ci.drop(columns=["IOD_W", "IOD_E", *drop_drivers], errors="ignore")  # DMI carries the dipole
            if not ci.isna().any().any():
                v = ci.values.astype(np.float32)
                v = (v - v[train].mean(0)) / v[train].std(0)
                self.driver_names = list(ci.columns)
                self.drivers = t(v)                     # [T, K]
        self.x = (sst - center) / scale              # [T, N] normalised
        self.sst = sst                               # [T, N] degC
        self.clim = clim
        self.center = center                         # [T, N] for "anom", [N] for "z"
        self.scale = scale
        self.mmm_t = t(self.mmm)
        # module A: analog samples of every sample start (scripts/build_analogs.py), if built
        apath = processed / f"{region}_analogs.npz"
        self.analog_tab = t(np.load(apath)["starts"].astype(np.int64)) if apath.exists() else None

        # A sample is identified by s = index of its first forecast day.
        # Inputs: [s - seq_len, s); targets: [s, s + pred_len). A sample belongs to a
        # split when its whole target window lies inside that split's years.
        # the 365-day trailing mean must exist on the first day of the look-back window
        earliest = max(seq_len + BG_WINDOW, DHW_WINDOW)
        s_all = np.arange(earliest, len(self.dates) - pred_len + 1)
        first, last = yr[s_all], yr[s_all + pred_len - 1]

        def pick(years, stride):
            m = (first >= years[0]) & (last <= years[1])
            return torch.as_tensor(s_all[m][::stride], device=device)

        # train_end (robustness runs) extends only the training samples; every statistic above
        # (scaling, climatology, MMM, index standardisation) stays on TRAIN_YEARS
        self.splits = {
            "train": Split(pick((TRAIN_YEARS[0], train_end or TRAIN_YEARS[1]), 1)),
            "val": Split(pick(VAL_YEARS, val_stride)),   # daily: steadier early stopping
            "test": Split(pick(TEST_YEARS, test_stride)),
        }

    # ------------------------------------------------------------------ batching
    def batch(self, starts: torch.Tensor):
        """Return x [B, L, N], y [B, S, N] in normalised units."""
        L, S = self.seq_len, self.pred_len
        xi = starts[:, None] + torch.arange(-L, 0, device=self.device)
        yi = starts[:, None] + torch.arange(0, S, device=self.device)
        return self.x[xi], self.x[yi]

    def margin_at(self, starts: torch.Tensor, length: int | None = None) -> torch.Tensor:
        """Known-future distance to the bleaching threshold along the horizon, [B, S, N]:
        (clim(t) - MMM) in units of the cell's anomaly std. Uses only the climatology
        and MMM, both fixed from the training years."""
        S = self.pred_len if length is None else length
        yi = starts[:, None] + torch.arange(0, S, device=self.device)
        return (self.clim[yi] - self.mmm_t) / self.scale

    def batch_bands(self, starts: torch.Tensor) -> torch.Tensor:
        """Causal multi-band decomposition of the look-back window, [B, 4, L, N]:
        background = m365, interannual = m90 - m365, subseasonal = m30 - m90,
        high-frequency = x - m30, where m_w(t) is the mean of x over [t - w + 1, t].
        The bands sum exactly to x and use no data after day t."""
        if not hasattr(self, "_cx"):  # cumulative sum with a leading zero row, float64
            self._cx = torch.cat([self.x.new_zeros(1, self.N, dtype=torch.float64),
                                  torch.cumsum(self.x.double(), 0)])
        t = starts[:, None] + torch.arange(-self.seq_len, 0, device=self.device)  # [B, L]
        m = [((self._cx[t + 1] - self._cx[t + 1 - w]) / w).float() for w in BAND_WINDOWS]
        x = self.x[t]
        return torch.stack([m[2], m[1] - m[2], m[0] - m[1], x - m[0]], dim=1)

    def background(self, starts: torch.Tensor) -> torch.Tensor:
        """Mean normalised anomaly over the BG_WINDOW days before the issue date, [B, 1, N].
        Only meaningful for norm="anom"; uses no information after the issue date."""
        xi = starts[:, None] + torch.arange(-BG_WINDOW, 0, device=self.device)
        return self.x[xi].mean(1, keepdim=True)

    def damped_persistence(self, max_lead: int) -> torch.Tensor:
        """Per-cell, per-lead regression of the departure from the background, fitted on
        training issue dates: rho[h, n] = <dep(t) dep_h(t)> / <dep(t)^2>, where
        dep(t) = x(t) - bg(t) and dep_h(t) = x(t + h) - bg(t). Returns [max_lead, N]."""
        yr = self.dates.year
        T = len(self.dates)
        issue = np.flatnonzero((yr >= TRAIN_YEARS[0]) & (yr <= TRAIN_YEARS[1]))
        issue = issue[(issue >= BG_WINDOW) & (issue + max_lead < T)]
        issue = issue[yr[issue + max_lead] <= TRAIN_YEARS[1]]
        c = torch.cumsum(self.x.double(), 0)
        idx = torch.as_tensor(issue, device=self.device)
        bg = ((c[idx] - c[idx - BG_WINDOW]) / BG_WINDOW).float()   # mean of x[t-364 .. t]
        dep = self.x[idx] - bg
        del c
        den = (dep ** 2).sum(0)
        rho = torch.stack([((self.x[idx + h] - bg) * dep).sum(0) / den
                           for h in range(1, max_lead + 1)])
        return rho

    def dp_rho(self) -> torch.Tensor:
        """Damped-persistence coefficients for the model horizon, [pred_len, N] (cached)."""
        if getattr(self, "_dp_rho", None) is None or self._dp_rho.shape[0] != self.pred_len:
            self._dp_rho = self.damped_persistence(self.pred_len)
        return self._dp_rho

    def batch_drivers(self, starts: torch.Tensor) -> torch.Tensor:
        """Index inputs over the same look-back window, [B, L, K]."""
        xi = starts[:, None] + torch.arange(-self.seq_len, 0, device=self.device)
        return self.drivers[xi]

    def batch_lagged(self, starts: torch.Tensor) -> torch.Tensor:
        """Lagged interannual indices of the teleconnection pathway, [B, N_LAGS, len(LAG_INDICES)]:
        block j is the mean of the standardised index over days [t - 30(j+1) + 1, t - 30j], with
        t = starts - 1 the last observed day, so no data after the issue day are used."""
        if getattr(self, "_cl", None) is None:
            assert self.drivers is not None, "climate indices are required for the lagged inputs"
            cols = [self.driver_names.index(n) for n in LAG_INDICES]
            v = self.drivers[:, cols].double()
            self._cl = torch.cat([v.new_zeros(1, len(cols)), torch.cumsum(v, 0)])   # _cl[k] = sum v[:k]
        t = starts - 1
        hi = t[:, None] - LAG_BLOCK * torch.arange(N_LAGS, device=self.device) + 1   # sum over v[hi-30:hi]
        assert int(hi.min()) - LAG_BLOCK >= 0, "lag blocks reach before the start of the record"
        return ((self._cl[hi] - self._cl[hi - LAG_BLOCK]) / LAG_BLOCK).float()

    def analog_starts(self, starts: torch.Tensor, k: int) -> torch.Tensor:
        """Sample starts of the k nearest analog years of each sample, nearest first, [B, k]."""
        assert self.analog_tab is not None, f"run scripts/build_analogs.py {self.region} first"
        a = self.analog_tab[starts, :k]
        assert int(a.min()) >= 0, "a sample has fewer analogs than requested"
        return a

    def analog_residuals(self, a: torch.Tensor) -> torch.Tensor:
        """Damped-persistence errors of the analog samples a [B, K] along the horizon, [B, K, S, N]:
        x(u + l) - bg(u) - rho[l] dep(u) for analog start u, i.e. what really followed the analog state
        beyond its own damped persistence (the same bg / rho as run_model's dp path)."""
        B, K = a.shape
        u = a.reshape(-1)
        bg = self.background(u)                                       # [BK, 1, N]
        dep = self.x[u - 1].unsqueeze(1) - bg
        yi = u[:, None] + torch.arange(self.pred_len, device=self.device)
        r = self.x[yi] - bg - self.dp_rho()[None] * dep
        return r.view(B, K, self.pred_len, self.N)

    def analog_context(self, starts: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """Per-cell features of the analog tokens, [B, K, N, 3 + S // 7]: the analog's minus the current
        mean anomaly over the last 7, 30 and 84 days, and the analog's damped-persistence residual
        (analog_residuals) as weekly means."""
        if not hasattr(self, "_cx"):
            self._cx = torch.cat([self.x.new_zeros(1, self.N, dtype=torch.float64),
                                  torch.cumsum(self.x.double(), 0)])
        B, K = a.shape
        m = lambda s, w: ((self._cx[s] - self._cx[s - w]) / w).float()   # mean of x[s - w .. s - 1]
        mis = torch.stack([m(a, w) - m(starts, w).unsqueeze(1) for w in (7, 30, 84)], -1)   # [B, K, N, 3]
        r = self.analog_residuals(a)
        n_wk = self.pred_len // 7
        wk = r[:, :, :7 * n_wk].reshape(B, K, n_wk, 7, self.N).mean(3).permute(0, 1, 3, 2)  # [B, K, N, n_wk]
        return torch.cat([mis, wk], -1)

    def iterate(self, split: str, batch_size: int, shuffle: bool):
        s = self.splits[split].starts
        if shuffle:
            s = s[torch.randperm(len(s), device=self.device)]
        for i in range(0, len(s), batch_size):
            yield s[i:i + batch_size]

    # ------------------------------------------------------------------ physical units
    def to_degc(self, y: torch.Tensor, starts: torch.Tensor) -> torch.Tensor:
        """Normalised forecast [B, S, N] -> SST in degC."""
        if self.norm == "anom":
            yi = starts[:, None] + torch.arange(0, y.shape[1], device=self.device)
            return y * self.scale + self.center[yi]
        return y * self.scale + self.center

    def truth_degc(self, starts: torch.Tensor) -> torch.Tensor:
        yi = starts[:, None] + torch.arange(0, self.pred_len, device=self.device)
        return self.sst[yi]

    def clim_at(self, starts: torch.Tensor, offset: int = 0, length: int | None = None):
        length = self.pred_len if length is None else length
        yi = starts[:, None] + torch.arange(offset, offset + length, device=self.device)
        return self.clim[yi]

    def observed_history(self, starts: torch.Tensor, length: int) -> torch.Tensor:
        """Observed SST [B, length, N] immediately before the first forecast day."""
        yi = starts[:, None] + torch.arange(-length, 0, device=self.device)
        return self.sst[yi]

    def to_grid(self, v: np.ndarray) -> np.ndarray:
        """[..., N] -> [..., H, W] with NaN on land."""
        out = np.full(v.shape[:-1] + (self.H * self.W,), np.nan, dtype=np.float32)
        out[..., self.ocean_idx] = v
        return out.reshape(v.shape[:-1] + (self.H, self.W))
