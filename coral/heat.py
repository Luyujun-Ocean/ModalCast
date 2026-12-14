"""Coral Reef Watch style thermal-stress quantities computed from daily SST.

Follows the CRW v3.1 definitions (Skirving et al., 2020, Remote Sensing 12, 3856):
  MMM      maximum of the 12 monthly-mean climatologies, each obtained by regressing
           the 1985-2012 monthly means on year and evaluating at 1988.2857;
  HotSpot  max(SST - MMM, 0);
  DHW      sum of HotSpot values >= 1 degC over the trailing 84 days, divided by 7
           (degC-weeks).
CRW computes these from night-time CoralTemp; here the input is daily-mean OISST,
so values are "CRW-style" rather than the operational product.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CRW_CLIM_YEARS = (1985, 2012)
CRW_CENTER_YEAR = 1988.2857
DHW_WINDOW = 84


def monthly_mean_climatology(sst: np.ndarray, dates: pd.DatetimeIndex) -> np.ndarray:
    """Return [12, H, W] CRW monthly-mean climatology from the 1985-2012 monthly means."""
    years = np.arange(CRW_CLIM_YEARS[0], CRW_CLIM_YEARS[1] + 1)
    out = np.empty((12,) + sst.shape[1:], dtype=np.float64)
    for m in range(1, 13):
        means = np.stack([
            sst[(dates.year == y) & (dates.month == m)].mean(axis=0) for y in years
        ])  # [n_years, H, W]
        x = years - years.mean()
        slope = (x[:, None, None] * (means - means.mean(axis=0))).sum(axis=0) / (x ** 2).sum()
        out[m - 1] = means.mean(axis=0) + slope * (CRW_CENTER_YEAR - years.mean())
    return out.astype(np.float32)


def mmm(sst: np.ndarray, dates: pd.DatetimeIndex) -> np.ndarray:
    return monthly_mean_climatology(sst, dates).max(axis=0)


def hotspot(sst: np.ndarray, mmm_: np.ndarray) -> np.ndarray:
    return np.maximum(sst - mmm_, 0.0)


def dhw(hs: np.ndarray, window: int = DHW_WINDOW) -> np.ndarray:
    """Degree Heating Weeks along axis 0. The first window-1 steps use a partial window."""
    hs = np.where(hs >= 1.0, hs, 0.0)
    c = np.cumsum(hs, axis=0, dtype=np.float64)
    c[window:] = c[window:] - c[:-window]
    return (c / 7.0).astype(np.float32)


def alert_level(hs: np.ndarray, dhw_: np.ndarray) -> np.ndarray:
    """CRW Bleaching Alert Area levels: 0 no stress, 1 watch, 2 warning, 3 alert-1, 4 alert-2 (>= 8)."""
    lvl = np.zeros(hs.shape, dtype=np.int8)
    lvl[hs > 0] = 1
    lvl[(hs >= 1) & (dhw_ > 0)] = 2
    lvl[(hs >= 1) & (dhw_ >= 4)] = 3
    lvl[(hs >= 1) & (dhw_ >= 8)] = 4
    return lvl
