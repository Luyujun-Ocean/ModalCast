"""Data-driven sea-area partition and partition diagnostics.

Sea areas are spatially contiguous groups of ocean cells whose training-period SST
anomalies co-vary: weekly-mean anomalies are standardised per cell, reduced by PCA,
and clustered with Ward linkage restricted to a 4-neighbour ocean-cell graph, so a
sea area never jumps across land. Only TRAIN_YEARS enter, so the partition carries no
information from validation or test years.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from sklearn.cluster import AgglomerativeClustering


def weekly_standardised_anomaly(anom: np.ndarray, dates: pd.DatetimeIndex) -> np.ndarray:
    """anom [T, N] -> [T_week, N], zero-mean unit-variance per cell."""
    w = pd.DataFrame(anom, index=dates).resample("7D").mean().values
    w = w - w.mean(0)
    return w / w.std(0)


def ocean_graph(ocean_idx: np.ndarray, H: int, W: int):
    pos = np.full(H * W, -1)
    pos[ocean_idx] = np.arange(len(ocean_idx))
    r, c = np.divmod(ocean_idx, W)
    rows, cols = [], []
    for dr, dc in ((0, 1), (1, 0)):
        rr, cc = r + dr, c + dc
        ok = (rr < H) & (cc < W)
        nb = pos[rr[ok] * W + cc[ok]]
        src = np.arange(len(ocean_idx))[ok][nb >= 0]
        rows += [src, nb[nb >= 0]]
        cols += [nb[nb >= 0], src]
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    return coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(ocean_idx),) * 2).tocsr()


def correlation_partition(z: np.ndarray, ocean_idx, H, W, n_areas: int, n_pc: int = 32,
                          seed: int = 0) -> np.ndarray:
    """z: weekly standardised anomalies [T_week, N]. Returns labels [N] in 0..n_areas-1."""
    u, s, vt = np.linalg.svd(z - z.mean(0), full_matrices=False)
    feats = (vt[:n_pc].T * s[:n_pc])                      # [N, n_pc]
    model = AgglomerativeClustering(n_clusters=n_areas, linkage="ward",
                                    connectivity=ocean_graph(np.asarray(ocean_idx), H, W))
    return model.fit_predict(feats)


def rectangular_partition(ocean_idx, W: int, ph: int, pw: int) -> np.ndarray:
    r, c = np.divmod(np.asarray(ocean_idx), W)
    pid = (r // ph) * (-(-W // pw)) + c // pw
    return np.unique(pid, return_inverse=True)[1]


def within_area_correlation(z: np.ndarray, labels: np.ndarray) -> float:
    """Mean pairwise Pearson correlation between cells sharing an area (cell-weighted)."""
    T = z.shape[0]
    total, pairs = 0.0, 0
    for k in np.unique(labels):
        idx = np.flatnonzero(labels == k)
        n = len(idx)
        if n < 2:
            continue
        s = z[:, idx].sum(1)
        total += (s @ s - (z[:, idx] ** 2).sum()) / T     # sum over ordered pairs i != j
        pairs += n * (n - 1)
    return total / pairs
