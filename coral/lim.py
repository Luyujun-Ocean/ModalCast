"""Stochastic linear inverse model (LIM) on departures from the warming background.

The state is the departure of the normalised anomaly from its trailing 365-day mean at the
issue day, dep(t + l) = x(t + l) - bg(t), the same quantity that damped persistence damps.
It is projected on the leading K EOFs of the training-period departures; the EOF part evolves
as a multivariate AR(1) with the daily propagator G1 = G(tau0)^(1/tau0), G(tau0) = C(tau0) C(0)^-1
(Penland and Sardeshmukh, 1995), and noise covariance Q1 = C(0) - G1 C(0) G1^T. The part of each
cell's departure outside the EOF space evolves as an independent AR(1) with the cell's own
variance and lag-1 autocorrelation. All statistics come from the training years only.
"""

from __future__ import annotations

import numpy as np
import torch

from coral.data import BG_WINDOW, RegionData
from regions import TRAIN_YEARS  # noqa: E402  (scripts/ is put on sys.path by coral.data)


def _sym_sqrt(a: torch.Tensor) -> torch.Tensor:
    w, v = torch.linalg.eigh(0.5 * (a + a.T))
    return v @ torch.diag(w.clamp_min(0).sqrt()) @ v.T


class LIM:
    def __init__(self, d: RegionData, n_eof: int = 30, tau0: int = 7, train_years=None):
        yr = d.dates.year
        ty = train_years or TRAIN_YEARS
        dev = d.x.device
        c = torch.cat([d.x.new_zeros(1, d.N, dtype=torch.float64), torch.cumsum(d.x.double(), 0)])
        days = np.flatnonzero((yr >= ty[0]) & (yr <= ty[1]))
        days = days[(days >= BG_WINDOW) & (days + tau0 < len(yr))]
        days = days[yr[days + tau0] <= ty[1]]
        idx = torch.as_tensor(days, device=dev)
        bg = ((c[idx + 1] - c[idx + 1 - BG_WINDOW]) / BG_WINDOW).float()     # mean of x[t-364 .. t]
        del c
        dep0 = d.x[idx] - bg                                                  # [n, N]
        dept = d.x[idx + tau0] - bg
        mean = dep0.mean(0, keepdim=True)
        _, _, V = torch.svd_lowrank(dep0 - mean, q=n_eof + 10, niter=4)
        E = V[:, :n_eof].contiguous()                                         # [N, K] orthonormal
        p0, pt = (dep0 @ E).double(), (dept @ E).double()
        n = p0.shape[0]
        C0 = p0.T @ p0 / n
        Ct = pt.T @ p0 / n
        G = Ct @ torch.linalg.inv(C0)
        lam, vec = torch.linalg.eig(G)
        lam = torch.where(lam.abs() > 0.995, lam / lam.abs() * 0.995, lam)   # keep the propagator stable
        G1 = (vec @ torch.diag(lam ** (1.0 / tau0)) @ torch.linalg.inv(vec)).real
        Q1 = C0 - G1 @ C0 @ G1.T
        self.E, self.G1 = E, G1.float()
        self.Q1h = _sym_sqrt(Q1).float()
        # residual outside the EOF space: per-cell AR(1)
        r0 = dep0 - (dep0 @ E) @ E.T
        nxt = idx + 1
        bg1 = bg  # departure one day later relative to the same background
        r1 = (d.x[nxt] - bg1) - ((d.x[nxt] - bg1) @ E) @ E.T
        var = (r0 ** 2).mean(0)
        self.phi = ((r0 * r1).mean(0) / var.clamp_min(1e-8)).clamp(0.0, 0.999)
        self.rsd = var.sqrt()
        self.d = d
        self.explained = float(((dep0 @ E) ** 2).sum() / (dep0 ** 2).sum())

    @torch.no_grad()
    def members(self, starts: torch.Tensor, S: int, M: int, generator=None) -> torch.Tensor:
        """Members in normalised units [B, M, S, N]."""
        d = self.d
        bg = d.background(starts)                                            # [B, 1, N]
        x0 = d.x[starts - 1].unsqueeze(1)                                     # issue-day anomaly
        dep = (x0 - bg)[:, 0]                                                 # [B, N]
        p = (dep @ self.E).unsqueeze(1).expand(-1, M, -1).clone()             # [B, M, K]
        r = (dep - (dep @ self.E) @ self.E.T).unsqueeze(1).expand(-1, M, -1).clone()
        K, N = self.E.shape[1], d.N
        innov_r = self.rsd * (1 - self.phi ** 2).sqrt()
        out = []
        for _ in range(S):
            xi = torch.randn(p.shape[0], M, K, device=p.device, generator=generator)
            p = p @ self.G1.T + xi @ self.Q1h.T
            r = self.phi * r + innov_r * torch.randn(p.shape[0], M, N, device=p.device, generator=generator)
            out.append(p @ self.E.T + r)
        return torch.stack(out, dim=2) + bg.unsqueeze(1)                     # [B, M, S, N]
