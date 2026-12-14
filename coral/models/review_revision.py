"""Explicit controls for the December 2026 simulated review experiments."""
from __future__ import annotations

import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def interpolation_sd(hc, wc, scale, h, w):
    """Exact L2 norm of bilinear weights, including replicated boundary nodes."""
    def weights(n):
        eye = torch.eye(n).unsqueeze(0)
        return F.interpolate(eye, size=n * scale, mode="linear", align_corners=False).square().sum(1)[0]
    return (weights(hc)[:, None] * weights(wc)[None, :]).sqrt()[:h, :w]


class MatchedResidual(nn.Module):
    """Generic MLP/linear residual with exactly the ModalHead parameter budget.

    Global decay/frequency parameters are retained exclusively for the unchanged
    stochastic forcing. Every remaining parameter contributes to the mean path.
    """
    def __init__(self, dim, horizon, modes, kind):
        super().__init__()
        self.log_tau = nn.Parameter(torch.linspace(math.log(2), math.log(400), modes))
        self.omega = nn.Parameter((torch.rand(modes) * 2 - 1) * .05)
        budget = 4 * modes * (dim + 1)
        width = max(1, (budget - horizon) // (dim + horizon + 1))
        self.input = nn.Linear(dim, width)
        self.output = nn.Linear(width, horizon)
        self.kind, self.horizon = kind, horizon
        used = (dim + 1) * width + (width + 1) * horizon
        self.correction = nn.Parameter(torch.zeros(budget - used))
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, h):
        z = self.input(h)
        if self.kind == "mlp":
            z = F.gelu(z)
        y = self.output(z)
        if self.correction.numel():
            c = F.interpolate(self.correction[None, None], size=self.horizon,
                              mode="linear", align_corners=False)[0, 0]
            y = y + h.mean(-1, keepdim=True) * c
        return y.transpose(1, 2)


class BasinNoise(nn.Module):
    """Training-EOF Gaussian AR(1) basin forcing, added to the local forcing."""
    def __init__(self, local, eof, dim):
        super().__init__()
        self.local = local
        self.register_buffer("eof", torch.as_tensor(eof, dtype=torch.float32), persistent=False)
        rank = self.eof.shape[1]
        self.sigma = nn.Linear(dim, rank)
        nn.init.constant_(self.sigma.bias, -2.)
        self.rho_raw = nn.Parameter(torch.full((rank,), 2.))

    def forward(self, h, tau, omega, horizon, members, generator=None):
        local = self.local(h, tau, omega, horizon, members, generator)
        sigma = F.softplus(self.sigma(h.mean(1))).float()
        rho = .999 * torch.sigmoid(self.rho_raw)
        z = h.new_zeros(h.shape[0], members, self.eof.shape[1], dtype=torch.float32)
        paths = []
        for _ in range(horizon):
            eps = torch.randn(z.shape, device=z.device, generator=generator)
            z = rho * z + (1 - rho.square()).sqrt() * sigma[:, None] * eps
            paths.append(z @ self.eof.T)
        return local + torch.stack(paths, 2)


class DeepAR(nn.Module):
    """Shared autoregressive Gaussian LSTM; joint trajectories sampled recursively.

    This is an explicitly documented adaptation, not an official reproduction.
    Generated members are optimized with the common SST/HotSpot CRPS objective.
    This deviation from conventional teacher-forced NLL is explicit in its name.
    """
    def __init__(self, seq_len, pred_len, hidden=40):
        super().__init__()
        self.S = pred_len
        self.cell = nn.LSTM(1, hidden, num_layers=2, batch_first=True)
        self.head = nn.Linear(hidden, 2)

    def forward(self, x, n_members=0, generator=None):
        b, _, n = x.shape
        m = n_members or 1
        context = x.transpose(1, 2).reshape(b*n, -1, 1)
        _, state = self.cell(context)
        state = tuple(s.repeat_interleave(m, 1) for s in state)
        last = context[:, -1:].repeat_interleave(m, 0)
        out = []
        for _ in range(self.S):
            h, state = self.cell(last, state)
            mu, raw = self.head(h).unbind(-1)
            value = mu
            if n_members:
                value = mu + F.softplus(raw).clamp_min(.02) * torch.randn(mu.shape, device=mu.device, generator=generator)
            out.append(value[:, 0])
            last = value.unsqueeze(-1)
        y = torch.stack(out, 1).reshape(b, n, m, self.S).permute(0, 2, 3, 1)
        return y if n_members else y[:, 0]


class OfficialMPSGCN(nn.Module):
    """Pinned author MPSGCN, with shared 32-cell tiles for regional scalability.

    The author decoder emits seq_len steps; this suite uses seq_len=pred_len=84.
    The core graph/periodic encoder is unchanged. The tile boundary approximation
    and anomaly input are recorded adaptations, not an exact published protocol.
    """
    def __init__(self, seq_len, pred_len, n_vars):
        super().__init__()
        import importlib.util
        import sys
        from pathlib import Path
        from types import SimpleNamespace
        root = Path(__file__).resolve().parents[2] / "third_party" / "mpsgcn_review"
        sys.path.insert(0, str(root))
        spec = importlib.util.spec_from_file_location("mpsgcn_review_official", root / "models" / "MPSGCN.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        cfg = SimpleNamespace(pred_len=pred_len, seq_len=seq_len, dec_in=32, node_num=32,
            embed_dim=5, conv_channel=32, skip_channel=32, depth=3, propalpha=.3,
            d_model=64, e_layers=2, dropout=.1, standard="type2", time_window_size=7,
            embed="timeF", freq="d")
        self.core = module.Model(cfg)
        self.n_vars, self.S = n_vars, pred_len

    def forward(self, x):
        b, length, n = x.shape
        nt = (n + 31) // 32
        x = F.pad(x, (0, nt*32-n)).reshape(b, length, nt, 32).permute(0, 2, 1, 3).reshape(b*nt, length, 32)
        y = self.core(x, None, None, None)
        return y.reshape(b, nt, self.S, 32).permute(0, 2, 1, 3).reshape(b, self.S, nt*32)[..., :n]

