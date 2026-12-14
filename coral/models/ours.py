"""Ocean-masked multi-scale sea-area Transformer (working name: ReefFormer).

Tokens are the inverted time series of ocean cells only. Each block summarises the
cells of every sea-area patch with a learnable per-patch query (land cells masked
out), lets the patch summaries attend to each other, broadcasts each patch summary
back to its cells, and fuses several patch scales through a per-cell gate. Cost is
O(N * P) for the intra-patch step and O(n_patch^2) for the inter-patch step, against
O(N^2) for full attention over cells.

Switches used by the ablations:
  scales     list of (patch_h, patch_w) in grid cells; one entry = single scale
  use_mask   False -> land cells become zero tokens and take part in attention
  use_inter  False -> no attention between patch summaries
  n_drivers  number of climate-index series; each becomes a token that joins the
             inter-patch attention (0 -> no driver tokens)
  use_skip   add a token-wise linear map from the look-back window to the horizon, so
             the attention stack learns a correction rather than the whole forecast
  n_bands    0 -> embed the raw anomaly window; 4 -> embed the causal multi-band
             decomposition (background / interannual / subseasonal / high-frequency)
  head       "linear" (regress every lead) | "modal" (propagate learnable damped modes)
  anchor     "none" | "mean" | "meanstd": remove each cell's look-back mean (and std)
             before encoding and restore it on output, so the forecast is anchored to the
             current anomaly level instead of the training-period mean (warming drift)
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from coral.models.baselines import ITransformer, _revin


def geo_features(lat: np.ndarray, lon: np.ndarray) -> torch.Tensor:
    la, lo = np.deg2rad(lat), np.deg2rad(lon)
    f = np.stack([np.sin(la), np.cos(la), np.sin(lo), np.cos(lo),
                  (lat - lat.mean()) / 10.0, (lon - lon.mean()) / 10.0], axis=-1)
    return torch.as_tensor(f, dtype=torch.float32)


class PatchIndex:
    """Gather indices from the token list into patches of one scale."""

    def __init__(self, cells: np.ndarray, H: int, W: int, ph: int, pw: int):
        r, c = cells // W, cells % W
        pid = (r // ph) * (-(-W // pw)) + c // pw
        slot = (r % ph) * pw + c % pw
        valid, compact = np.unique(pid, return_inverse=True)
        P = ph * pw
        gather = np.full((len(valid), P), len(cells), dtype=np.int64)  # len(cells) -> pad token
        gather[compact, slot] = np.arange(len(cells))
        pr, pc = valid // (-(-W // pw)), valid % (-(-W // pw))
        self.gather = torch.as_tensor(gather)
        self.keep = torch.as_tensor(gather < len(cells))      # [nV, P]
        self.token_patch = torch.as_tensor(compact)           # [N]
        self.center_rc = np.stack([pr * ph + (ph - 1) / 2, pc * pw + (pw - 1) / 2], -1)
        self.nV, self.P = len(valid), P


class SeaAreaScale(nn.Module):
    def __init__(self, idx: PatchIndex, d_model: int, heads: int, dropout: float,
                 patch_geo: torch.Tensor, use_inter: bool):
        super().__init__()
        self.heads = heads
        self.register_buffer("gather", idx.gather, persistent=False)
        self.register_buffer("keep", idx.keep, persistent=False)
        self.register_buffer("token_patch", idx.token_patch, persistent=False)
        self.register_buffer("patch_geo", patch_geo, persistent=False)
        # one query per scale, made patch-specific through the patch's location only
        self.query = nn.Parameter(torch.randn(1, d_model) * 0.02)
        self.query_geo = nn.Linear(patch_geo.shape[-1], d_model)
        self.kv = nn.Linear(d_model, 2 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.geo = nn.Linear(patch_geo.shape[-1], d_model)
        self.inter = (nn.TransformerEncoderLayer(d_model, heads, 2 * d_model, dropout,
                                                 batch_first=True, norm_first=True)
                      if use_inter else None)

    def forward(self, h, drv=None):  # h [B, N, D], drv [B, K, D] -> context [B, N, D]
        B, N, D = h.shape
        hp = torch.cat([h, h.new_zeros(B, 1, D)], dim=1)[:, self.gather]   # [B, nV, P, D]
        k, v = self.kv(hp).chunk(2, dim=-1)
        nV, P = self.gather.shape
        dh = D // self.heads
        q = self.query + self.query_geo(self.patch_geo)                    # [nV, D]
        q = q.view(1, nV, 1, self.heads, dh).expand(B, -1, -1, -1, -1)
        q = q.permute(0, 1, 3, 2, 4).reshape(B * nV, self.heads, 1, dh)
        k = k.view(B, nV, P, self.heads, dh).permute(0, 1, 3, 2, 4).reshape(B * nV, self.heads, P, dh)
        v = v.view(B, nV, P, self.heads, dh).permute(0, 1, 3, 2, 4).reshape(B * nV, self.heads, P, dh)
        mask = self.keep.view(1, nV, 1, 1, P).expand(B, -1, -1, -1, -1).reshape(B * nV, 1, 1, P)
        z = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)       # [B*nV, h, 1, dh]
        z = self.out(z.reshape(B, nV, D)) + self.geo(self.patch_geo)
        if self.inter is not None:
            if drv is not None:  # driver tokens exchange information with every sea area
                z = self.inter(torch.cat([z, drv], dim=1))[:, :nV]
            else:
                z = self.inter(z)
        return z[:, self.token_patch]


class ModalHead(nn.Module):
    """Forecast by propagating K damped-oscillatory modes instead of regressing each lead.

    For cell n the anomaly at lead t is  sum_k Re( z_nk * exp(-t / tau_nk + i * w_nk * t) ),
    where z_nk (complex initial amplitude) comes from the cell's context, and the decay
    time tau_nk > 0 and frequency w_nk are global learnable values modulated by the same
    context (state-dependent timescales). With one real mode and a fixed tau this reduces
    to damped persistence; stability (decay) is guaranteed by construction.
    """

    def __init__(self, d_model, pred_len, n_modes=16, tau_min=2.0, tau_max=400.0,
                 state_dependent=True, omega_mod=0.05):
        super().__init__()
        self.S, self.K = pred_len, n_modes
        self.omega_mod = omega_mod                                       # bound of the state-dependent frequency shift
        self.z0 = nn.Linear(d_model, 2 * n_modes)
        self.log_tau = nn.Parameter(torch.linspace(math.log(tau_min), math.log(tau_max), n_modes))
        self.omega = nn.Parameter((torch.rand(n_modes) * 2 - 1) * 0.05)  # rad / day
        self.mod = nn.Linear(d_model, 2 * n_modes) if state_dependent else None
        if self.mod is not None:  # start from the global timescales
            nn.init.zeros_(self.mod.weight)
            nn.init.zeros_(self.mod.bias)

    def timescales(self, h):
        log_tau, om = self.log_tau, self.omega
        if self.mod is not None:
            d_tau, d_om = self.mod(h).chunk(2, dim=-1)
            log_tau = log_tau + torch.tanh(d_tau)          # within a factor e of the global value
            om = om + self.omega_mod * torch.tanh(d_om)
        return log_tau.exp(), om

    def forward(self, h):  # h [B, N, D] -> [B, S, N]
        zr, zi = self.z0(h).float().chunk(2, dim=-1)                  # [B, N, K]
        tau, om = self.timescales(h.float())                          # [B, N, K] or [K]
        t = torch.arange(1, self.S + 1, device=h.device, dtype=torch.float32)
        t = t.view(1, 1, -1, 1)                                       # [1, 1, S, 1]
        if tau.dim() == 1:
            tau, om = tau.view(1, 1, 1, -1), om.view(1, 1, 1, -1)
        else:
            tau, om = tau.unsqueeze(2), om.unsqueeze(2)               # [B, N, 1, K]
        decay, phase = torch.exp(-t / tau), om * t
        y = decay * (zr.unsqueeze(2) * torch.cos(phase) - zi.unsqueeze(2) * torch.sin(phase))
        return y.sum(-1).transpose(1, 2)                              # [B, S, N]


class ModalNoise(nn.Module):
    """Stochastic forcing that shares the modal timescales of ModalHead.

    Noise lives on a coarse grid (scale x scale cells, ~1 deg) so members stay spatially
    coherent, evolves as zeta_t = lambda * zeta_{t-1} + sigma * eps_t with the head's decay
    and frequency, is read out per coarse cell, upsampled bilinearly to the 0.25 deg grid
    and scaled per ocean cell. sigma, readout and cell amplitudes depend on the context.
    """

    def __init__(self, d_model, n_modes, H, W, ocean_idx, scale=4, variance_norm=False):
        super().__init__()
        self.H, self.W, self.scale = H, W, scale
        self.Hc, self.Wc = -(-H // scale), -(-W // scale)
        self.variance_norm = variance_norm
        if variance_norm:
            from coral.models.review_revision import interpolation_sd
            self.register_buffer("interp_sd", interpolation_sd(self.Hc, self.Wc, scale, H, W), persistent=False)
        self.register_buffer("ocean_idx", torch.as_tensor(np.asarray(ocean_idx)), persistent=False)
        self.sigma = nn.Linear(d_model, n_modes)
        nn.init.constant_(self.sigma.bias, -2.0)                 # small initial spread
        self.coef = nn.Linear(d_model, 2 * n_modes)
        self.amp = nn.Linear(d_model, 1)

    def coarse(self, h):  # [B, N, D] -> [B, P, D] mean over the ocean cells of each coarse cell
        B, N, D = h.shape
        g = h.new_zeros(B, self.H * self.W, D + 1)
        g[:, self.ocean_idx, :D] = h
        g[:, self.ocean_idx, D] = 1.0
        g = g.view(B, self.H, self.W, D + 1).permute(0, 3, 1, 2)
        g = F.pad(g, (0, self.Wc * self.scale - self.W, 0, self.Hc * self.scale - self.H))
        g = F.avg_pool2d(g, self.scale)                           # [B, D+1, Hc, Wc]
        g = g.flatten(2).transpose(1, 2)
        return g[..., :D] / g[..., D:].clamp_min(1e-6)

    def forward(self, h, tau, omega, S, n_members, generator=None):
        """h [B, N, D]; tau, omega [K] -> noise [B, M, S, N]"""
        B, N, _ = h.shape
        if self.scale == 1:
            # Per-cell independent temporal AR(1) modal noise (spatially independent, temporally coherent)
            hf = h.float()
            sig = F.softplus(self.sigma(hf))                      # [B, N, K]
            cr, ci = self.coef(hf).chunk(2, dim=-1)               # [B, N, K]
            decay = torch.exp(-1.0 / tau)
            lr, li = decay * torch.cos(omega), decay * torch.sin(omega)
            shape = (B, n_members) + sig.shape[1:]
            zr = sig.new_zeros(shape)
            zi = sig.new_zeros(shape)
            out = []
            for _ in range(S):
                er = torch.randn(shape, device=h.device, generator=generator) * 0.7071
                ei = torch.randn(shape, device=h.device, generator=generator) * 0.7071
                zr, zi = lr * zr - li * zi + sig[:, None] * er, li * zr + lr * zi + sig[:, None] * ei
                out.append((cr[:, None] * zr - ci[:, None] * zi).sum(-1))   # [B, M, N]
            u = torch.stack(out, dim=2)                           # [B, M, S, N]
            return u * F.softplus(self.amp(hf)).squeeze(-1)[:, None, None]
        hc = self.coarse(h.float())
        sig = F.softplus(self.sigma(hc))                          # [B, P, K]
        cr, ci = self.coef(hc).chunk(2, dim=-1)
        decay = torch.exp(-1.0 / tau)
        lr, li = decay * torch.cos(omega), decay * torch.sin(omega)
        shape = (B, n_members) + sig.shape[1:]
        zr = sig.new_zeros(shape)
        zi = sig.new_zeros(shape)
        out = []
        for _ in range(S):
            er = torch.randn(shape, device=h.device, generator=generator) * 0.7071
            ei = torch.randn(shape, device=h.device, generator=generator) * 0.7071
            zr, zi = lr * zr - li * zi + sig[:, None] * er, li * zr + lr * zi + sig[:, None] * ei
            out.append((cr[:, None] * zr - ci[:, None] * zi).sum(-1))   # [B, M, P]
        u = torch.stack(out, dim=2)                               # [B, M, S, P]
        u = u.reshape(B * n_members * S, 1, self.Hc, self.Wc)
        u = F.interpolate(u, size=(self.Hc * self.scale, self.Wc * self.scale), mode="bilinear",
                          align_corners=False)[..., :self.H, :self.W]
        if self.variance_norm:
            u = u / self.interp_sd.to(u)
        u = u.reshape(B, n_members, S, self.H * self.W)[..., self.ocean_idx]
        return u * F.softplus(self.amp(h.float())).squeeze(-1)[:, None, None]


class SpatialOnlyNoise(nn.Module):
    """Spatially coherent (same coarse-grid bilinear upsampling as ModalNoise) but temporally
    independent (i.i.d. across leads) Gaussian forcing, with lead-dependent spread."""

    def __init__(self, d_model, pred_len, H, W, ocean_idx, scale=4):
        super().__init__()
        self.H, self.W, self.scale, self.S = H, W, scale, pred_len
        self.Hc, self.Wc = -(-H // scale), -(-W // scale)
        self.register_buffer("ocean_idx", torch.as_tensor(np.asarray(ocean_idx)), persistent=False)
        self.sigma = nn.Linear(d_model, pred_len)
        nn.init.constant_(self.sigma.bias, -1.0)
        self.amp = nn.Linear(d_model, 1)

    def coarse(self, h):  # [B, N, D] -> [B, P, D]
        B, N, D = h.shape
        g = h.new_zeros(B, self.H * self.W, D + 1)
        g[:, self.ocean_idx, :D] = h
        g[:, self.ocean_idx, D] = 1.0
        g = g.view(B, self.H, self.W, D + 1).permute(0, 3, 1, 2)
        g = F.pad(g, (0, self.Wc * self.scale - self.W, 0, self.Hc * self.scale - self.H))
        g = F.avg_pool2d(g, self.scale)
        g = g.flatten(2).transpose(1, 2)
        return g[..., :D] / g[..., D:].clamp_min(1e-6)

    def forward(self, h, S, n_members, generator=None):  # -> [B, M, S, N]
        B = h.shape[0]
        hc = self.coarse(h.float())                                      # [B, P, D]
        sig = F.softplus(self.sigma(hc))[:, :, :S].transpose(1, 2)       # [B, S, P]
        eps = torch.randn((B, n_members, S, sig.shape[-1]), device=h.device, generator=generator)
        u = eps * sig.unsqueeze(1)                                       # [B, M, S, P]
        u = u.reshape(B * n_members * S, 1, self.Hc, self.Wc)
        u = F.interpolate(u, size=(self.Hc * self.scale, self.Wc * self.scale), mode="bilinear",
                          align_corners=False)[..., :self.H, :self.W]
        u = u.reshape(B, n_members, S, self.H * self.W)[..., self.ocean_idx]
        return u * F.softplus(self.amp(h.float())).squeeze(-1)[:, None, None]


class GaussianNoise(nn.Module):
    """Baseline for the stochastic decoder: the usual parametric probabilistic head.
    A per-cell, per-lead spread sigma(h) with independent Gaussian draws for every lead and
    cell (no temporal or spatial coherence between draws)."""

    def __init__(self, d_model, pred_len):
        super().__init__()
        self.sigma = nn.Linear(d_model, pred_len)
        nn.init.constant_(self.sigma.bias, -1.0)

    def forward(self, h, S, n_members, generator=None):  # -> [B, M, S, N]
        sig = F.softplus(self.sigma(h.float())).transpose(1, 2)          # [B, S, N]
        eps = torch.randn((h.shape[0], n_members) + sig.shape[1:], device=h.device, generator=generator)
        return eps * sig.unsqueeze(1)


class AnalogNoise(nn.Module):
    """Analog-seeded ensemble (module A): member m is the forecast plus the damped-persistence error of
    analog year m (RegionData.analog_residuals), i.e. how the ocean really evolved after a similar past
    state. The perturbations carry the observed space-time covariance and change with the state through
    the retrieval. The analogs' mean enters with a per-lead weight gamma (zero at initialisation), their
    spread around it with a per-lead scale alpha (one at initialisation, corrected for the member count)."""

    def __init__(self, pred_len):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(pred_len))
        self.log_alpha = nn.Parameter(torch.zeros(pred_len))

    def forward(self, r):  # r [B, M, S, N] -> [B, M, S, N]
        r = r.float()
        M = r.shape[1]
        rm = r.mean(1, keepdim=True)
        alpha = self.log_alpha.exp().view(1, 1, -1, 1) * math.sqrt(M / (M - 1))
        return self.gamma.view(1, 1, -1, 1) * rm + alpha * (r - rm)


class AnalogAttention(nn.Module):
    """Analog tokens (module A, backbone part): every ocean cell attends over the K analog years of the
    current state. Token k of cell n embeds how the analog's recent anomaly at n differs from the current
    one and what followed it there (RegionData.analog_context); the cell token is the query. The context
    enters the cell token through a zero-initialised projection, so training starts from the backbone."""

    def __init__(self, d_model, in_dim, heads=4, dropout=0.1):
        super().__init__()
        self.heads = heads
        self.embed = nn.Sequential(nn.Linear(in_dim, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.q = nn.Linear(d_model, d_model)
        self.kv = nn.Linear(d_model, 2 * d_model)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, h, ctx):  # h [B, N, D], ctx [B, K, N, F] -> [B, N, D]
        B, K, N, _ = ctx.shape
        D, H = h.shape[-1], self.heads
        e = self.embed(ctx.to(h.dtype)).transpose(1, 2)                        # [B, N, K, D]
        k, v = self.kv(e).view(B, N, K, 2, H, D // H).unbind(3)                # [B, N, K, H, dh]
        q = self.q(h).view(B, N, H, D // H)
        att = (torch.einsum("bnhd,bnkhd->bnhk", q, k) / math.sqrt(D // H)).softmax(-1)
        c = torch.einsum("bnhk,bnkhd->bnhd", self.drop(att), v).reshape(B, N, D)
        return h + self.out(c)


class LaggedTeleconnection(nn.Module):
    """Lagged Teleconnection Pathway (M2): remote forcing that acts months later, as a low-rank,
    lead-smooth correction of the forecast.

    lagged [B, J, K] are 30-day block means of K climate indices at lags j = 0..J-1 months before the
    issue day (RegionData.batch_lagged). Every (lag, index) pair becomes a token
    u_jk = value_jk * w_k + e_lag[j] + e_idx[k]; `rank` queries from the region state q [B, d_state]
    attend over the J*K tokens (lag selection). Each context sets the amplitude of one spatial loading
    map (from the cell location) along the lead through piecewise-linear hat functions on 4 knots
    (0, S/3, 2S/3, S), so the correction is basin-scale and slowly varying by construction. The
    amplitude layer starts at zero, so a model with this pathway starts from the model without it.
    free=True (ablation): the contexts give a per-cell (8 loading maps), per-lead output without the
    lead smoothing."""

    def __init__(self, d_state, n_idx, n_lag, pred_len, d=32, rank=2, n_knots=4, free=False, dropout=0.1):
        super().__init__()
        self.rank, self.d, self.S, self.free = rank, d, pred_len, free
        self.w_val = nn.Parameter(torch.randn(n_idx, d) * 0.02)
        self.e_lag = nn.Parameter(torch.randn(n_lag, d) * 0.02)
        self.e_idx = nn.Parameter(torch.randn(n_idx, d) * 0.02)
        self.drop = nn.Dropout(dropout)
        self.q = nn.Linear(d_state, rank * d)
        self.v = nn.Linear(d, d)
        knots = torch.linspace(0, pred_len, n_knots)
        lead = torch.arange(1, pred_len + 1, dtype=torch.float32)
        hats = (1 - (lead[None] - knots[:, None]).abs() / (knots[1] - knots[0])).clamp_min(0)
        self.register_buffer("hats", hats, persistent=False)                   # [n_knots, S]
        n_maps = 8 if free else rank
        self.load = nn.Sequential(nn.Linear(6, d), nn.GELU(), nn.Linear(d, n_maps))
        self.amp = nn.Linear(rank * d, pred_len * n_maps) if free else nn.Linear(d, n_knots)
        nn.init.zeros_(self.amp.weight)
        nn.init.zeros_(self.amp.bias)
        self.last_attn = None                                                   # [B, rank, J*K], for analysis

    def forward(self, q, lagged, geo):
        """q [B, d_state], lagged [B, J, K], geo [N, 6] location features -> dy [B, S, N]."""
        B, J, K = lagged.shape
        u = lagged.float().unsqueeze(-1) * self.w_val + self.e_lag[:, None] + self.e_idx[None]   # [B, J, K, d]
        u = self.drop(u.reshape(B, J * K, self.d))
        Q = self.q(q.float()).view(B, self.rank, self.d)
        att = (Q @ u.transpose(1, 2) / math.sqrt(self.d)).softmax(-1)          # [B, rank, J*K]
        self.last_attn = att.detach()
        ctx = att @ self.v(u)                                                   # [B, rank, d]
        P = self.load(geo.float())                                              # [N, maps]
        if self.free:
            a = self.amp(ctx.reshape(B, -1)).view(B, self.S, -1)                # [B, S, maps]
            return torch.einsum("bsm,nm->bsn", a, P)
        a = self.amp(ctx) @ self.hats                                           # [B, rank, S]
        return torch.einsum("brs,nr->bsn", a, P)


class TeleWrap(nn.Module):
    """M2 for any point forecaster (DLinear etc.): y = base(x) + LaggedTeleconnection, with the region
    state taken from the input window (mean anomaly over all cells of the last 7, 30 and 84 days)."""

    def __init__(self, base, pred_len, ocean_idx, lat, lon, n_idx, n_lag, free=False, d_state=64):
        super().__init__()
        self.base = base
        # expose the inner model's extra inputs so run_model passes them through
        self.n_drivers = getattr(base, "n_drivers", 0)
        self.n_bands = getattr(base, "n_bands", 0)
        self.use_margin = getattr(base, "use_margin", False)
        self.needs_lagged = True
        LAT, LON = np.meshgrid(lat, lon, indexing="ij")
        oi = np.asarray(ocean_idx)
        self.register_buffer("geo_f", geo_features(LAT.ravel()[oi], LON.ravel()[oi]), persistent=False)
        self.state = nn.Sequential(nn.Linear(3, d_state), nn.GELU(), nn.Linear(d_state, d_state))
        self.tele = LaggedTeleconnection(d_state, n_idx, n_lag, pred_len, free=free)

    def forward(self, x, lagged=None, **kw):
        y = self.base(x, **kw)
        s = torch.stack([x[:, -w:].float().mean((1, 2)) for w in (7, 30, x.shape[1])], -1)    # [B, 3]
        return y + self.tele(self.state(s), lagged, self.geo_f)


class Block(nn.Module):
    def __init__(self, indices, d_model, d_ff, heads, dropout, patch_geos, use_inter):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.scales = nn.ModuleList([SeaAreaScale(i, d_model, heads, dropout, g, use_inter)
                                     for i, g in zip(indices, patch_geos)])
        self.gate = nn.Linear(d_model, len(indices)) if len(indices) > 1 else None
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(d_ff, d_model))
        self.drop = nn.Dropout(dropout)

    def forward(self, h, drv=None):
        x = self.norm1(h)
        ctx = torch.stack([s(x, drv) for s in self.scales], dim=-1)            # [B, N, D, S]
        if self.gate is not None:
            ctx = (ctx * self.gate(x).softmax(-1).unsqueeze(2)).sum(-1)
        else:
            ctx = ctx[..., 0]
        h = h + self.drop(ctx)
        return h + self.drop(self.ff(self.norm2(h)))


class ReefFormer(nn.Module):
    def __init__(self, seq_len, pred_len, H, W, ocean_idx, lat, lon, d_model=64, d_ff=128,
                 heads=4, layers=2, dropout=0.1, scales=((2, 2), (4, 4), (8, 8)),
                 use_mask=True, use_inter=True, n_drivers=0, use_skip=True, anchor="none",
                 n_bands=0, head="linear", n_modes=16, stochastic=False, noise="modal",
                 use_margin=False, noise_scale=4, omega_mod=0.05, use_telelag=False, telelag_free=False,
                 lag_concat=False, n_lag_idx=4, n_lags=13, analog_tokens=False):
        super().__init__()
        ocean_idx = np.asarray(ocean_idx)
        tokens = ocean_idx if use_mask else np.arange(H * W)
        self.use_mask = use_mask
        self.register_buffer("ocean_idx", torch.as_tensor(ocean_idx), persistent=False)
        # position of each ocean cell inside the token list
        pos = np.full(H * W, -1)
        pos[tokens] = np.arange(len(tokens))
        self.register_buffer("ocean_in_tokens", torch.as_tensor(pos[ocean_idx]), persistent=False)
        self.n_tokens = len(tokens)

        LAT, LON = np.meshgrid(lat, lon, indexing="ij")
        LAT, LON = LAT.ravel(), LON.ravel()
        self.register_buffer("token_geo", geo_features(LAT[tokens], LON[tokens]), persistent=False)
        indices, geos = [], []
        for ph, pw in scales:
            idx = PatchIndex(tokens, H, W, ph, pw)
            r = np.clip(idx.center_rc[:, 0], 0, H - 1)
            c = np.clip(idx.center_rc[:, 1], 0, W - 1)
            geos.append(geo_features(np.interp(r, np.arange(H), lat),
                                     np.interp(c, np.arange(W), lon)))
            indices.append(idx)

        self.n_bands = n_bands
        c_in = seq_len * max(n_bands, 1)
        self.embed = nn.Linear(c_in, d_model)
        self.geo = nn.Sequential(nn.Linear(6, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.blocks = nn.ModuleList([Block(indices, d_model, d_ff, heads, dropout, geos, use_inter)
                                     for _ in range(layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = (ModalHead(d_model, pred_len, n_modes, omega_mod=omega_mod) if head == "modal"
                     else nn.Linear(d_model, pred_len))
        self.head_type = head
        self.noise_type = noise
        self.use_margin = use_margin   # known-future threshold distance conditions the decoder
        self.margin_embed = nn.Linear(pred_len, d_model) if use_margin else None
        if stochastic and noise == "gauss":       # independent Gaussian draws (baseline)
            assert anchor == "none" and use_mask
            self.noise = GaussianNoise(d_model, pred_len)
        elif stochastic and noise == "analog":    # module A: analog-seeded ensemble
            assert anchor == "none" and use_mask, "analog members need ocean masking and no anchoring"
            self.noise = AnalogNoise(pred_len)
        else:
            assert not stochastic or (head == "modal" and anchor == "none" and use_mask),                 "modal stochastic forcing needs the modal head, no anchoring and ocean masking"
            self.noise = ModalNoise(d_model, n_modes, H, W, ocean_idx, scale=noise_scale) if stochastic else None
        self.skip = nn.Linear(c_in, pred_len) if use_skip else None
        self.anchor = anchor
        self.n_drivers = n_drivers
        if n_drivers:
            self.drv_embed = nn.Linear(seq_len, d_model)
            self.drv_id = nn.Parameter(torch.randn(n_drivers, d_model) * 0.02)
        # M2: Lagged Teleconnection Pathway, queried by the mean final token of the region
        assert not lag_concat or use_inter, "the lag tokens of --lag_concat join the inter-area attention"
        assert not use_telelag or use_mask, "the teleconnection pathway reads the ocean-cell tokens"
        self.tele = LaggedTeleconnection(d_model, n_lag_idx, n_lags, pred_len, free=telelag_free) \
            if use_telelag else None
        # control C2: the same lagged indices simply added as extra tokens of the inter-area attention
        self.lag_concat = lag_concat
        if lag_concat:
            self.lag_embed = nn.Linear(n_lags, d_model)
            self.lag_id = nn.Parameter(torch.randn(n_lag_idx, d_model) * 0.02)
        self.needs_lagged = use_telelag or lag_concat
        # module A: analog tokens in the backbone (features: 3 recent-anomaly mismatches + weekly residuals)
        assert not analog_tokens or use_mask, "the analog tokens are read by the ocean-cell tokens"
        self.analog_tokens = analog_tokens
        self.analog_attn = AnalogAttention(d_model, 3 + pred_len // 7, heads, dropout) if analog_tokens else None
        self.needs_analogs = stochastic and noise == "analog"

    def forward(self, x, drivers=None, bands=None, n_members=0, generator=None, margin=None, lagged=None,
                analogs=None, analog_ctx=None):
        """x [B, L, N_ocean], drivers [B, L, K], bands [B, C, L, N_ocean] -> [B, S, N_ocean],
        or members [B, M, S, N_ocean] when n_members > 0 (stochastic models only)."""
        if self.anchor != "none":
            mu = x.mean(1, keepdim=True).detach()
            sd = (x.var(1, keepdim=True, unbiased=False) + 1e-5).sqrt().detach()                 if self.anchor == "meanstd" else torch.ones_like(mu)
            x = (x - mu) / sd
        if self.n_bands:
            B, C, L, _ = bands.shape
            x = bands.permute(0, 1, 2, 3).reshape(B, C * L, -1)   # [B, C*L, N] band-major
        if not self.use_mask:
            full = x.new_zeros(x.shape[0], x.shape[1], self.n_tokens)
            full[:, :, self.ocean_in_tokens] = x
            x = full
        h = self.embed(x.transpose(1, 2)) + self.geo(self.token_geo)
        drv = None
        if self.n_drivers:
            drv = self.drv_embed(drivers.transpose(1, 2)) + self.drv_id
        if self.lag_concat:                       # [B, J, K] -> one token per index over its 13 lags
            lag_tok = self.lag_embed(lagged.transpose(1, 2)) + self.lag_id
            drv = lag_tok if drv is None else torch.cat([drv, lag_tok], dim=1)
        for blk in self.blocks:
            h = blk(h, drv)
        if self.analog_attn is not None:
            h = self.analog_attn(h, analog_ctx)
        if self.use_margin:
            if not self.use_mask:  # land tokens get zero margin
                full = margin.new_zeros(margin.shape[0], margin.shape[1], self.n_tokens)
                full[:, :, self.ocean_in_tokens] = margin
                margin = full
            h = h + self.margin_embed(margin.transpose(1, 2))     # [B, N, D]
        hn = self.norm(h)
        y = self.head(hn)
        if self.head_type == "modal":
            y = y.transpose(1, 2)                                  # back to [B, N, S]
        if self.skip is not None:
            y = y + self.skip(x.transpose(1, 2))
        y = y.transpose(1, 2)
        y = y[:, :, self.ocean_in_tokens] if not self.use_mask else y
        if self.tele is not None:                 # M2, before the stochastic forcing
            y = y + self.tele(hn.mean(1), lagged, self.token_geo)
        if self.anchor != "none":
            y = y * sd + mu
        if n_members and self.noise is not None:
            if self.noise_type == "gauss":
                y = y.unsqueeze(1) + self.noise(hn, y.shape[1], n_members, generator)
            elif self.noise_type == "analog":
                assert analogs.shape[1] == n_members, "one analog residual per member"
                y = y.unsqueeze(1) + self.noise(analogs)
            else:
                tau, omega = self.head.log_tau.exp(), self.head.omega
                y = y.unsqueeze(1) + self.noise(hn, tau, omega, y.shape[1], n_members, generator)
        return y


class StaticStochastic(nn.Module):
    """Control for the stochastic forcing: wraps any deterministic model and adds the same
    coarse-grid modal noise, but with STATIC parameters (sigma, readout and amplitude come
    from a learned embedding of each cell's location only, not from the current state)."""

    def __init__(self, base, pred_len, H, W, ocean_idx, lat, lon, d_model=32, n_modes=16,
                 tau_min=2.0, tau_max=400.0):
        super().__init__()
        self.base, self.S = base, pred_len
        # expose the inner model's extra inputs so run_model passes them through
        self.n_drivers = getattr(base, "n_drivers", 0)
        self.n_bands = getattr(base, "n_bands", 0)
        self.use_margin = getattr(base, "use_margin", False)
        self.needs_lagged = getattr(base, "needs_lagged", False)
        LAT, LON = np.meshgrid(lat, lon, indexing="ij")
        oi = np.asarray(ocean_idx)
        self.register_buffer("geo_f", geo_features(LAT.ravel()[oi], LON.ravel()[oi]), persistent=False)
        self.static = nn.Sequential(nn.Linear(6, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.log_tau = nn.Parameter(torch.linspace(math.log(tau_min), math.log(tau_max), n_modes))
        self.omega = nn.Parameter((torch.rand(n_modes) * 2 - 1) * 0.05)
        self.noise = ModalNoise(d_model, n_modes, H, W, ocean_idx)

    def forward(self, x, n_members=0, generator=None, **kw):
        y = self.base(x, **kw)
        if not n_members:
            return y
        h = self.static(self.geo_f).unsqueeze(0).expand(x.shape[0], -1, -1)
        return y.unsqueeze(1) + self.noise(h, self.log_tau.exp(), self.omega, self.S, n_members, generator)


class AnalogDecoder(nn.Module):
    """Module A's analog-seeded ensemble (AnalogNoise) as a plug-in for any point forecaster:
    member m = backbone forecast + the damped-persistence error of analog year m."""

    def __init__(self, base, pred_len):
        super().__init__()
        self.base = base
        # expose the inner model's extra inputs so run_model passes them through
        self.n_drivers = getattr(base, "n_drivers", 0)
        self.n_bands = getattr(base, "n_bands", 0)
        self.use_margin = getattr(base, "use_margin", False)
        self.needs_lagged = getattr(base, "needs_lagged", False)
        self.needs_analogs = True
        self.noise = AnalogNoise(pred_len)

    def forward(self, x, n_members=0, generator=None, analogs=None, **kw):
        y = self.base(x, **kw)
        if not n_members:
            return y
        assert analogs.shape[1] == n_members, "one analog residual per member"
        return y.unsqueeze(1) + self.noise(analogs)


class TokenNoiseITransformer(ITransformer):
    """Stochastic token attention (route B): iTransformer whose ensemble members are generated inside the
    encoder. Before the last encoder layer every cell token gets its own state-dependent Gaussian
    perturbation per member; the last attention layer mixes the perturbations across cells, so their
    spatial structure is learned by attention, and the shared projection turns each into a whole
    trajectory, so they are coherent across leads. The first layers run once for all members. Without
    members the forward pass is that of ITransformer (same parameters plus the zero-initialised sigma)."""

    token_noise = True

    def __init__(self, seq_len, pred_len, d_model=128, **kw):
        super().__init__(seq_len, pred_len, d_model=d_model, **kw)
        self.sigma = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.sigma.weight)
        nn.init.constant_(self.sigma.bias, -3.0)                 # small, state-independent at the start

    def forward(self, x, n_members=0, generator=None):
        """x [B, L, N] -> [B, S, N], or members [B, M, S, N] when n_members > 0."""
        x, mean, std = _revin(x)
        h = self.drop(self.embed(x.transpose(1, 2)))
        for layer in self.layers[:-1]:
            h = layer(h)
        if n_members:
            B, N, D = h.shape
            sig = F.softplus(self.sigma(h.float()))
            eps = torch.randn((B, n_members, N, D), device=h.device, generator=generator)
            h = (h.unsqueeze(1) + (sig.unsqueeze(1) * eps).to(h.dtype)).flatten(0, 1)   # [B*M, N, D]
        h = self.layers[-1](h)
        y = self.proj(self.norm(h)).transpose(1, 2)
        if not n_members:
            return y * std + mean
        return y.view(B, n_members, *y.shape[1:]) * std.unsqueeze(1) + mean.unsqueeze(1)


class ModalDecoder(nn.Module):
    """The Stochastic Modal Decoder of CRformer as a plug-in for any point forecaster.

    The backbone gives a deterministic forecast y_b [B, S, N]. Each ocean cell gets a state embedding
    from its input window, the backbone forecast and its location; the embedding drives a modal
    residual (ModalHead, zero-initialised so training starts from the backbone) and the
    state-dependent modal forcing (ModalNoise) that shares the head's timescales, as in CRformer.
    Unlike StaticStochastic, sigma, readout and amplitudes depend on the current state.

    Ablation switches: noise="gauss" replaces the modal forcing by independent Gaussian draws per lead and
    cell (GaussianNoise, same state embedding); residual=False drops the modal residual, which with
    noise="gauss" is the usual parametric probabilistic head (state-dependent per-cell, per-lead sigma).
    noise_state="geo" drives the forcing (sigma, readout, amplitude) by a location-only embedding while the
    modal residual keeps the state embedding; residual_out=False keeps the head's timescales for the
    forcing but does not add the modal residual to the forecast. Each removes one thing only.
    A backbone with token_noise (TokenNoiseITransformer) generates the members itself; the modal residual
    is then applied to every member and noise="none" drops the output forcing."""

    def __init__(self, base, seq_len, pred_len, H, W, ocean_idx, lat, lon, d_model=64, n_modes=16,
                 noise_scale=4, omega_mod=0.05, noise="modal", residual=True, noise_state="state",
                 residual_out=True, use_geo=True, tau_min=2.0, tau_max=400.0, variance_norm=False):
        super().__init__()
        assert noise in ("modal", "gauss", "none", "time_only", "space_only") and (
            residual or noise in ("gauss", "space_only")
        ), "the modal forcing needs the head"
        assert noise_state in ("state", "geo") and (residual_out or residual)
        self.noise_state, self.residual_out = noise_state, residual_out
        assert noise != "none" or getattr(base, "token_noise", False), "noise='none' needs a member backbone"
        self.base, self.S = base, pred_len
        self.noise_type, self.residual = noise, residual
        # expose the inner model's extra inputs so run_model passes them through
        self.n_drivers = getattr(base, "n_drivers", 0)
        self.n_bands = getattr(base, "n_bands", 0)
        self.use_margin = getattr(base, "use_margin", False)
        self.needs_lagged = getattr(base, "needs_lagged", False)
        LAT, LON = np.meshgrid(lat, lon, indexing="ij")
        oi = np.asarray(ocean_idx)
        geo_f = geo_features(LAT.ravel()[oi], LON.ravel()[oi])
        if not use_geo:   # withheld-location ablation: the decoder sees no latitude/longitude at all
            geo_f = torch.zeros_like(geo_f)
        self.register_buffer("geo_f", geo_f, persistent=False)
        self.embed = nn.Sequential(nn.Linear(seq_len + pred_len, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.geo = nn.Sequential(nn.Linear(6, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.norm = nn.LayerNorm(d_model)
        if residual:
            self.head = ModalHead(d_model, pred_len, n_modes, tau_min=tau_min, tau_max=tau_max, omega_mod=omega_mod)
            nn.init.zeros_(self.head.z0.weight)
            nn.init.zeros_(self.head.z0.bias)
        if noise_state == "geo":   # location-only embedding of the forcing, as in StaticStochastic
            self.geo_noise = nn.Sequential(nn.Linear(6, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        if noise != "none":
            if noise == "modal":
                self.noise = ModalNoise(d_model, n_modes, H, W, ocean_idx, scale=noise_scale, variance_norm=variance_norm)
            elif noise == "time_only":
                self.noise = ModalNoise(d_model, n_modes, H, W, ocean_idx, scale=1, variance_norm=False)
            elif noise == "space_only":
                self.noise = SpatialOnlyNoise(d_model, pred_len, H, W, ocean_idx, scale=noise_scale)
            else:
                self.noise = GaussianNoise(d_model, pred_len)

    def forward(self, x, n_members=0, generator=None, **kw):
        """x [B, L, N_ocean] -> [B, S, N_ocean], or members [B, M, S, N_ocean] when n_members > 0."""
        if n_members and getattr(self.base, "token_noise", False):
            return self._member_backbone(x, n_members, generator, **kw)
        y = self.base(x, **kw)                                                  # [B, S, N]
        state = torch.cat([x, y], dim=1).transpose(1, 2).float()                # [B, N, L + S]
        h = self.norm(self.embed(state) + self.geo(self.geo_f))
        if self.residual and self.residual_out:
            y = y + self.head(h)
        if not n_members:
            return y
        if self.noise_state == "geo":
            h = self.geo_noise(self.geo_f).unsqueeze(0).expand(x.shape[0], -1, -1)
        if self.noise_type in ("gauss", "space_only"):
            return y.unsqueeze(1) + self.noise(h, self.S, n_members, generator)
        tau, omega = self.head.log_tau.exp(), self.head.omega
        return y.unsqueeze(1) + self.noise(h, tau, omega, self.S, n_members, generator)

    def _member_backbone(self, x, n_members, generator, **kw):
        yb = self.base(x, n_members=n_members, generator=generator, **kw)      # [B, M, S, N]
        B, M, S, N = yb.shape
        state = torch.cat([x.unsqueeze(1).expand(-1, M, -1, -1), yb], dim=2).flatten(0, 1)
        h = self.norm(self.embed(state.transpose(1, 2).float()) + self.geo(self.geo_f))   # [B*M, N, D]
        y = yb.flatten(0, 1) + self.head(h)
        if self.noise_type == "gauss":
            y = y + self.noise(h, S, 1, generator)[:, 0]
        elif self.noise_type == "modal":
            y = y + self.noise(h, self.head.log_tau.exp(), self.head.omega, S, 1, generator)[:, 0]
        return y.view(B, M, S, N)


class DiffusionDecoder(nn.Module):
    """Generative baseline in the style of TMDM (Li et al., ICLR 2024, Transformer-modulated diffusion):
    a conditional denoising diffusion model of the residual r = y - y_b of any point backbone y_b.
    Each cell's whole residual trajectory [S] is generated jointly (coherent along the lead) by a denoiser
    conditioned on the same state embedding as the Stochastic Modal Decoder (input window, backbone forecast,
    location); cells are generated independently given their states. Training: point loss of the backbone
    plus the epsilon-prediction loss of DDPM (cosine schedule, T steps); sampling: deterministic DDIM with
    `sample_steps` steps from Gaussian noise (x0 estimate clipped to +-clip, as in clip-denoised sampling), so
    members differ by their initial noise only."""

    diffusion = True

    def __init__(self, base, seq_len, pred_len, lat, lon, ocean_idx, d_model=64, hidden=256, steps=100,
                 sample_steps=20, r_scale=0.5, clip=6.0):
        super().__init__()
        self.base, self.S, self.T, self.n_sample, self.r_scale = base, pred_len, steps, sample_steps, r_scale
        self.clip = clip                                         # |residual| / r_scale bound of the x0 estimate
        self.n_drivers = getattr(base, "n_drivers", 0)
        self.n_bands = getattr(base, "n_bands", 0)
        self.use_margin = getattr(base, "use_margin", False)
        self.needs_lagged = getattr(base, "needs_lagged", False)
        LAT, LON = np.meshgrid(lat, lon, indexing="ij")
        oi = np.asarray(ocean_idx)
        self.register_buffer("geo_f", geo_features(LAT.ravel()[oi], LON.ravel()[oi]), persistent=False)
        self.embed = nn.Sequential(nn.Linear(seq_len + pred_len, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.geo = nn.Sequential(nn.Linear(6, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.norm = nn.LayerNorm(d_model)
        self.t_embed = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.den = nn.Sequential(nn.Linear(pred_len + 2 * d_model, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, pred_len))
        s = torch.arange(steps + 1, dtype=torch.float64) / steps
        ab = torch.cos((s + 0.008) / 1.008 * math.pi / 2) ** 2
        ab = (ab / ab[0])[1:].clamp(1e-5, 1.0)                  # alpha-bar of steps 1..T
        self.register_buffer("abar", ab.float(), persistent=False)
        self.d_model = d_model

    def _cond(self, x, **kw):
        y = self.base(x, **kw)                                                  # [B, S, N]
        state = torch.cat([x, y], dim=1).transpose(1, 2).float()
        return y, self.norm(self.embed(state) + self.geo(self.geo_f))         # [B, N, D]

    def _temb(self, t):                                                         # t [...] int -> [..., D]
        half = self.d_model // 2
        f = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
        a = t.float().unsqueeze(-1) * f
        return self.t_embed(torch.cat([a.sin(), a.cos()], -1))

    def _eps(self, r, t, h):                                                    # r [B, N, S], t [B, N], h [B, N, D]
        return self.den(torch.cat([r, self._temb(t), h], -1))

    def diffusion_loss(self, x, y, point_loss, **kw):
        yb, h = self._cond(x, **kw)
        r0 = ((y - yb.detach()) / self.r_scale).transpose(1, 2).float()        # [B, N, S]
        B, N, _ = r0.shape
        t = torch.randint(0, self.T, (B, N), device=r0.device)
        ab = self.abar[t].unsqueeze(-1)
        eps = torch.randn_like(r0)
        pred = self._eps(ab.sqrt() * r0 + (1 - ab).sqrt() * eps, t, h.float())
        ddpm = ((pred - eps) ** 2).mean()
        if any(p.requires_grad for p in self.base.parameters()):
            return point_loss(yb) + ddpm
        return ddpm

    def forward(self, x, n_members=0, generator=None, **kw):
        y, h = self._cond(x, **kw)
        if not n_members:
            return y
        B, N, D = h.shape
        h = h.float().unsqueeze(1).expand(-1, n_members, -1, -1).reshape(B * n_members, N, D)
        r = torch.randn((B * n_members, N, self.S), device=h.device, generator=generator)
        ts = torch.linspace(self.T - 1, 0, self.n_sample, device=h.device).round().long()
        for i, t in enumerate(ts):
            ab = self.abar[t]
            eps = self._eps(r, t.expand(B * n_members, N), h)
            r0 = ((r - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-self.clip, self.clip)   # clip-denoised DDIM
            eps = (r - ab.sqrt() * r0) / (1 - ab).sqrt().clamp_min(1e-4)
            ab_next = self.abar[ts[i + 1]] if i + 1 < len(ts) else torch.ones((), device=h.device)
            r = ab_next.sqrt() * r0 + (1 - ab_next).sqrt() * eps
        r = r.view(B, n_members, N, self.S).transpose(2, 3) * self.r_scale     # [B, M, S, N]
        return y.unsqueeze(1) + r.to(y.dtype)
