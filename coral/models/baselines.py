"""Compact re-implementations of the learned baselines, following the original papers'
default architectures. All map x [B, L, N] -> [B, S, N].

DLinear      Zeng et al., AAAI 2023 (shared linear layers on trend/remainder)
iTransformer Liu et al., ICLR 2024 (variates as tokens, full attention, RevIN)
PatchTST     Nie et al., ICLR 2023 (channel-independent temporal patches, RevIN)
TimesNet     Wu et al., ICLR 2023 (FFT periods, 2-D Inception blocks over period x phase, RevIN)
TimeMixer    Wang et al., ICLR 2024 (channel-independent multiscale past-decomposable mixing,
             future multipredictor mixing, RevIN)
SOFTS        Han et al., NeurIPS 2024 (variates as tokens, STar Aggregate-Redistribute, RevIN)
BandLinear   control for the multi-band features: one shared linear map per band
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class DLinear(nn.Module):
    def __init__(self, seq_len, pred_len, kernel=25, **_):
        super().__init__()
        self.kernel = kernel
        self.seasonal = nn.Linear(seq_len, pred_len)
        self.trend = nn.Linear(seq_len, pred_len)

    def forward(self, x):
        xt = x.transpose(1, 2)                                   # [B, N, L]
        pad = (self.kernel - 1) // 2
        padded = torch.cat([xt[..., :1].expand(-1, -1, pad), xt,
                            xt[..., -1:].expand(-1, -1, self.kernel - 1 - pad)], dim=-1)
        trend = F.avg_pool1d(padded.reshape(-1, 1, padded.shape[-1]), self.kernel, 1)
        trend = trend.view_as(xt)
        return (self.seasonal(xt - trend) + self.trend(trend)).transpose(1, 2)


class _EncoderLayer(nn.Module):
    """Post-norm encoder layer as in iTransformer/Informer code (attention, conv FFN)."""

    def __init__(self, d_model, heads, d_ff, dropout):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.o = nn.Linear(d_model, d_model)
        self.ff1, self.ff2 = nn.Linear(d_model, d_ff), nn.Linear(d_ff, d_model)
        self.n1, self.n2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.p = dropout

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, dropout_p=self.p if self.training else 0.0)
        x = self.n1(x + self.drop(self.o(a.transpose(1, 2).reshape(B, T, D))))
        y = self.drop(self.ff2(self.drop(F.gelu(self.ff1(x)))))
        return self.n2(x + y)


def _revin(x):
    mean = x.mean(1, keepdim=True).detach()
    std = torch.sqrt(x.var(1, keepdim=True, unbiased=False) + 1e-5).detach()
    return (x - mean) / std, mean, std


class ITransformer(nn.Module):
    def __init__(self, seq_len, pred_len, d_model=128, d_ff=128, heads=8, layers=2,
                 dropout=0.1, **_):
        super().__init__()
        self.embed = nn.Linear(seq_len, d_model)
        self.drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList([_EncoderLayer(d_model, heads, d_ff, dropout)
                                     for _ in range(layers)])
        self.norm = nn.LayerNorm(d_model)
        self.proj = nn.Linear(d_model, pred_len)

    def forward(self, x):
        if getattr(self, "disable_revin", False):
            mean, std = 0.0, 1.0
        else:
            x, mean, std = _revin(x)
        h = self.drop(self.embed(x.transpose(1, 2)))
        for layer in self.layers:
            h = layer(h)
        y = self.proj(self.norm(h)).transpose(1, 2)
        return y * std + mean


class PatchTST(nn.Module):
    def __init__(self, seq_len, pred_len, d_model=64, d_ff=128, heads=4, layers=3,
                 patch_len=16, stride=8, dropout=0.1, chunk=8192, **_):
        super().__init__()
        self.patch_len, self.stride, self.chunk = patch_len, stride, chunk
        n_patch = (seq_len - patch_len) // stride + 2           # end padding by `stride`
        self.embed = nn.Linear(patch_len, d_model)
        self.pos = nn.Parameter(torch.randn(n_patch, d_model) * 0.02)
        self.drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList([_EncoderLayer(d_model, heads, d_ff, dropout)
                                     for _ in range(layers)])
        self.head = nn.Linear(n_patch * d_model, pred_len)

    def _encode(self, s):  # s [M, L]
        s = torch.cat([s, s[:, -1:].expand(-1, self.stride)], dim=1)
        p = s.unfold(1, self.patch_len, self.stride)            # [M, n_patch, patch_len]
        h = self.drop(self.embed(p) + self.pos)
        for layer in self.layers:
            h = layer(h)
        return self.head(h.flatten(1))

    def forward(self, x):
        x, mean, std = _revin(x)
        B, L, N = x.shape
        s = x.transpose(1, 2).reshape(B * N, L)
        y = torch.cat([self._encode(c) for c in s.split(self.chunk)], dim=0)
        return y.view(B, N, -1).transpose(1, 2) * std + mean


class BandLinear(nn.Module):
    """Linear forecast from the causal multi-band decomposition (no attention)."""

    n_bands = 4

    def __init__(self, seq_len, pred_len, **_):
        super().__init__()
        self.proj = nn.Linear(self.n_bands * seq_len, pred_len)

    def forward(self, x, bands):  # bands [B, 4, L, N]
        B, C, L, N = bands.shape
        return self.proj(bands.permute(0, 3, 1, 2).reshape(B, N, C * L)).transpose(1, 2)


# ------------------------------------------------------------------ TimesNet (Time-Series-Library layout)
class _Inception(nn.Module):
    def __init__(self, c_in, c_out, n_kernels=6):
        super().__init__()
        self.kernels = nn.ModuleList([nn.Conv2d(c_in, c_out, 2 * i + 1, padding=i) for i in range(n_kernels)])
        for k in self.kernels:
            nn.init.kaiming_normal_(k.weight, mode="fan_out", nonlinearity="relu")
            nn.init.zeros_(k.bias)

    def forward(self, x):
        return torch.stack([k(x) for k in self.kernels], -1).mean(-1)


class _TimesBlock(nn.Module):
    def __init__(self, d_model, d_ff, top_k=5, n_kernels=6):
        super().__init__()
        self.k = top_k
        self.conv = nn.Sequential(_Inception(d_model, d_ff, n_kernels), nn.GELU(),
                                  _Inception(d_ff, d_model, n_kernels))

    def forward(self, x):                                      # [B, T, D]
        B, T, D = x.shape
        xf = torch.fft.rfft(x.float(), dim=1).abs()
        freq = xf.mean(0).mean(-1)
        freq[0] = 0
        top = torch.topk(freq, self.k).indices.clamp_min(1)
        weight = xf.mean(-1)[:, top]                           # [B, k]
        res = []
        for f in top.tolist():
            p = max(T // f, 1)
            L = -(-T // p) * p
            z = F.pad(x, (0, 0, 0, L - T)) if L > T else x
            z = z.reshape(B, L // p, p, D).permute(0, 3, 1, 2)
            res.append(self.conv(z).permute(0, 2, 3, 1).reshape(B, L, D)[:, :T])
        w = torch.softmax(weight, dim=1).to(x.dtype)
        return (torch.stack(res, -1) * w[:, None, None]).sum(-1) + x


class TimesNet(nn.Module):
    """TimesNet for long-term forecasting: circular-conv token embedding of all variates plus sinusoidal
    positions, linear extension of the time axis to L + S, TimesBlocks, projection back to the variates.
    The token embedding and the projection depend on the number of cells N (region-specific)."""

    def __init__(self, seq_len, pred_len, n_vars, d_model=64, d_ff=64, layers=2, top_k=5, n_kernels=6,
                 dropout=0.1, **_):
        super().__init__()
        self.S = pred_len
        self.embed = nn.Conv1d(n_vars, d_model, 3, padding=1, padding_mode="circular", bias=False)
        nn.init.kaiming_normal_(self.embed.weight, mode="fan_in", nonlinearity="leaky_relu")
        pos = torch.arange(seq_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(seq_len, d_model)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)[:, :d_model // 2]
        self.register_buffer("pe", pe, persistent=False)
        self.drop = nn.Dropout(dropout)
        self.extend = nn.Linear(seq_len, seq_len + pred_len)
        self.blocks = nn.ModuleList([_TimesBlock(d_model, d_ff, top_k, n_kernels) for _ in range(layers)])
        self.norm = nn.LayerNorm(d_model)
        self.proj = nn.Linear(d_model, n_vars)

    def forward(self, x):
        x, mean, std = _revin(x)
        h = self.drop(self.embed(x.transpose(1, 2)).transpose(1, 2) + self.pe)      # [B, L, D]
        h = self.extend(h.transpose(1, 2)).transpose(1, 2)                         # [B, L + S, D]
        for blk in self.blocks:
            h = self.norm(blk(h))
        return self.proj(h)[:, -self.S:] * std + mean


# ------------------------------------------------------------------ TimeMixer
def _moving_avg(x, k):                                         # [B, T, D], edge-padded moving average
    pad = (k - 1) // 2
    xp = torch.cat([x[:, :1].expand(-1, pad, -1), x, x[:, -1:].expand(-1, k - 1 - pad, -1)], dim=1)
    return F.avg_pool1d(xp.transpose(1, 2), k, 1).transpose(1, 2)


class _PDM(nn.Module):
    """Past-decomposable mixing: bottom-up seasonal mixing, top-down trend mixing (over time)."""

    def __init__(self, lens, d_model, d_ff, kernel=25, dropout=0.1):
        super().__init__()
        self.kernel = kernel

        def mlp(a, b):
            return nn.Sequential(nn.Linear(a, b), nn.GELU(), nn.Linear(b, b))
        self.down = nn.ModuleList([mlp(lens[i], lens[i + 1]) for i in range(len(lens) - 1)])
        self.up = nn.ModuleList([mlp(lens[i + 1], lens[i]) for i in range(len(lens) - 1)])
        self.cross = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
        self.drop = nn.Dropout(dropout)

    def forward(self, xs):                                     # list of [M, T_i, D]
        trend = [_moving_avg(x, min(self.kernel, x.shape[1] | 1)) for x in xs]
        season = [x - t for x, t in zip(xs, trend)]
        s_out, hi = [season[0]], season[0]
        for i, f in enumerate(self.down):                      # fine -> coarse
            hi = season[i + 1] + f(hi.transpose(1, 2)).transpose(1, 2)
            s_out.append(hi)
        t_out, lo = [trend[-1]], trend[-1]
        for i in reversed(range(len(self.up))):                # coarse -> fine
            lo = trend[i] + self.up[i](lo.transpose(1, 2)).transpose(1, 2)
            t_out.insert(0, lo)
        return [x + self.drop(self.cross(s + t)) for x, s, t in zip(xs, s_out, t_out)]


class TimeMixer(nn.Module):
    """TimeMixer, channel-independent: every cell's series is average-pooled to K + 1 scales, embedded,
    mixed by PDM blocks and mapped to the horizon by one predictor per scale, whose outputs are summed."""

    def __init__(self, seq_len, pred_len, d_model=16, d_ff=32, layers=2, down_layers=3, kernel=25,
                 dropout=0.1, chunk=16384, **_):
        super().__init__()
        self.K, self.chunk = down_layers, chunk
        self.lens = [seq_len // 2 ** i for i in range(down_layers + 1)]
        self.embed = nn.Conv1d(1, d_model, 3, padding=1, padding_mode="circular", bias=False)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([_PDM(self.lens, d_model, d_ff, kernel, dropout) for _ in range(layers)])
        self.predict = nn.ModuleList([nn.Linear(L, pred_len) for L in self.lens])
        self.proj = nn.Linear(d_model, 1)

    def _run(self, s):                                         # s [M, L] -> [M, S]
        xs, cur = [], s.unsqueeze(1)
        for i in range(self.K + 1):
            xs.append(cur[..., :self.lens[i]])
            cur = F.avg_pool1d(cur, 2)
        hs = [self.drop(self.embed(x)).transpose(1, 2) for x in xs]          # [M, T_i, D]
        for blk in self.blocks:
            hs = blk(hs)
        return sum(self.proj(f(h.transpose(1, 2)).transpose(1, 2)).squeeze(-1) for f, h in zip(self.predict, hs))

    def forward(self, x):
        x, mean, std = _revin(x)
        B, L, N = x.shape
        s = x.transpose(1, 2).reshape(B * N, L)
        y = torch.cat([self._run(c) for c in s.split(self.chunk)], dim=0)
        return y.view(B, N, -1).transpose(1, 2) * std + mean


# ------------------------------------------------------------------ SOFTS
class _STAR(nn.Module):
    """STar Aggregate-Redistribute: a core vector pooled over all variates (stochastic pooling in training,
    softmax-weighted pooling in evaluation) is concatenated back to every variate."""

    def __init__(self, d_model, d_core):
        super().__init__()
        self.gen1, self.gen2 = nn.Linear(d_model, d_model), nn.Linear(d_model, d_core)
        self.gen3, self.gen4 = nn.Linear(d_model + d_core, d_model), nn.Linear(d_model, d_model)

    def forward(self, h):                                      # [B, N, D]
        B, N, _ = h.shape
        core = self.gen2(F.gelu(self.gen1(h)))                 # [B, N, C]
        if self.training:
            ratio = torch.softmax(core.float(), dim=1).permute(0, 2, 1).reshape(-1, N)
            idx = torch.multinomial(ratio, 1).view(B, -1, 1).permute(0, 2, 1)      # [B, 1, C]
            core = torch.gather(core, 1, idx)
        else:
            w = torch.softmax(core.float(), dim=1).to(core.dtype)
            core = (core * w).sum(1, keepdim=True)
        return self.gen4(F.gelu(self.gen3(torch.cat([h, core.expand(-1, N, -1)], -1))))


class _SOFTSLayer(nn.Module):
    def __init__(self, d_model, d_core, d_ff, dropout):
        super().__init__()
        self.star = _STAR(d_model, d_core)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))
        self.n1, self.n2, self.drop = nn.LayerNorm(d_model), nn.LayerNorm(d_model), nn.Dropout(dropout)

    def forward(self, h):
        h = self.n1(h + self.drop(self.star(h)))
        return self.n2(h + self.drop(self.ff(h)))


class SOFTS(nn.Module):
    def __init__(self, seq_len, pred_len, d_model=256, d_core=128, d_ff=256, layers=2, dropout=0.1, **_):
        super().__init__()
        self.embed = nn.Linear(seq_len, d_model)
        self.drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList([_SOFTSLayer(d_model, d_core, d_ff, dropout) for _ in range(layers)])
        self.proj = nn.Linear(d_model, pred_len)

    def forward(self, x):
        x, mean, std = _revin(x)
        h = self.drop(self.embed(x.transpose(1, 2)))
        for layer in self.layers:
            h = layer(h)
        return self.proj(h).transpose(1, 2) * std + mean
