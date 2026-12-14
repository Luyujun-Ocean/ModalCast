"""PiFormer (Zhang et al., ESWA 2026), vectorised port of the official implementation
(third_party/PiFormer/models/PiFormer.py).

Faithful to the released code: matrix tokens [E, E] from the inverted embedding,
factorised per-row key/value weights from a WeightGenerator, a learnable query per
patch, a shared two-layer output map, the dense patch-to-cell `intra_Linear`, a
token-wise FFN and a linear projector from E*E to the horizon.
Two deliberate differences:
  * the three nested Python loops over patches are replaced by a reshape, which is
    numerically identical but scales to 0.25 deg grids;
  * the query of patch k uses parameters k, as described in the paper (the released
    code indexes them by the patch-row index i).
The model runs on the full rectangular grid; land cells are fed as zeros, the same
as a constant column after z-scoring in the official CSV pipeline.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init


class WeightGenerator(nn.Module):
    def __init__(self, dim, num_nodes, factorized, mem_dim=16, n=2):
        super().__init__()
        self.factorized, self.n, self.num_nodes = factorized, n, num_nodes
        if factorized:
            self.memory = nn.Parameter(torch.randn(num_nodes, mem_dim))
            self.generator = nn.Sequential(nn.Linear(mem_dim, 64), nn.Tanh(), nn.Linear(64, 64),
                                           nn.Tanh(), nn.Linear(64, 100))
            self.k = 10
            self.P = nn.ParameterList([nn.Parameter(torch.empty(dim, self.k)) for _ in range(n)])
            self.Q = nn.ParameterList([nn.Parameter(torch.empty(self.k, dim)) for _ in range(n)])
            self.B = nn.ParameterList([nn.Parameter(torch.empty(self.k ** 2, dim)) for _ in range(n)])
            for plist in (self.P, self.Q, self.B):
                for w in plist:
                    init.kaiming_uniform_(w, a=math.sqrt(5))
        else:
            self.P = nn.ParameterList([nn.Parameter(torch.empty(dim, dim)) for _ in range(n)])
            self.B = nn.ParameterList([nn.Parameter(torch.empty(1, dim)) for _ in range(n)])
            for i in range(n):
                init.kaiming_uniform_(self.P[i], a=math.sqrt(5))
                bound = 1 / math.sqrt(dim)
                init.uniform_(self.B[i], -bound, bound)

    def forward(self):
        if not self.factorized:
            return list(self.P), list(self.B)
        mem = self.generator(self.memory.unsqueeze(1))  # [E, 1, 100]
        bias = [torch.matmul(mem, self.B[i]).squeeze(1) for i in range(self.n)]  # [E, E]
        mem = mem.view(self.num_nodes, self.k, self.k)
        weights = [self.P[i] @ mem @ self.Q[i] for i in range(self.n)]  # [E, E, E]
        return weights, bias


class PiFormer(nn.Module):
    def __init__(self, seq_len, pred_len, H, W, ocean_idx, d_model=16, d_ff=128,
                 patch_h=2, patch_w=4, dropout=0.02, heads=2):
        super().__init__()
        assert H % patch_h == 0 and W % patch_w == 0, "grid must be divisible by the patch size"
        E = d_model
        self.H, self.W, self.ph, self.pw, self.E, self.heads = H, W, patch_h, patch_w, E, heads
        self.nP = (H // patch_h) * (W // patch_w)
        self.P = patch_h * patch_w
        self.register_buffer("ocean_idx", torch.as_tensor(ocean_idx, dtype=torch.long))

        self.value_embedding = nn.Linear(seq_len, E)
        self.start_fc = nn.Linear(1, E)
        self.emb_dropout = nn.Dropout(dropout)

        # per-patch learnable query: intra_embeddings -> embedding_generator (Linear 16 -> E)
        self.intra_embeddings = nn.Parameter(torch.rand(self.nP, E, 16))
        self.gen_w = nn.Parameter(torch.empty(self.nP, 16, E))
        self.gen_b = nn.Parameter(torch.empty(self.nP, E))
        bound = 1 / math.sqrt(16)
        init.uniform_(self.gen_w, -bound, bound)
        init.uniform_(self.gen_b, -bound, bound)

        self.wg_distinct = WeightGenerator(E, E, factorized=True)
        self.wg_shared = WeightGenerator(E, E, factorized=False)
        self.intra_linear = nn.Linear(self.nP, self.nP * self.P)

        self.dropout = nn.Dropout(0.1)
        self.ff = nn.Sequential(nn.Linear(E, d_ff), nn.GELU(), nn.Dropout(0.2), nn.Linear(d_ff, E))
        self.projector = nn.Linear(E * E, pred_len)

    def forward(self, x):  # x [B, L, N_ocean]
        B, L, _ = x.shape
        E, H, W, ph, pw = self.E, self.H, self.W, self.ph, self.pw
        grid = x.new_zeros(B, L, H * W)
        grid[:, :, self.ocean_idx] = x

        enc = self.value_embedding(grid.transpose(1, 2))           # [B, HW, E]
        enc = self.emb_dropout(self.start_fc(enc.unsqueeze(-1)))   # [B, HW, E, E]

        t = enc.view(B, H // ph, ph, W // pw, pw, E, E).permute(0, 1, 3, 2, 4, 5, 6)
        t = t.reshape(B, self.nP, self.P, E, E)
        q = torch.einsum("nrm,nme->nre", self.intra_embeddings, self.gen_w) + self.gen_b[:, None]
        q = q.unsqueeze(0).expand(B, -1, -1, -1)                    # [B, nP, E, E]
        kv = torch.cat([q.unsqueeze(2), t], dim=2)                  # [B, nP, P+1, E, E]

        wd, bd = self.wg_distinct()
        ws, bs = self.wg_shared()
        k = torch.einsum("bnpre,ref->bnprf", kv, wd[0]) + bd[0]
        v = torch.einsum("bnpre,ref->bnprf", kv, wd[1]) + bd[1]
        hs = E // self.heads
        qh = q.reshape(B, self.nP, E, self.heads, hs)
        kh = k.reshape(B, self.nP, self.P + 1, E, self.heads, hs)
        vh = v.reshape(B, self.nP, self.P + 1, E, self.heads, hs)
        att = torch.einsum("bnrhd,bnprhd->bnrhp", qh, kh) / math.sqrt(hs)
        out = torch.einsum("bnrhp,bnprhd->bnrhd", att.softmax(-1), vh).reshape(B, self.nP, E, E)
        out = torch.relu(out @ ws[0] + bs[0]) @ ws[1] + bs[1]       # [B, nP, E, E]

        out = self.intra_linear(out.permute(0, 3, 2, 1)).permute(0, 3, 2, 1)  # [B, HW, E, E]
        h = self.dropout(enc + out)
        h = self.ff(h) + h
        y = self.projector(h.reshape(B, H * W, E * E))              # [B, HW, S]
        return y[:, self.ocean_idx].transpose(1, 2)                 # [B, S, N_ocean]
