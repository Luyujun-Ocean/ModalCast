"""Streaming evaluation in physical units (degC) over ocean cells.

SST skill per lead: RMSE, MAE, anomaly correlation (ACC, uncentred, w.r.t. the
training climatology). Thermal-stress skill at the last lead: DHW RMSE/MAE and
categorical scores for DHW >= 4 and >= 8 degC-weeks (CRW Alert Level 1 / 2).
DHW at lead h combines observed HotSpots before the issue date with forecast
HotSpots after it, exactly as an operational outlook would.
"""

from __future__ import annotations

import torch

DHW_WINDOW = 84
THRESHOLDS = (4.0, 8.0)


def forecast_dhw(hist_sst, fc_sst, mmm):
    """DHW at every lead. hist_sst [B, 84, N] observed, fc_sst [B, S, N]. Returns [B, S, N]."""
    seq = torch.cat([hist_sst, fc_sst], dim=1) - mmm
    hs = torch.where(seq >= 1.0, seq, torch.zeros_like(seq))
    c = torch.cumsum(hs, dim=1)
    W, S = hist_sst.shape[1], fc_sst.shape[1]
    idx = torch.arange(W, W + S, device=seq.device)
    return (c[:, idx] - c[:, idx - DHW_WINDOW]) / 7.0


def fair_crps(ens, obs):
    """Fair ensemble CRPS. ens [B, M, ...], obs [B, ...] -> [B, ...]."""
    M = ens.shape[1]
    t1 = (ens - obs.unsqueeze(1)).abs().mean(1)
    x = ens.sort(dim=1).values
    w = (2 * torch.arange(1, M + 1, device=ens.device, dtype=ens.dtype) - M - 1)
    t2 = (x * w.view(1, M, *([1] * (ens.dim() - 2)))).sum(1) / (M * (M - 1))
    return t1 - t2


class Evaluator:
    def __init__(self, pred_len: int, mask: torch.Tensor | None = None):
        self.S = pred_len
        self.mask = mask  # optional [N] bool subset (e.g. reef cells)
        z = lambda: torch.zeros(pred_len, dtype=torch.float64)
        self.se, self.ae, self.n = z(), z(), z()
        self.fo, self.ff, self.oo = z(), z(), z()
        self.dhw_se = self.dhw_ae = self.dhw_n = self.dhw_sum_err = 0.0
        self.hs_pred = self.hs_true = 0.0
        self.ens = None  # filled by update_ens
        self.cont = {t: torch.zeros(4, dtype=torch.float64) for t in THRESHOLDS}  # tp fp fn tn

    @torch.no_grad()
    def update(self, pred, true, clim, hist, mmm):
        """All inputs in degC: pred/true/clim [B, S, N], hist [B, 84, N], mmm [N]."""
        if self.mask is not None:
            pred, true, clim, hist, mmm = (a[..., self.mask] for a in (pred, true, clim, hist, mmm))
        err = (pred - true).double()
        self.se += (err ** 2).sum((0, 2)).cpu()
        self.ae += err.abs().sum((0, 2)).cpu()
        self.n += float(err.shape[0] * err.shape[2])
        fa, oa = (pred - clim).double(), (true - clim).double()
        self.fo += (fa * oa).sum((0, 2)).cpu()
        self.ff += (fa ** 2).sum((0, 2)).cpu()
        self.oo += (oa ** 2).sum((0, 2)).cpu()

        d_p = forecast_dhw(hist, pred, mmm)[:, -1]
        d_t = forecast_dhw(hist, true, mmm)[:, -1]
        e = (d_p - d_t).double()
        self.dhw_sum_err += float(e.sum())
        self.hs_pred += float((pred - mmm).clamp_min(0).sum())
        self.hs_true += float((true - mmm).clamp_min(0).sum())
        self.dhw_se += float((e ** 2).sum())
        self.dhw_ae += float(e.abs().sum())
        self.dhw_n += e.numel()
        for t in THRESHOLDS:
            p, o = d_p >= t, d_t >= t
            self.cont[t] += torch.tensor([(p & o).sum(), (p & ~o).sum(), (~p & o).sum(),
                                          (~p & ~o).sum()], dtype=torch.float64)

    @torch.no_grad()
    def update_ens(self, members, true, hist, mmm):
        """members [B, M, S, N] degC. Call after update() with the ensemble mean."""
        if self.mask is not None:
            members, true, hist, mmm = (a[..., self.mask] for a in (members, true, hist, mmm))
        if self.ens is None:
            self.ens = {k: 0.0 for k in ("crps", "n_pt", "var", "se_mean", "n_last", "dhw_se",
                                         "dhw_err", "n_dhw", "hs_pred", "dhw_crps")}
            for t in THRESHOLDS:
                self.ens[f"brier{int(t)}"] = 0.0
                self.ens[f"cont{int(t)}"] = [0.0, 0.0, 0.0]
        e = self.ens
        M = members.shape[1]
        e["crps"] += float(fair_crps(members, true).double().sum())
        e["n_pt"] += true.numel()
        mean = members.mean(1)
        e["var"] += float(members[:, :, -1].var(1).double().sum())
        e["se_mean"] += float(((mean[:, -1] - true[:, -1]) ** 2).double().sum())
        e["n_last"] += true[:, -1].numel()
        d_t = forecast_dhw(hist, true, mmm)[:, -1]
        d_m = torch.stack([forecast_dhw(hist, members[:, m], mmm)[:, -1] for m in range(M)], 1)
        err = d_m.mean(1) - d_t
        e["dhw_se"] += float((err.double() ** 2).sum())
        e["dhw_err"] += float(err.double().sum())
        e["n_dhw"] += d_t.numel()
        e["dhw_crps"] += float(fair_crps(d_m, d_t).double().sum())
        e["hs_pred"] += float((members - mmm).clamp_min(0).double().sum()) / M
        for t in THRESHOLDS:
            p, o = (d_m >= t).float().mean(1), (d_t >= t).float()
            e[f"brier{int(t)}"] += float(((p - o) ** 2).double().sum())
            dec, ob = p >= 0.5, o > 0.5
            c = e[f"cont{int(t)}"]
            c[0] += float((dec & ob).sum()); c[1] += float((dec & ~ob).sum()); c[2] += float((~dec & ob).sum())

    def result(self) -> dict:
        r = {
            "rmse_lead": (self.se / self.n).sqrt().tolist(),
            "mae_lead": (self.ae / self.n).tolist(),
            "acc_lead": (self.fo / (self.ff * self.oo).sqrt()).tolist(),
            "rmse": float((self.se.sum() / self.n.sum()).sqrt()),
            "mae": float(self.ae.sum() / self.n.sum()),
            "acc": float(self.fo.sum() / (self.ff.sum() * self.oo.sum()).sqrt()),
            "dhw_rmse": (self.dhw_se / self.dhw_n) ** 0.5,
            "dhw_mae": self.dhw_ae / self.dhw_n,
            "dhw_bias": self.dhw_sum_err / self.dhw_n,
            "hs_ratio": self.hs_pred / max(self.hs_true, 1e-9),
        }
        if self.ens is not None:
            e = self.ens
            r.update({
                "crps": e["crps"] / e["n_pt"],
                "spread_skill": (e["var"] / e["n_last"]) ** 0.5 / max((e["se_mean"] / e["n_last"]) ** 0.5, 1e-9),
                "dhw_exp_rmse": (e["dhw_se"] / e["n_dhw"]) ** 0.5,
                "dhw_exp_bias": e["dhw_err"] / e["n_dhw"],
                "dhw_crps": e["dhw_crps"] / e["n_dhw"],
                "hs_ratio_ens": e["hs_pred"] / max(self.hs_true, 1e-9),
            })
            for t in THRESHOLDS:
                tp, fp, fn = e[f"cont{int(t)}"]
                r[f"brier{int(t)}"] = e[f"brier{int(t)}"] / e["n_dhw"]
                r[f"ens_dhw{int(t)}_csi"] = tp / max(tp + fp + fn, 1)
        for t, (tp, fp, fn, tn) in self.cont.items():
            tp, fp, fn, tn = (float(v) for v in (tp, fp, fn, tn))
            k = f"dhw{int(t)}"
            r[f"{k}_csi"] = tp / max(tp + fp + fn, 1)
            r[f"{k}_pod"] = tp / max(tp + fn, 1)
            r[f"{k}_far"] = fp / max(tp + fp, 1)
            r[f"{k}_f1"] = 2 * tp / max(2 * tp + fp + fn, 1)
            r[f"{k}_base_rate"] = (tp + fn) / max(tp + fp + fn + tn, 1)
        return r
