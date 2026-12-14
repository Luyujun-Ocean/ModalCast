#!/usr/bin/env python3
"""Five postprocessors fitted on the 1982-2012 archive using out-of-fold DP forecasts.

The held-out calendar year and every fitting window touching it (365-day
background or 84-day target) are purged from the DP coefficient fit. Validation
2013-2015 and test 2016-2025 never enter these fits. Fixed regularization and
optimization settings are inherited from the existing postprocessor protocol.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/"cloud"))
from review_suite import OUT, REGIONS, atomic, now
from coral.data import RegionData
import tgrs_major_postproc as PP


@torch.no_grad()
def crossfit_dp(d, horizon=84):
    yr = d.dates.year
    # issue index t; forecast starts t+1. Require full training-only history/target.
    issue = np.flatnonzero((yr>=1982)&(yr<=2012))
    issue=issue[(issue>=365)&(issue+horizon<len(yr))]
    issue=issue[yr[issue+horizon]<=2012]
    c=torch.cat([d.x.new_zeros(1,d.N,dtype=torch.float64),d.x.double().cumsum(0)])
    fold = {}
    audit = []
    queryyears=np.unique(yr[d.splits["train"].starts.cpu().numpy()])
    for held in queryyears:
        path=OUT/"postproc31"/"folds"/f"{d.region}_{held}_S{horizon}.pt"
        if path.exists():
            fold[int(held)]=torch.load(path,map_location=d.device,weights_only=True);continue
        # No source or target in the held-out year; exclude windows straddling year edges.
        valid=(yr[issue+horizon]<held)|(yr[issue-364]>held)
        ix=torch.as_tensor(issue[valid],device=d.device)
        bg=((c[ix+1]-c[ix+1-365])/365).float()
        dep=d.x[ix]-bg
        den=dep.square().sum(0).clamp_min(1e-8)
        rho=torch.stack([((d.x[ix+h]-bg)*dep).sum(0)/den for h in range(1,horizon+1)])
        assert len(ix)>0 and torch.isfinite(rho).all()
        fold[int(held)]=rho
        path.parent.mkdir(parents=True,exist_ok=True);torch.save(rho.cpu(),path)
        audit.append(dict(heldout_year=int(held),n_fit_issues=len(ix),
                          purged_window_days_before=84,purged_window_days_after=364))
        print("DP LOYO",d.region,held,len(ix),flush=True)
    del c
    d.rho=d.damped_persistence(horizon)
    dateyears=torch.as_tensor(yr.to_numpy(),device=d.device)

    @torch.no_grad()
    def predict(starts):
        bg=d.background(starts); x,_=d.batch(starts)
        rho=d.rho.unsqueeze(0).expand(len(starts),-1,-1).clone()
        sy=dateyears[starts]
        for year in torch.unique(sy).cpu().tolist():
            if year<=2012: rho[sy==year]=fold[year]
        return d.to_degc(bg+rho*(x[:,-1:]-bg),starts)

    atomic(OUT/"postproc31"/f"cv_audit_{d.region}.json",dict(
        archive_years=[1982,2012],actual_target_years=queryyears.tolist(),
        note="The first archive year supplies the trailing background; no artificial 1982 targets are added.",
        n_fit_samples=len(d.splits["train"].starts), folds=audit, utc=now()))
    return predict


def run(region):
    original=PP.load_base
    def load(reg,source,seed):
        assert source=="dp"
        a=PP.T.parse(["--model","dampedpersist","--pred_len","84","--region",reg])
        d=PP.RM.region_data(reg,a)
        fn=crossfit_dp(d)
        d.splits["val"]=d.splits["train"]
        return d,fn,"dp_cv31"
    PP.load_base=load
    torch.manual_seed(2026)
    result=PP.run_region_source(region,"dp",2026,OUT/"postproc31")
    result.update(fit_archive=[1982,2012],first_guess="purged leave-one-year-out damped persistence",
                  calibration_validation_years_used=False, utc=now())
    atomic(OUT/"postproc31"/f"postproc_{region}_dp_cv31.json",result)
    PP.load_base=original


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--region",choices=REGIONS);p.add_argument("--index-env",action="store_true")
    a=p.parse_args();run(REGIONS[int(os.environ["SLURM_ARRAY_TASK_ID"])] if a.index_env else a.region)
