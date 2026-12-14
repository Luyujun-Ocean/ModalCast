#!/usr/bin/env python3
"""GPU diagnostics that use the corrected five-seed models, with cached outputs."""
from __future__ import annotations
import json
import os
from pathlib import Path
import sys
import subprocess
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/"cloud"))
from review_suite import OUT, PLAN, REGIONS, atomic, now
import train as T
import rev_members as RM
from coral.metrics import forecast_dhw, fair_crps


def tasks(region=None,variants=None,group="train"):
    ts=json.loads(PLAN.read_text(encoding="utf-8"))[group]
    return [t for t in ts if (not region or t["region"]==region) and (not variants or t["variant"] in variants)]


def load(task):
    a=RM.args_of(task["region"],task["stem"]);a.eval_members=16
    d=RM.region_data(task["region"],a);m=RM.load_model(task["region"],task["stem"],a,d)
    return a,d,m


def power_spectrum(v,resolution=.25):
    # Ocean mask is kept identical across comparisons. Land is filled at the ocean mean.
    valid=np.isfinite(v);x=np.where(valid,v,np.nanmean(v));x=x-x.mean()
    window=np.hanning(x.shape[0])[:,None]*np.hanning(x.shape[1])[None,:]
    ps=np.abs(np.fft.fft2(x*window))**2
    fy=np.fft.fftfreq(x.shape[0],resolution);fx=np.fft.fftfreq(x.shape[1],resolution)
    rad=np.sqrt(fy[:,None]**2+fx[None,:]**2)
    edges=np.linspace(0,2,81);idx=np.clip(np.digitize(rad.ravel(),edges)-1,0,len(edges)-2)
    values=np.bincount(idx,weights=ps.ravel(),minlength=len(edges)-1)/np.maximum(1,np.bincount(idx,minlength=len(edges)-1))
    band=(rad>=.9)&(rad<=1.1)
    return dict(frequency_cycles_per_degree=((edges[:-1]+edges[1:])/2).tolist(),power=values.tolist(),
        power_share_near_one_degree=float(ps[band].sum()/max(ps.sum(),1e-20)),
        note="A one-degree peak is measured, never assumed to disappear.")


@torch.no_grad()
def spectra():
    rows=[]
    # Representative cases are fixed before viewing new test results, including the GBR failure case.
    cases={"SCS":"2020-05-01","CT":"2020-03-01","GBR":"2024-01-01","CAR":"2023-07-01"}
    for region in REGIONS:
        for task in tasks(region,("raw_control","variance_norm","basin_eof5","basin_eof10")):
            cache=OUT/"spectra"/f"{region}_{task['variant']}_{task['seed']}.json"
            if cache.exists():rows.append(json.loads(cache.read_text()));continue
            a,d,m=load(task);gen=torch.Generator(device=d.device).manual_seed(2026)
            ix=d.dates.get_indexer([pd.Timestamp(cases[region])])[0]+1
            st=torch.as_tensor([ix],device=d.device)
            acc=None;counts=0
            # 256 Monte Carlo members in small batches avoid mistaking sampling speckle for grid artifacts.
            for _ in range(16):
                mem=T.forecast_ensemble(a,d,m,st,gen)
                hist=d.observed_history(st,84)
                dhws=torch.stack([forecast_dhw(hist,mem[:,j],d.mmm_t)[:,-1] for j in range(16)],1)
                total=dhws.sum(1)
                acc=total if acc is None else acc+total;counts+=16
            field=d.to_grid((acc/counts)[0].cpu().numpy())
            cache.parent.mkdir(parents=True,exist_ok=True)
            np.savez(cache.with_suffix(".npz"),expected_dhw=field,lat=d.lat,lon=d.lon)
            row=dict(region=region,variant=task["variant"],seed=task["seed"],issue=cases[region],members=counts,
                     **power_spectrum(field))
            atomic(cache,row);rows.append(row);del m,d;torch.cuda.empty_cache()
    atomic(OUT/"spatial_spectra.json",dict(rows=rows,utc=now()))
    subprocess.run([sys.executable,"scripts/review_figures.py"],cwd=ROOT,check=True)


@torch.no_grad()
def permutation():
    for region in REGIONS:
        for task in tasks(region,("variance_norm",)):
            outputs={kind:ROOT/"exports"/region/f"review26_{kind}_{task['stem']}.npz" for kind in ("time_permuted","space_permuted")}
            if all(p.exists() for p in outputs.values()):continue
            a,d,m=load(task);gen=torch.Generator(device=d.device).manual_seed(777)
            accs={k:RM.Accumulator(d,84) for k,p in outputs.items() if not p.exists()}
            for st in d.iterate("test",4,shuffle=False):
                fc=T.forecast_ensemble(a,d,m,st,gen);b,mm,s,n=fc.shape
                for kind,acc in accs.items():
                    # Independent member permutations for each lead (time) or cell (space).
                    shape=(b,mm,s,1) if kind=="time_permuted" else (b,mm,1,n)
                    order=torch.rand(shape,device=d.device,generator=gen).argsort(1).expand(b,mm,s,n)
                    shuffled=torch.gather(fc,1,order)
                    # This invariant guarantees fixed empirical daily marginals in every cell.
                    assert torch.equal(fc.sort(1).values,shuffled.sort(1).values)
                    acc.members(st,shuffled)
            for kind,acc in accs.items():acc.save(outputs[kind],dict(control=kind,source=task["stem"],fixed_daily_marginals=True),16)
            del m,d;torch.cuda.empty_cache()
    atomic(OUT/"permutation.json",dict(state="complete",utc=now()))


@torch.no_grad()
def l4():
    rows=[]
    for region in REGIONS:
        errors=np.load(ROOT/f"data/review_errors/{region}.npz")
        errdates=errors["dates"].astype("datetime64[D]")
        for task in tasks(region,("variance_norm",)):
            cache=OUT/"l4"/f"{region}_{task['seed']}.json"
            if cache.exists():rows.extend(json.loads(cache.read_text())["rows"]);continue
            a,d,m=load(task);reef=torch.nonzero(T.reef_mask(d)).squeeze(1)
            # Pre-registered monthly issues across every test year. No selection by model score or outcome.
            starts=d.splits["test"].starts.cpu().numpy();dates=d.dates[starts-1]
            _,select=np.unique(dates.strftime("%Y-%m"),return_index=True);starts=starts[np.sort(select)]
            es=errors["err"].reshape(len(errdates),-1)[:,d.ocean_idx]
            cell_errors=torch.as_tensor(es,device=d.device)
            out=[];gen=torch.Generator(device=d.device).manual_seed(2026)
            for st_np in starts:
                st=torch.as_tensor([int(st_np)],device=d.device);x,_=d.batch(st)
                hidx=np.searchsorted(errdates,d.dates.values[st_np-84:st_np].astype("datetime64[D]"))
                assert np.array_equal(errdates[hidx],d.dates.values[st_np-84:st_np].astype("datetime64[D]")),"missing input error dates"
                sigma=cell_errors[torch.as_tensor(hidx,device=d.device)]
                assert torch.isfinite(sigma).all() and (sigma>=0).all(),"no synthetic replacement for missing error fields"
                baseline=T.forecast_ensemble(a,d,m,st,gen)
                hist=d.observed_history(st,84)[...,reef]
                obs=forecast_dhw(hist,d.truth_degc(st)[...,reef],d.mmm_t[reef])[:,-1]
                for kind in ("unperturbed","independent","smooth_ar"):
                    fc=[]
                    for j in range(16):
                        if kind=="unperturbed":p=baseline[:,j]
                        else:
                            eps=torch.randn(x.shape,device=d.device,generator=gen)
                            if kind=="smooth_ar":
                                grid=eps.new_zeros(84,d.H*d.W);grid[:,d.ocean_idx]=eps[0]
                                grid=F.avg_pool2d(F.pad(grid.reshape(84,1,d.H,d.W),(1,1,1,1),mode="replicate"),3,stride=1)
                                eps=grid.reshape(84,-1)[:,d.ocean_idx][None]
                                eps=eps/eps.std(-1,keepdim=True).clamp_min(.01)
                                for t in range(1,84):eps[:,t]=.8*eps[:,t-1]+.6*eps[:,t]
                            xx=x+eps*sigma[None]/d.scale
                            with torch.autocast("cuda",dtype=torch.bfloat16):p=m(xx,n_members=1,generator=gen)[:,0].float()
                            p=d.to_degc(p,st)
                        fc.append(forecast_dhw(hist,p[...,reef],d.mmm_t[reef])[:,-1])
                    em=torch.stack(fc,1);prob=(em>=4).float().mean(1)
                    out.append(dict(region=region,seed=task["seed"],issue=str(d.dates[st_np-1].date()),scenario=kind,
                        brier=float(((prob-(obs>=4).float())**2).mean()),crps=float(fair_crps(em,obs).mean()),
                        mean_probability=float(prob.mean()),mean_input_error_sd=float(sigma.mean())))
            atomic(cache,dict(rows=out,scope="forecast-input uncertainty; verification DHW history held fixed",
                covariance="independent and assumed 3x3 spatial / AR(.8) sensitivity; source supplies only marginal SD"))
            rows.extend(out);del m,d;torch.cuda.empty_cache()
    atomic(OUT/"l4_propagation.json",dict(rows=rows,utc=now()))


def cross():
    from coral.data import RegionData
    from coral.lim import LIM
    for dataset in ("coraltemp","native5km"):
        os.environ["MODALCAST_DATA_DIR"]=str(ROOT/f"data/review_{dataset}")
        for region in REGIONS if dataset=="coraltemp" else ("GBR",):
            d=RegionData(region,84,84,test_stride=1)
            for ref in ("dampedpersist","lim"):
                path=ROOT/"exports"/region/f"review26_{dataset}_{ref}.npz"
                if path.exists():continue
                gen=torch.Generator(device=d.device).manual_seed(777)
                a=T.parse(["--region",region,"--pred_len","84","--model","dampedpersist"])
                if ref=="lim":lim=LIM(d,n_eof=min(30,d.N-1))
                else:
                    d.rho=d.damped_persistence(84)
                    fn=lambda st:T.forecast(a,d,None,st)
                    # Train-only fitting for the cross-product reference; no test calibration.
                    original=d.splits["val"];d.splits["val"]=d.splits["train"]
                    sig,rho=RM.fit_ar(fn,d);d.splits["val"]=original
                acc=RM.Accumulator(d,84)
                with torch.no_grad():
                    for st in d.iterate("test",4,shuffle=False):
                        if ref=="lim":mem=T.members_degc(d,lim.members(st,84,16,gen),st)
                        else:mem=RM.ar_members(fn(st),sig,rho,16,gen)
                        acc.members(st,mem)
                acc.save(path,dict(dataset=dataset,method=ref,fit_years=[1985,2012]),16)
            del d;torch.cuda.empty_cache()
    os.environ.pop("MODALCAST_DATA_DIR",None)
    atomic(OUT/"cross_product.json",dict(state="complete",utc=now(),
        native_domain="GBR 145-147 E, 17-15 S; native 0.05 degrees; regional subdomain experiment"))


def neural_references():
    all_tasks=tasks()
    for region in REGIONS:
        for task in [t for t in all_tasks if t["region"]==region and t["variant"]=="original_itransformer_point"]:
            path=ROOT/"exports"/region/f"review26_mcdrop_{task['stem']}.npz"
            if not path.exists():
                subprocess.run([sys.executable,"scripts/rev_members.py","--region",region,"--run",task["stem"],
                    "--mcdrop","--name",path.stem],cwd=ROOT,check=True)
        for model in ("itransformer","dlinear","patchtst","piformer","timesnet","timemixer","softs"):
            selected=[t for t in all_tasks if t["region"]==region and t["variant"]==f"original_{model}_point"]
            assert len(selected)==5
            path=ROOT/"exports"/region/f"review26_deep5_{model}.npz"
            if not path.exists():
                subprocess.run([sys.executable,"scripts/rev_members.py","--region",region,
                    "--runs",*[t["stem"] for t in selected],"--name",path.stem],cwd=ROOT,check=True)
    atomic(OUT/"neural_references.json",dict(state="complete",mc_dropout_seeds=5,deep_ensemble_models=5,utc=now()))

