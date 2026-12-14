#!/usr/bin/env python3
"""Common-CoralTemp verification with causal CRW calibration and 14-day latency."""
from __future__ import annotations
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/"cloud"))
from review_suite import OUT, PLAN, REGIONS, SEEDS, atomic, now
from review_crw_scores import aggregate_brier_rows
import train as T
import rev_members as RM
import crw_outlook as CW
import tgrs_major_crw_realtime as RT
from coral.lim import LIM
from review_postproc import crossfit_dp


def selected(region,variant):
    plan=json.loads(PLAN.read_text(encoding="utf-8"))
    ts=[t for t in plan["train"] if t["region"]==region and t["variant"]==variant]
    assert len(ts)==5
    assert all((ROOT/t["outputs"][-1]).exists() for t in ts),"all five seeds must finish before CRW inference"
    return sorted(ts,key=lambda task:task['seed'])


@torch.no_grad()
def trajectories(region):
    path=OUT/"crw"/f"matched_v2_{region}.npz"
    if path.exists():return path
    zc=np.load(ROOT/"results/crw/crw_baa.npz",allow_pickle=True)
    ct=np.load(ROOT/"results/crw/coraltemp_reef.npz",allow_pickle=True)
    d=RM.region_data(region,T.parse(["--region",region,"--pred_len","84"]))
    original_dp=d.damped_persistence
    dp_cache={}
    def cached_dp(h):
        if h not in dp_cache:dp_cache[h]=original_dp(h)
        return dp_cache[h]
    d.damped_persistence=cached_dp
    reef=torch.nonzero(T.reef_mask(d)).squeeze(1)
    oy,ox=np.divmod(d.ocean_idx[reef.cpu().numpy()],d.W)
    la,lo=d.lat[oy],d.lon[ox]
    key=lambda a,b:(round(float(a),3),round(float(b),3))
    cols={key(a,b):j for j,(a,b) in enumerate(zip(zc["lat"],zc["lon"])) if zc["region"][j]==region}
    crcols=np.array([cols.get(key(a,b),-1) for a,b in zip(la,lo)])
    assert (crcols>=0).all(),"every retained reef cell needs CRW and CoralTemp coordinates"
    issues=zc["ic_dates"].astype("datetime64[D]")+np.timedelta64(6,"D")
    dd=d.dates.values.astype("datetime64[D]"); ss=np.searchsorted(dd,issues)+1
    valid=(issues>=np.datetime64("2016-01-01"))&(issues+np.timedelta64(84,"D")<=np.datetime64("2025-12-31"))
    valid&=(ss-14>=449)&(ss+84<=len(dd))
    ic=np.flatnonzero(valid); starts=torch.as_tensor(ss[valid],device=d.device)
    models={}
    for variant,label in (("variance_norm","ModalCast"),("point_control","Point")):
        models[label]=[]
        for t in selected(region,variant):
            a=RM.args_of(region,t["stem"]);models[label].append(RM.load_model(region,t["stem"],a,d))
    lim=LIM(d,n_eof=30,tau0=7)
    # Train-archive-only out-of-fold residual noise, including the extended 98-day horizon.
    d.pred_len=98
    tr=d.splits["train"].starts
    tr=tr[torch.as_tensor(d.dates.year.to_numpy(),device=d.device)[tr+97]<=2012]
    oldval=d.splits["val"].starts;d.splits["val"].starts=tr
    dp_fn=crossfit_dp(d,horizon=98)
    sig,rho=RM.fit_ar(dp_fn,d)
    d.pred_len=84;d.splits["val"].starts=oldval
    store={}
    for lag in (0,14):
        collected={k:[] for k in ("ModalCast","Point","DP_AR","LIM","Analog")}
        gen=torch.Generator(device=d.device).manual_seed(2026)
        for offset in range(0,len(starts),4):
            st=starts[offset:offset+4]-lag
            hist=d.observed_history(st,84)[...,reef]
            steps=[lag+h-1 for h in (28,56,84)]
            def event(fc):
                return RT.decode_events_from_traj(hist,fc[...,reef],d.mmm_t[reef],steps)["p_al1w"].cpu().numpy()
            for label in ("ModalCast","Point"):
                prob=[]
                for model in models[label]:
                    fc=RT.predict_98d_model(model,d,st,lag,16 if label=="ModalCast" else 1,gen,label=="ModalCast")
                    prob.append(event(fc))
                # Preserve each seed: score each 16-member forecast separately.
                collected[label].append(np.stack(prob,axis=1))
            fc=RT.predict_98d_dp_ar(d,st,lag,16,gen,sig[:84+lag],rho[:84+lag]);collected["DP_AR"].append(event(fc))
            fc=RT.predict_98d_lim(lim,d,st,lag,16,gen);collected["LIM"].append(event(fc))
            # Analog residuals use only historical training trajectories; extend each whole trajectory.
            horizon=84+lag;donor=d.analog_starts(st,16)
            last=int(np.flatnonzero(d.dates.year<=2012)[-1])-horizon+1
            donor=donor.clamp_max(last)
            db=d.background(donor.flatten()).reshape(len(st),16,1,d.N)
            x0=d.x[donor-1].unsqueeze(2)
            rr=cached_dp(horizon)
            histidx=donor[:,:,None]+torch.arange(horizon,device=d.device)
            residual=d.x[histidx]-(db+rr[None,None]*(x0-db))
            bg=d.background(st); x,_=d.batch(st)
            mean=bg+rr[None]*(x[:,-1:]-bg)
            fc=d.clim_at(st,length=horizon)[:,None]+(mean[:,None]+residual)*d.scale
            collected["Analog"].append(event(fc))
            print("CRW matched inference",region,"lag",lag,offset,"/",len(starts),flush=True)
        for label,rows in collected.items():store[f"lag{lag}_{label}"]=np.concatenate(rows)
    truth=np.full((len(ic),3,len(reef)),np.nan,np.float32);crw=np.full_like(truth,np.nan)
    targetdates=np.empty((len(ic),3),dtype="datetime64[D]")
    ctpos={day:i for i,day in enumerate(ct["dates"].astype("datetime64[D]").tolist())}
    probcrw=CW.p_alert1(zc["baa"])
    for j,i in enumerate(ic):
        for li,h in enumerate((28,56,84)):
            wk=int((issues[i]+np.timedelta64(h,"D")-zc["week1"][i]).astype(int)//7)
            target=zc["week1"][i]+np.timedelta64(7*wk+6,"D");targetdates[j,li]=target
            if not 0<=wk<20 or target.tolist() not in ctpos:continue
            shares=ct["al1_share"][ctpos[target.tolist()],crcols]
            truth[j,li]=np.where(np.isfinite(shares),shares>=.5,np.nan)
            crw[j,li]=probcrw[i,wk,crcols]
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,protocol_version=np.int64(2),seeds=np.array(SEEDS),
        issue_dates=issues[ic],target_dates=targetdates,truth=truth,crw=crw,**store)
    return path


def calibration(paths):
    rows=[]; audits=[]
    for li,lead in enumerate((28,56,84)):
        for lag in (0,14):
            pooled=[]
            model_columns=[(name,None,name) for name in
                ("DP_AR","LIM","Analog","CRW","CRW_isotonic","CRW_logistic","Climatology","Never_alert")]
            model_columns += [(name,seed,f"{name}_s{seed}")
                              for name in ("ModalCast","Point") for seed in SEEDS]
            for reg,path in zip(REGIONS,paths):
                z=np.load(path);n,r=z["truth"][:,li].shape
                assert int(z['protocol_version'])==2 and tuple(z['seeds'])==SEEDS
                item=dict(obs=z["truth"][:,li].ravel(),CRW=z["crw"][:,li].ravel(),
                    issue=np.repeat(z["issue_dates"],r),target=np.repeat(z["target_dates"][:,li],r),region=np.full(n*r,reg))
                for name in ("DP_AR","LIM","Analog"):
                    item[name]=z[f"lag{lag}_{name}"][:,li].ravel()
                for name in ("ModalCast","Point"):
                    values=z[f"lag{lag}_{name}"]
                    for si,seed in enumerate(SEEDS):
                        item[f"{name}_s{seed}"]=values[:,si,li].ravel()
                pooled.append(pd.DataFrame(item))
                z.close()
            f=pd.concat(pooled,ignore_index=True)
            f=f[np.isfinite(f.select_dtypes(include="number")).all(axis=1)].copy()
            f["year"]=pd.DatetimeIndex(f.issue).year
            for year in range(2018,2026):
                # Past verified outcomes only. The entire evaluation year remains held out.
                fit=f[(f.year<year)&(f.target<np.datetime64(f"{year}-01-01"))]
                test=f[f.year==year].copy()
                if fit.empty or test.empty:continue
                assert fit.target.max()<test.issue.min()
                p=fit.CRW.to_numpy();y=fit.obs.to_numpy()
                if len(np.unique(y))<2:
                    test["CRW_isotonic"]=test["CRW_logistic"]=(y.sum()+.5)/(len(y)+1)
                else:
                    iso=IsotonicRegression(out_of_bounds="clip").fit(p,y)
                    lr=LogisticRegression(C=1,max_iter=500).fit(np.log(np.clip(p,.001,.999)/(1-np.clip(p,.001,.999)))[:,None],y)
                    pp=test.CRW.to_numpy();test["CRW_isotonic"]=iso.predict(pp)
                    test["CRW_logistic"]=lr.predict_proba(np.log(np.clip(pp,.001,.999)/(1-np.clip(pp,.001,.999)))[:,None])[:,1]
                # Causal regional climatology from the same prior verification archive.
                freq=fit.groupby("region").obs.mean().to_dict()
                test["Climatology"]=test.region.map(freq)
                test["Never_alert"]=0.
                base=float(np.mean((test.Climatology-test.obs)**2))
                for name,seed,column in model_columns:
                    bs=float(np.mean((test[column]-test.obs)**2))
                    rows.append(dict(lead=lead,lag=lag,year=year,model=name,seed=seed,n=len(test),events=int(test.obs.sum()),
                        event_rate=float(test.obs.mean()),brier=bs,bss=1-bs/base if base>0 else None,climatology_brier=base))
                audits.append(dict(lead=lead,lag=lag,year=year,n_fit=len(fit),n_test=len(test),
                    latest_fit_outcome=str(fit.target.max()),earliest_test_issue=str(test.issue.min())))
    df=pd.DataFrame(rows);df.to_csv(OUT/"crw"/"bss_by_year.csv",index=False)
    aggregates=aggregate_brier_rows(rows)
    atomic(OUT/"crw"/"calibrated_comparison.json",dict(protocol_version=2,rows=aggregates,by_year=rows,causality_audits=audits,
        seed_aggregation="Compute scores per seed, then average scores; do not pool seed probabilities",
        evaluation_years=[2018,2025],calibration="expanding prior verified years; isotonic and fixed-C logistic reported",
        calibration_archive_limitation="CRW archive starts September 2015; two complete prior test years precede 2018 scoring",
        labels="CoralTemp native 5x5 pixel majority AL1 weekly maximum",utc=now()))


def run():
    paths=[trajectories(region) for region in REGIONS]
    calibration(paths)


if __name__=="__main__":run()
