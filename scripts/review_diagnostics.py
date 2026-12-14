#!/usr/bin/env python3
"""Paired inference, ecological checks and event-conditioned diagnostics."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/"cloud"))
from review_suite import OUT, PLAN, REGIONS, atomic, now
from review_pairwise import mean_seed_brier, equal_region_daily_difference
from tgrs_major_diagnostics import dm_hac, bh_fdr

OLD="eaai_itransformer_L84_S84_anom_crps_seed*_smd16_lr0.001_wd0_doNone_dm256"


def methods(region, phase="initial"):
    folder=ROOT/"exports"/region
    patterns={"ModalCast_original":f"rev_ens_{OLD}.npz", "DP_AR":"rev_ar_dampedpersist_S84.npz",
        "LIM":"rev_lim_S84.npz", "Gaussian_head":"rev_ens_eaai_itransformer*_gausshead_lr*.npz",
        "Point_iTransformer":"rev_pt_eaai_itransformer*_stress_seed*_lr0.001_wd0_doNone_dm256.npz",
        "MC_dropout":"review26_mcdrop_*.npz",
        "Encoder_perturbation":"rev_ens_eaai_itransformer*_tokn_lr*.npz",
        "TMDM":"rev_ens_eaai_itransformer*_tmdm_lr*.npz",
        "No_residual":"rev_ens_eaai_itransformer*_smd16_nores_lr*.npz",
        "No_coherent_forcing":"rev_ens_eaai_itransformer*_smd16_gaussnoise_lr*.npz"}
    for name in ("direct_emos","direct_qreg","emos_schaake","emos_ecc","analog_ens"):
        patterns[name] = f"rev_m3b_{name}_dp_cv31.npz" if phase=="final" else f"rev_m3b_{name}_dp.npz"
    out={name:sorted(folder.glob(pat)) for name,pat in patterns.items()}
    if phase=="final":
        for model in ("itransformer","dlinear","patchtst","piformer","timesnet","timemixer","softs"):
            out["Deep_Ensemble_"+model]=sorted(folder.glob(f"review26_deep5_{model}.npz"))
        plan=json.loads(PLAN.read_text(encoding="utf-8"))
        for task in plan["train"]:
            if task["region"]==region and task["dataset"]=="oisst" and task["variant"] in (
                "variance_norm","raw_control","mlp_residual","linear_residual","no_revin","no_residual",
                "no_revin_no_residual","gaussian_fairloss","encoder_fairloss","deepar_crps","mpsgcn_official_tiled",
                "basin_eof5","basin_eof10","point_control","no_revin_point"):
                p=ROOT/task["outputs"][-1]
                if p.exists():out.setdefault(task["variant"],[]).append(p)
        for name in ("time_permuted","space_permuted"):
            out[name]=sorted(folder.glob(f"review26_{name}_*.npz"))
    return {k:v for k,v in out.items() if v}


def read_group(paths, keys, preserve_seed_probs=False):
    rows=[]
    for p in paths:
        with np.load(p) as z:
            rows.append({k:z[k] for k in ("issue_dates","leads","reef_lat","reef_lon",*keys) if k in z})
    base=rows[0]
    for row in rows[1:]:
        for k in ("issue_dates","leads","reef_lat","reef_lon"):
            assert np.array_equal(base[k],row[k]), f"mismatched seed coordinates: {k}"
    result={k:base[k] for k in ("issue_dates","leads","reef_lat","reef_lon")}
    for k in keys:
        if all(k in r for r in rows):result[k]=np.mean([r[k] for r in rows],0)
        if preserve_seed_probs and k in ('p4','p8') and all(k in r for r in rows):
            result[k+'_by_seed']=np.stack([r[k] for r in rows],axis=0)
    result["n_seeds"]=len(paths)
    return result


def block_ci(delta, block, boot=2000, seed=2026):
    delta=np.asarray(delta,dtype=float)
    assert np.isfinite(delta).all()
    rng=np.random.default_rng(seed); n=len(delta); block=min(block,n)
    values=[]
    for start in range(0,boot,100):
        picks=rng.integers(0,n-block+1,size=(min(100,boot-start),(n+block-1)//block))
        ix=(picks[:,:,None]+np.arange(block)).reshape(len(picks),-1)[:,:n]
        values.extend(delta[ix].mean(1))
    values=np.asarray(values)
    return dict(block_days=block,delta=float(delta.mean()),ci95=np.quantile(values,[.025,.975]).tolist(),
        p_two_sided=float(min(1,2*(min(np.sum(values<=0),np.sum(values>=0))+1)/(boot+1))),n_boot=boot)


def statistics(phase):
    rows=[]; yearly=[]; missing=[];regional_series={}
    for region in REGIONS:
        groups=methods(region,phase)
        main="variance_norm" if phase=="final" else "ModalCast_original"
        if main not in groups:missing.append(region+"/"+main);continue
        keys=("dhw_crps","dhw_twcrps4","dhw_obs","p4","p8","area4_crps","area4_obs","area4_fc")
        a=read_group(groups[main],keys,preserve_seed_probs=True)
        for name,files in groups.items():
            if name==main:continue
            b=read_group(files,keys,preserve_seed_probs=True)
            dates,ia,ib=np.intersect1d(a["issue_dates"],b["issue_dates"],return_indices=True)
            if len(dates)<2 or not np.all(np.diff(dates.astype('datetime64[D]'))==np.timedelta64(1,'D')):
                missing.append(region+'/'+name+': no common contiguous daily series');continue
            assert np.array_equal(a["reef_lat"],b["reef_lat"]) and np.array_equal(a["reef_lon"],b["reef_lon"])
            assert np.allclose(a["dhw_obs"][ia],b["dhw_obs"][ib],atol=1e-4), "unequal observed targets"
            for li,lead in enumerate(a["leads"]):
                yr=pd.DatetimeIndex(dates+np.timedelta64(int(lead),"D")).year
                for score in ("CRPS","TWCRPS4","BS4","BS8","Area4_CRPS"):
                    if score=="CRPS":delta=(a["dhw_crps"][ia,li]-b["dhw_crps"][ib,li]).mean(-1)
                    elif score=="TWCRPS4":
                        if "dhw_twcrps4" not in a or "dhw_twcrps4" not in b:continue
                        delta=(a["dhw_twcrps4"][ia,li]-b["dhw_twcrps4"][ib,li]).mean(-1)
                    elif score=="Area4_CRPS":
                        if "area4_crps" not in a or "area4_crps" not in b:continue
                        delta=a["area4_crps"][ia,li]-b["area4_crps"][ib,li]
                    else:
                        th=4 if score=="BS4" else 8;key=f"p{th}"
                        if key+'_by_seed' not in a or key+'_by_seed' not in b:
                            missing.append(f'{region}/{name}/{lead}/{score}: missing seed probabilities');continue
                        obs=a["dhw_obs"][ia,li]>=th
                        da=mean_seed_brier(a[key+'_by_seed'][:,ia,li],obs)
                        db=mean_seed_brier(b[key+'_by_seed'][:,ib,li],obs)
                        delta=(da-db).mean(-1)
                    dm=dm_hac(delta,lag=max(84,int(lead)-1))
                    r=dict(region=region,lead=int(lead),score=score,main=main,comparator=name,
                        n_dates=len(dates),main_seeds=a["n_seeds"],comparator_seeds=b["n_seeds"],
                        dm=dm,bootstrap=[block_ci(delta,l) for l in (90,180,365)])
                    if name.startswith('Deep_Ensemble_'):
                        r['comparator_seed_note']='one ensemble of five trained models; not five independent ensembles'
                    rows.append(r)
                    regional_series.setdefault((name,int(lead),score),{})[region]=dict(
                        dates=dates,delta=delta,main_seeds=a['n_seeds'],comparator_seeds=b['n_seeds'])
                    yearly.append(dict(region=region,lead=int(lead),score=score,comparator=name,
                        delta_by_year={str(y):float(delta[yr==y].mean()) for y in sorted(set(yr))},
                        years_better=int(sum(delta[yr==y].mean()<0 for y in set(yr))),n_years=len(set(yr))))
    # Explicit multiple-testing families: all region/lead/comparator tests for each score.
    for score in ("CRPS","TWCRPS4","BS4","BS8","Area4_CRPS"):
        family=[r for r in rows if r["score"]==score]
        if not family:continue
        ps=[r["dm"]["p_val"] for r in family]
        for row,q in zip(family,bh_fdr(ps)):
            row["fdr_q"]=float(q);row["dm_mark"]="*" if q<.05 else "ns"
    aggregate=[];aggregate_yearly=[];aggregate_missing=[]
    for (name,lead,score),regional in sorted(regional_series.items()):
        try:
            dates,delta=equal_region_daily_difference(regional,REGIONS)
        except ValueError as exc:
            aggregate_missing.append(dict(comparator=name,lead=lead,score=score,reason=str(exc)))
            continue
        aggregate.append(dict(scope='four_region_mean',comparator=name,lead=lead,score=score,
            n_dates=len(dates),regions=list(REGIONS),
            main_seeds_by_region={reg:regional[reg]['main_seeds'] for reg in REGIONS},
            comparator_seeds_by_region={reg:regional[reg]['comparator_seeds'] for reg in REGIONS},
            bootstrap=[block_ci(delta,length) for length in (90,180,365)]))
        years=pd.DatetimeIndex(dates+np.timedelta64(lead,'D')).year
        aggregate_yearly.append(dict(comparator=name,lead=lead,score=score,
            delta_by_year={str(year):float(delta[years==year].mean()) for year in sorted(set(years))},
            years_better=int(sum(delta[years==year].mean()<0 for year in set(years))),n_years=len(set(years))))
    atomic(OUT/f"statistics_{phase}.json",dict(protocol_version=2,comparisons=rows,missing=missing,yearly=yearly,
        global_comparisons=aggregate,global_yearly=aggregate_yearly,global_missing=aggregate_missing,
        primary_block_days=180,sensitivity_block_days=[90,365],bootstrap_replicates=2000,
        regional_fdr_family='all region/lead/comparator tests within each metric',
        global_bootstrap='paired daily differences; seeds scored before averaging; regions equally weighted and resampled together',
        convention="negative delta favors ModalCast; ns=tested nonsignificant; n.t.=no paired loss available",
        bootstrap_seed=2026,utc=now()))
    pd.DataFrame([dict(region=y["region"],lead=y["lead"],score=y["score"],comparator=y["comparator"],year=k,delta=v)
        for y in yearly for k,v in y["delta_by_year"].items()]).to_csv(OUT/f"yearly_differences_{phase}.csv",index=False)
    pd.DataFrame([dict(scope='four_region_mean',lead=y['lead'],score=y['score'],
        comparator=y['comparator'],verification_year=k,delta=v)
        for y in aggregate_yearly for k,v in y['delta_by_year'].items()]).to_csv(
            OUT/f'yearly_global_differences_{phase}.csv',index=False)


def cluster_auc(frame, score_cols, nboot=2000):
    from auc_bootstrap import wauc
    y=frame.label.to_numpy(dtype=int)
    if len(np.unique(y))<2:return dict(n=len(y),events=int(y.sum()),state="one_class")
    clusters=(frame.region.astype(str)+"_"+frame.year.astype(str)).to_numpy()
    unique,inv=np.unique(clusters,return_inverse=True)
    rng=np.random.default_rng(2026)
    counts=rng.multinomial(len(unique),np.full(len(unique),1/len(unique)),size=nboot)
    W=counts[:,inv]
    result={};reps={}
    for key in score_cols:
        scores=frame[key].to_numpy(dtype=float)
        good=np.isfinite(scores)
        if len(np.unique(y[good]))<2:continue
        reps[key]=wauc(scores[good],y[good],W[:,good]);valid=np.isfinite(reps[key])
        result[key]=dict(n=int(good.sum()),auc=float(roc_auc_score(y[good],scores[good])),
            ci95=np.quantile(reps[key][valid],[.025,.975]).tolist(),n_boot_valid=int(valid.sum()))
    if "ModalCast" in result:
        for key in result:
            if key=="ModalCast":continue
            # Paired comparison always uses the exact same finite rows and cluster weights.
            good=np.isfinite(frame.ModalCast)&np.isfinite(frame[key])
            if len(np.unique(y[good]))<2:continue
            aa=wauc(frame.ModalCast.to_numpy()[good],y[good],W[:,good])
            bb=wauc(frame[key].to_numpy()[good],y[good],W[:,good]);valid=np.isfinite(aa-bb)
            if valid.any():result[key]["paired_delta_ci95"]=np.quantile((aa-bb)[valid],[.025,.975]).tolist()
    return dict(n=len(y),events=int(y.sum()),clusters=len(unique),models=result,
                positive_region_year_counts={str(k):int(v) for k,v in frame.loc[frame.label>0].groupby(["region","year"]).size().items()})


def ecology(phase):
    import auc_bootstrap as AB
    import crw_outlook as CW
    zc=np.load(ROOT/"results/crw/crw_baa.npz",allow_pickle=True)
    crw_prob=CW.p_alert1(zc["baa"])
    crw_issues=zc["ic_dates"].astype("datetime64[D]")+np.timedelta64(6,"D")
    all_records=[]
    for threshold in (0,10,20,30):
        surveys=AB.load_surveys(threshold)
        if threshold in (10,20):surveys["label"]=(surveys.bleaching_percent>=threshold).astype(int)
        for region in REGIONS:
            methods_reg=methods(region,phase)
            main="variance_norm" if phase=="final" else "ModalCast_original"
            if main not in methods_reg:continue
            loaded={k:read_group(v,("p4","dhw_obs","dhw_fc")) for k,v in methods_reg.items()
                    if k in (main,"DP_AR","LIM","analog_ens","Point_iTransformer","point_control")}
            a=loaded[main];s=AB.region_surveys(surveys,a["reef_lat"],a["reef_lon"])
            dates=a["issue_dates"].astype("datetime64[D]")
            coord=lambda la,lo:(round(float(la),3),round(float(lo),3))
            crcols={coord(la,lo):j for j,(la,lo) in enumerate(zip(zc["lat"],zc["lon"])) if zc["region"][j]==region}
            for li,lead in enumerate(a["leads"]):
                for _,q in s.iterrows():
                    sd=np.datetime64(q.date,"D");issue=sd-np.timedelta64(int(lead),"D");i=np.searchsorted(dates,issue)
                    if i>=len(dates) or abs(int((dates[i]-issue).astype(int)))>3:continue
                    rec=dict(threshold=threshold,lead=int(lead),region=region,year=int(q.year),site=str(q.site),
                        date=str(sd),label=int(q.label),survey_id=str(q.survey_id),
                        ModalCast=float(a["p4"][i,li,q.cell]),Observed_DHW=float(a["dhw_obs"][i,li,q.cell]))
                    for name,b in loaded.items():
                        if name==main:continue
                        j=np.searchsorted(b["issue_dates"],dates[i])
                        score_key="dhw_fc" if name in ("Point_iTransformer","point_control") else "p4"
                        rec[name]=float(b[score_key][j,li,q.cell]) if j<len(b["issue_dates"]) and b["issue_dates"][j]==dates[i] else np.nan
                    col=crcols.get(coord(a["reef_lat"][q.cell],a["reef_lon"][q.cell]))
                    ci=int(np.argmin(np.abs((sd-crw_issues).astype(int)-int(lead))))
                    wk=int((sd-zc["week1"][ci]).astype(int)//7)
                    rec["CRW"]=float(crw_prob[ci,wk,col]) if col is not None and abs(int((sd-crw_issues[ci]).astype(int))-int(lead))<=3 and 0<=wk<20 else np.nan
                    all_records.append(rec)
    frame=pd.DataFrame(all_records);frame.to_csv(OUT/f"ecology_matches_{phase}.csv",index=False)
    results=[]
    if frame.empty:atomic(OUT/f"ecology_{phase}.json",dict(state="no_matches"));return
    for (threshold,lead),sub in frame.groupby(["threshold","lead"]):
        dedup=[]
        for _,site in sub.sort_values("date").groupby(["region","site"]):
            last=None
            for idx,row in site.iterrows():
                date=np.datetime64(row.date,"D")
                if last is None or int((date-last).astype(int))>=lead:dedup.append(idx);last=date
        cols=[k for k in ("ModalCast","Observed_DHW","DP_AR","LIM","analog_ens","Point_iTransformer","point_control","CRW") if k in sub]
        results.append(dict(threshold=int(threshold),lead=int(lead),primary=cluster_auc(sub.loc[dedup],cols),
                            sensitivity_all_surveys=cluster_auc(sub,cols),dedup_rule="greedy chronological site spacing >= lead days"))
    atomic(OUT/f"ecology_{phase}.json",dict(results=results,cluster_unit="region-year",utc=now()))


def events(phase):
    rows=[];episode_rows=[]
    for region in REGIONS:
        groups=methods(region,phase);main="variance_norm" if phase=="final" else "ModalCast_original"
        if main not in groups:continue
        a=read_group(groups[main],("dhw_obs","p4","dhw_crps"))
        source=np.load(ROOT/f"data/processed/{region}_025.npz")
        from coral.heat import dhw
        lat,lon=source["lat"],source["lon"]
        iy=np.abs(lat[:,None]-a["reef_lat"]).argmin(0);ix=np.abs(lon[:,None]-a["reef_lon"]).argmin(0)
        observed=dhw(source["sst"][:,iy,ix]-source["mmm"][iy,ix])
        area=(observed>=4).mean(1);dates=source["dates"].astype("datetime64[D]")
        pos=np.searchsorted(dates,a["issue_dates"].astype("datetime64[D]"))
        # Only issues with a truly observed regional outbreak in the following 84 days.
        future=np.array([area[i+1:i+85].max() for i in pos]);eligible=(area[pos]<.15)&(future>=.15)
        active=(area>=.15)&(dates>=np.datetime64("2016-01-01"))&(dates<=np.datetime64("2025-12-31"))
        active_ix=np.flatnonzero(active)
        episodes=[]
        if len(active_ix):
            cuts=np.flatnonzero(np.diff(active_ix)>45)+1
            episodes=[(g[0],g[-1]) for g in np.split(active_ix,cuts)]
        for name,files in groups.items():
            z=read_group(files,("dhw_obs","dhw_crps","p4"))
            common,ia,ib=np.intersect1d(a["issue_dates"],z["issue_dates"],return_indices=True)
            pick=eligible[ia]
            if not pick.any():continue
            for li,lead in enumerate(z["leads"]):
                ob=z["dhw_obs"][ib,li];pp=z["p4"][ib,li]
                rows.append(dict(region=region,model=name,lead=int(lead),n_issues=int(pick.sum()),
                    fraction=float(pick.mean()),crps=float(z["dhw_crps"][ib,li][pick].mean()),
                    brier=float(((pp[pick]-(ob[pick]>=4))**2).mean()),
                    selection="issue area <15%; observed area >=15% at least once within 84 future days; conditional diagnostic"))
                regprob=pp.mean(-1);hits=[]
                issue_dates=z["issue_dates"][ib].astype("datetime64[D]")
                for lo,hi in episodes:
                    target=issue_dates+np.timedelta64(int(lead),"D")
                    before=(issue_dates<dates[lo])&(target>=dates[lo])&(target<=dates[min(hi,lo+28)])
                    hits.append(bool(np.any(regprob[before]>=.15)))
                if hits:
                    from scipy.stats import binomtest
                    ci=binomtest(sum(hits),len(hits)).proportion_ci(method="wilson")
                    predicted=regprob>=.15;target_area=(ob>=4).mean(-1)>=.15
                    far=float(np.sum(predicted&~target_area)/max(1,np.sum(predicted)))
                    episode_rows.append(dict(region=region,model=name,lead=int(lead),n_episodes=len(hits),
                        detected=sum(hits),pod=float(np.mean(hits)),pod_ci95=[float(ci.low),float(ci.high)],
                        false_alarm_ratio=far,probability_threshold=.15,
                        definition="area>=15%; gaps<=45 days merged; detection before onset targeting first 28 event days"))
    atomic(OUT/f"outbreak_subset_{phase}.json",dict(rows=rows,event_detection=episode_rows,
        far_definition="false alarm ratio = false predicted issues / all predicted issues",utc=now()))


def summary(phase):
    plan=json.loads(PLAN.read_text(encoding="utf-8"));rows=[];missing=[]
    for task in plan["train"]+plan["cross"]:
        p=ROOT/task["outputs"][-1]
        if not p.exists():missing.append(task["stem"]);continue
        with np.load(p) as z:
            for li,lead in enumerate(z["leads"]):
                obs=z["dhw_obs"][:,li];fc=z["dhw_fc"][:,li];sd=z["dhw_sd"][:,li]
                rmse=float(np.sqrt(np.mean((fc-obs)**2)));m=int(z["n_members"])
                row=dict(region=task["region"],variant=task["variant"],dataset=task["dataset"],seed=task["seed"],
                    lead=int(lead),n_issues=len(obs),crps=float(z["dhw_crps"][:,li].mean()),
                    brier4=float(np.mean((z["p4"][:,li]-(obs>=4))**2)),
                    sst_rmse=float(np.sqrt(np.nanmean(z["sst_se"]))),
                    area_crps=float(z["area4_crps"][:,li].mean()),
                    ssr=float(np.sqrt(np.mean(sd**2))/max(rmse,1e-12)),finite_ensemble_factor=float(np.sqrt((m+1)/m)))
                row["ssr_corrected"]=row["ssr"]*row["finite_ensemble_factor"]
                if "dhw_twcrps4" in z:row["twcrps4"]=float(z["dhw_twcrps4"][:,li].mean())
                if "area4_sd" in z:
                    area_rmse=float(np.sqrt(np.mean((z["area4_fc"][:,li]-z["area4_obs"][:,li])**2)))
                    row["area_ssr"]=float(np.sqrt(np.mean(z["area4_sd"][:,li]**2))/max(area_rmse,1e-12))
                rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/f"metrics_{phase}.csv",index=False)
    atomic(OUT/f"completion_{phase}.json",dict(completed_exports=len(rows)//3,total_tasks=len(plan["train"])+len(plan["cross"]),
        missing=missing,utc=now(),state="complete" if not missing else "incomplete"))
    if phase=="final":
        required=["spatial_spectra.json","l4_propagation.json","cross_product.json","neural_references.json",
            "permutation.json","product_break_2016.json","crw/calibrated_comparison.json"]
        required += [f"postproc31/postproc_{r}_dp_cv31.json" for r in REGIONS]
        absent=[f for f in required if not (OUT/f).exists()]
        if missing or absent:raise RuntimeError(f"campaign incomplete: {len(missing)} model exports missing; missing branches={absent}")


def basin_mask(phase):
    from scipy.ndimage import label
    src=np.load(ROOT/"data/processed/CAR_025.npz")
    components,n=label(src["ocean"])
    iy=int(np.argmin(abs(src["lat"]-18)));ix=int(np.argmin(abs(src["lon"]+75)))
    atlantic=components==components[iy,ix];assert components[iy,ix]>0
    rows=[]
    for name,files in methods("CAR",phase).items():
        z=read_group(files,("dhw_crps","p4","dhw_obs"))
        iy=np.abs(src["lat"][:,None]-z["reef_lat"]).argmin(0);ix=np.abs(src["lon"][:,None]-z["reef_lon"]).argmin(0)
        keep=atlantic[iy,ix]
        for li,lead in enumerate(z["leads"]):
            rows.append(dict(model=name,lead=int(lead),reef_cells_before=len(keep),reef_cells_after=int(keep.sum()),
                crps_original=float(z["dhw_crps"][:,li].mean()),crps_masked=float(z["dhw_crps"][:,li,keep].mean())))
    atomic(OUT/f"caribbean_mask_{phase}.json",dict(rows=rows,connectivity="4-neighbor ocean component containing 18N 75W",utc=now()))


def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["all","statistics","ecology","events","spectra","l4","crw","cross","permutation","neural_references"])
    p.add_argument("--phase",choices=["initial","final"],default="final");a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if a.mode in ("spectra","l4","cross","permutation","neural_references"):
        import review_inference as I
        getattr(I,a.mode)();return
    if a.mode=="crw":
        from review_crw import run
        run();return
    funcs={"statistics":statistics,"ecology":ecology,"events":events,"summary":summary,"basin_mask":basin_mask}
    errors=[]
    for key,fn in funcs.items():
        if a.mode not in ("all",key):continue
        try:fn(a.phase)
        except Exception as exc:
            import traceback
            errors.append(dict(task=key,error=traceback.format_exc()));print(traceback.format_exc(),flush=True)
    atomic(OUT/f"diagnostics_{a.phase}_receipt.json",dict(utc=now(),state="failed" if errors else "complete",errors=errors))
    if errors:raise RuntimeError("diagnostics have failed; see receipt")
    import subprocess
    subprocess.run([sys.executable,"scripts/review_figures.py",a.phase],cwd=ROOT,check=True)


if __name__=="__main__":main()
