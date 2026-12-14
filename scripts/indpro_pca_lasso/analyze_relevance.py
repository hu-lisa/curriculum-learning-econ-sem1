"""Audit the matched economic relevance experiment and summarize paired errors."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from analyze_patchtst import evaluate, summary
from patchtst_design import controls
from relevance_design import (OUT, P, CSV, ROOT, SWEEP, FIXED, LABELS, BLOCKS, SEEDS,
                              FIELDS, SWAP, TOL, inputs, load_fredmd_vintage, statistics)
from target_relevance import forecast, TWIN, study_scores

CONTRASTS = [("high","low"),("high","middle"),("middle","low"),
             ("middle","no_lasso"),("stronger","weaker")]
REFERENCE = ["random","unrestricted","cap_40","cap_50","target_only"]
SPLITS = {"validation":480,"test":516}
KEYS = ["condition","pair","seed","split"]
METRICS = ["mse","mae","forecast_rms","sensitivity","abs_sensitivity"]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def historical_factors():
    """Check whether one PC is specific to the primary cutoff, using pre-2020 data."""
    from pca_decomposition import decompose_auxiliary_series, _weighted_correlation
    out=[]
    d=load_fredmd_vintage(CSV,through=P["train_end"]).loc[P["train_start"]:]
    for yr in range(1998,2020,3):
        end=f"{yr}-12"
        part=d.loc[:end]
        pc=decompose_auxiliary_series(CSV,"INDPRO",train_start=P["train_start"],train_end=end)
        load=pc.common.std(ddof=0)/part[pc.common.columns].std(ddof=0)
        common=pc.common.values
        values=part.INDPRO.to_numpy()
        score=np.mean([_weighted_correlation(common[:-h],values[h:],load.values) for h in (1,2,3)],axis=0)
        mult=np.mean([abs(pc.factors.iloc[:,0].corr(pc.target.shift(-h))) for h in (1,2,3)])
        out.append(dict(cutoff=end,n_features=len(load),months=len(part),n_components=pc.factors.shape[1],
                        pc1_variance=float(pc.explained_variance_ratio.iloc[0]),
                        multiplier=mult,maximum_absolute_gap=float(abs(score-load.values*mult).max()),
                        rank_identical=np.array_equal(np.argsort(score),np.argsort(load.values))))
    return pd.DataFrame(out)


def audit_design():
    names,common,ac,corr=inputs()
    lookup={n:k for k,n in enumerate(names)}
    scores=pd.read_csv(OUT/"candidate_relevance.csv",index_col=0)
    np.testing.assert_allclose(scores.loc[names,"common"],common,rtol=0,atol=1e-12)
    np.testing.assert_allclose(scores.gain.rank(pct=True),scores.gain_rank,rtol=0,atol=1e-12)
    groups={}
    records=[]
    hashes={}
    for filename,folder in [("design.json","fits"),("target_design.json","target_fits")]:
        file=OUT/filename
        plan=json.loads(file.read_text())
        hashes[folder]=sha(file.read_bytes())
        assert plan["protocol"]==P and plan["seeds"]==SEEDS and plan["blocks"]==BLOCKS
        for row in plan["pools"]:
            block,label,pool=row["block"],row["condition"],row["series"]
            assert len(set(pool))==len(pool)==15 and "INDPRO" not in pool
            assert pool[:13]==sorted(pool[:13])
            if label=="no_lasso":
                assert not set(pool)&set(FIXED)
            else:
                assert pool[-2:]==FIXED
            ids=np.array([lookup[k] for k in pool])
            aux=statistics(ids[None,:],common,ac,corr)[0]
            np.testing.assert_allclose(aux,[row[k] for k in FIELDS],atol=1.e-12,rtol=0)
            groups[block,label]=row
            records.append(dict(pair=block,condition=label,**dict(zip(FIELDS,aux)),
                                gain_rank=scores.loc[pool,"gain_rank"].mean(),
                                mean_gain=scores.loc[pool,"gain"].mean(),
                                positive_count=int((scores.loc[pool,"gain"]>0).sum()),
                                lasso=len(set(pool)&set(FIXED)),series=json.dumps(pool)))
    assert len(groups)==BLOCKS*5==len({tuple(sorted(r["series"])) for r in groups.values()})
    pools=pd.DataFrame(records).set_index(["pair","condition"])
    linked={}
    for i in range(1,BLOCKS+1):
        match=pools.loc[i]
        a=match.loc[list(LABELS),FIELDS].to_numpy()
        assert a[0,0]<.070 and .09<a[1,0]<.10 and a[2,0]>.120
        assert (np.ptp(a[:3,1:],axis=0)<=TOL+1.e-12).all()
        assert (abs(a[3]-a[1])<=SWAP+1.e-12).all()
        assert groups[i,"middle"]["series"][:13]==groups[i,"no_lasso"]["series"][:13]
        x=groups[i,"counterpart"]
        anchor=x["anchor"]
        assert anchor in LABELS[:3]
        b=match.loc[[anchor,"counterpart"],FIELDS].to_numpy()
        assert (abs(b[0]-b[1])<=TWIN+1.e-12).all()
        orig=match.loc[anchor,"gain_rank"]
        new=match.loc["counterpart","gain_rank"]
        np.testing.assert_allclose([orig,new],[x["anchor_gain_rank"],x["counterpart_gain_rank"]],atol=1.e-12)
        assert abs(orig-new)>.075
        linked[i]={anchor:"stronger" if orig>new else "weaker",
                   "counterpart":"weaker" if orig>new else "stronger"}
    return groups,pools.reset_index(),linked,hashes,scores


def labels(frame,linked):
    """Project the reused anchor from each block into the predictive comparison."""
    left=frame.loc[frame.condition.ne("counterpart")].copy()
    loc={(i,k):v for i,items in linked.items() for k,v in items.items()}
    roles=pd.Series([loc.get(key) for key in zip(frame.pair,frame.condition)],index=frame.index,dtype=object)
    right=frame.loc[roles.notna()].copy()
    right["condition"]=roles[roles.notna()]
    return pd.concat([left,right],ignore_index=True)


def read_results(groups,hashes,panel,n,include_target):
    train=panel.loc[:P["train_end"]]
    ids={name:k+1 for k,name in enumerate(sorted(c for c in train if c!="INDPRO" and train[c].notna().all()))}
    frames,allfits,horizon,checks=[],[],[],[]
    initials=set()
    for seed in SEEDS:
        init=set()
        origin_plan=None
        source=[(OUT/"fits"/str(seed),list(LABELS),n,"fits")]
        if include_target:
            source.append((OUT/"target_fits"/str(seed),["counterpart"],n,"target_fits"))
        source.append((ROOT/"results"/"patchtst"/"fits"/str(seed),REFERENCE,0,"reference"))
        for folder,conditions,blocks,kind in source:
            config=json.loads((folder/"settings.json").read_text())
            assert config["protocol"]==P and config["seed"]==seed and config["threads"]==1
            assert config["device"]=="cpu" and config["packages"]["basicts"]=="1.1.0"
            assert abs(config["training_mean"]-train.INDPRO.mean())<1.e-13
            assert abs(config["training_scale"]-train.INDPRO.std(ddof=0))<1.e-13
            if kind!="reference":
                assert config["design_sha256"]==hashes[kind] and config["slot_order"]=="as_listed"
            with np.load(folder/"plan.npz") as batch:
                s,aux=batch["samples"],batch["aux"]
            assert config["plan_sha256"]==sha(s.tobytes())
            assert s.shape==(500,32,2) and aux.sum()==300
            assert (s[~aux,:,0]==0).all() and (np.bincount(s[aux,:,0].ravel())==640).all()
            assert 24<=s[:,:,1].min()<=s[:,:,1].max()<=477
            if origin_plan is None:
                origin_plan=(s,aux,config["packages"])
            assert np.array_equal(origin_plan[0],s) and np.array_equal(origin_plan[1],aux)
            assert origin_plan[2]==config["packages"]
            for pair in (range(1,blocks+1) if blocks else [0]):
                for name in conditions:
                    rec=json.loads((folder/f"{pair:03d}_{name}.json").read_text())
                    pool=groups[pair,name]["series"] if pair else controls(seed)[name]
                    assert (rec["condition"],rec["pair"],rec["seed"],rec["pool"])==(name,pair,seed,pool)
                    init.add(rec["initial_sha256"])
                    arranged=pool if pair else sorted(pool)
                    mapping=np.array([ids[k] for k in arranged] or [0]*15)
                    plan=s.copy()
                    plan[aux,:,0]=mapping[s[aux,:,0]]
                    assert sha(plan.tobytes())==rec["samples_sha256"]
                    assert rec["optimizer_updates"]==500
                    assert (rec["target_updates"],rec["auxiliary_updates"])==((200,300) if pool else (500,0))
                    checks.append(dict(condition=name,pair=pair,seed=seed,seconds=rec["seconds"],
                                       samples=rec["samples_sha256"],initial=rec["initial_sha256"]))
                    for split,start in SPLITS.items():
                        frame,full,per_h=evaluate(rec,split,panel.INDPRO,start)
                        for k in ["mse","mae"]:
                            assert np.isclose(full[k],full["runner_"+k],rtol=2.e-6,atol=1.e-12)
                        assert np.isfinite(frame.sensitivity).all()
                        frames.append(frame)
                        allfits.append(full)
                        horizon.extend(per_h)
        assert len(init)==1
        initials.update(init)
    assert len(initials)==len(SEEDS)
    for f in frames[:2]:
        zero=f.copy()
        zero["condition"],zero["pair"],zero["seed"]="zero",0,-1
        zero["prediction"],zero["sensitivity"],zero["error"]=0.,0.,-zero.actual
        data=zero.iloc[0][KEYS].to_dict()
        frames.append(zero)
        allfits.append(dict(**data,**summary(zero)))
        horizon.extend(dict(**data,horizon=k,**summary(v)) for k,v in zero.groupby("horizon"))
    assert len(frames)==2*(len(checks)+1)
    return (pd.concat(frames,ignore_index=True),pd.DataFrame(allfits),pd.DataFrame(horizon),
            pd.DataFrame(checks))

def contrasts(data,predictions,pairs):
    rng=np.random.default_rng(72045)
    boot=((rng.integers(0,34,(10000,6,1))+np.arange(6))%34).reshape(10000,36)[:,:34]
    comparisons,delta,dates=[],[],[]
    for k,l in pairs:
        name=k+"_minus_"+l
        for split in SPLITS:
            rows=data[data.split==split]
            diffs=[]
            for label in [k,l]:
                ours=rows[rows.condition==label].set_index(["pair","seed","horizon"])[METRICS].sort_index()
                diffs.append(ours)
            a,b=diffs
            assert a.index.equals(b.index) and not a.index.has_duplicates
            d=a-b
            delta.append(d.reset_index().assign(contrast=name,split=split))
            pred=predictions[predictions.split==split]
            per_origin=[]
            for label in [k,l]:
                f=pred[pred.condition==label]
                per_origin.append(f.assign(mse=f.error**2,mae=f.error.abs()).groupby("origin")[["mse","mae"]].mean())
            org=per_origin[0]-per_origin[1]
            assert len(org)==34
            dates.append(org.reset_index().assign(contrast=name,split=split))
            for h,ds in d.groupby(level="horizon"):
                for metric in METRICS:
                    x=ds[metric]
                    first=a.xs(h,level="horizon")[metric].mean()
                    second=b.xs(h,level="horizon")[metric].mean()
                    means=x.groupby(level="pair").mean()
                    seeds=x.groupby(level="seed").mean()
                    row=dict(contrast=name,split=split,horizon=h,metric=metric,
                             first_mean=first,second_mean=second,difference=x.mean(),
                             percent=100*(first/second-1) if second else np.nan,
                             comparisons=len(x),first_lower=(x<0).sum(),ties=(x==0).sum(),
                             blocks_lower=(means<0).sum(),blocks=len(means),seeds_lower=(seeds<0).sum(),
                             median_block_gap=means.median(),max_block_gap=means.max(),min_block_gap=means.min())
                    if h==0 and metric in ["mse","mae"]:
                        v=org[metric].values
                        assert abs(v.mean()-x.mean())<1.e-10
                        sampled=v[boot].mean(1)
                        drop3=(v.sum()-np.convolve(v,np.ones(3),mode="valid"))/31
                        q=np.quantile(sampled,[.025,.975])
                        row.update(origins_lower=(v<0).sum(),resample_low=q[0],resample_high=q[1],
                                   omit3_low=drop3.min(),omit3_high=drop3.max())
                    comparisons.append(row)
    return pd.DataFrame(comparisons),pd.concat(delta,ignore_index=True),pd.concat(dates,ignore_index=True)


def direct_forecasts(panel,scores,balanced):
    """A diagnostic for the scoring model. Each X is a separate forecast.
    Optimizer budgets apply only to PatchTST. No neural forecasts enter here.
    """
    y=panel.INDPRO.values
    x=panel[scores.index].values
    records=[]
    for split,start in SPLITS.items():
        origins=np.arange(start,start+34)-1
        data=forecast(y,x,479,origins)
        for h,(base,pred,actual) in enumerate(data,1):
            sq=(pred-actual[:,None])**2
            ab=abs(pred-actual[:,None])
            for j,series in enumerate(scores.index):
                records.append(dict(split=split,horizon=h,series=series,mse=sq[:,j].mean(),mae=ab[:,j].mean(),
                                base_mse=np.mean((base-actual)**2),base_mae=np.mean(abs(base-actual)),
                                missing=int((~np.isfinite(x[origins,j])).sum())))
    standalone=pd.DataFrame(records)
    grouped=[]
    for (split,h),frame in standalone.groupby(["split","horizon"]):
        sel=frame.set_index("series")
        for r in balanced.itertuples():
            vals=sel.loc[json.loads(r.series)]
            grouped.append(dict(condition=r.condition,pair=r.pair,split=split,horizon=h,
                                **vals[["mse","mae","base_mse","base_mae"]].mean().to_dict()))
    return standalone,pd.DataFrame(grouped)


def robustness(viewed,balanced,comparisons,scores):
    """Check sensitivity to one extreme training score and to single blocks."""
    worst=scores.gain.idxmin()
    pooled=balanced.set_index(["pair","condition"]).series.map(json.loads)
    results=[]
    for a,b in comparisons:
        ok=[j for j in balanced.pair.unique()
            if worst not in pooled.loc[(j,a)] and worst not in pooled.loc[(j,b)]]
        for split in SPLITS:
            q=viewed[(viewed.split==split)&(viewed.horizon==0)]
            for metric in ["mse","mae"]:
                x=q[q.condition==a].groupby("pair")[metric].mean()
                y=q[q.condition==b].groupby("pair")[metric].mean()
                assert x.index.equals(y.index)
                leave=100*((x.sum()-x)/(y.sum()-y)-1)
                results.append(dict(contrast=a+"_minus_"+b,split=split,metric=metric,
                                    exclude_worst=worst,blocks_retained=len(ok),
                                    exclusion_pct=100*(x.loc[ok].mean()/y.loc[ok].mean()-1),
                                    leave_one_block_min_pct=leave.min(),leave_one_block_max_pct=leave.max()))
    return pd.DataFrame(results)


def run(n,include_target,output):
    assert 1<=n<=BLOCKS
    groups,pools,links,hashes,scores=audit_design()
    used=links if include_target else {}
    selected=pools[pools.pair.le(n)]
    balanced=labels(selected,used)
    panel=load_fredmd_vintage(CSV,through=P["test_end"]).loc[P["train_start"]:]
    z,f,h,checks=read_results(groups,hashes,panel,n,include_target)
    stats=pd.concat([f.assign(horizon=0),h],ignore_index=True)
    viewed=labels(stats,used)
    main=labels(z,used)
    pairs=CONTRASTS if include_target else CONTRASTS[:-1]
    comp,diff,org=contrasts(viewed,main,pairs)
    means=viewed.groupby(["split","condition","horizon"])[METRICS].mean().reset_index()
    full=means.query("horizon==0")
    stand,one=direct_forecasts(panel,scores,balanced)
    fit_means=one.groupby(["condition","split"])[["mse","mae","base_mse","base_mae"]].mean().reset_index()
    fit_means["direct_gain_pct"]=100*(1-fit_means.mse/fit_means.base_mse)
    years=main.assign(year=main.month.str[:4],mse=main.error**2,mae=main.error.abs()).groupby(
        ["split","condition","year"])[["mse","mae"]].mean().reset_index()
    validation=main[main.split=="validation"]
    extra=[]
    # Post-hoc stress checks on validation only. Preserve whole 3-month forecasts.
    for cut,start,end in [("spring_2020","2020-03","2020-06"),("all_2020","2020-01","2020-12")]:
        drop=validation.loc[validation.month.between(start,end),"origin"].unique()
        kept=validation[~validation.origin.isin(drop)]
        assert kept.origin.nunique()==34-len(drop)
        results=kept.assign(mse=kept.error**2,mae=kept.error.abs()).groupby("condition")[["mse","mae"]].mean()
        for a,b in pairs:
            for k in ["mse","mae"]:
                first,second=results.at[a,k],results.at[b,k]
                extra.append(dict(contrast=a+"_minus_"+b,metric=k,excluded=cut,origins_kept=34-len(drop),
                                  first=first,second=second,percent=100*(first/second-1)))
    tables=dict(pool_composition=balanced,fit_audit=checks,means=full,by_fit=stats,horizon_means=means[means.horizon.ne(0)],
               historical_factors=historical_factors(),
               paired_gaps=diff,contrasts=comp,origin_gaps=org,yearly=years,
               robustness=robustness(viewed,balanced,pairs,scores),
               validation_exclusions=pd.DataFrame(extra),
               balance=balanced.groupby("condition")[FIELDS+["gain_rank","mean_gain","positive_count","lasso"]].mean().reset_index(),
               direct_indicators=stand,direct_by_pool=one,direct_means=fit_means)
    for axis in ["pair","seed"]:
        tables["gaps_by_"+axis]=diff.groupby(["contrast","split","horizon",axis])[METRICS].mean().reset_index()
    output.mkdir(exist_ok=True,parents=True)
    for name,x in tables.items():
        x.to_csv(output/(name+".csv"),index=False)
    z.to_csv(output/"predictions.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    print("Checked",len(checks[checks.pair.gt(0)]),"new fits,",len(checks[checks.pair.eq(0)]),"reference fits, and a zero forecast.")
    print(full[["split","condition","mse","mae","forecast_rms"]].to_string(index=False,float_format=lambda x:f"{x:.9f}"))
    print(comp.query("horizon==0 and metric in ['mse','mae']")[
          ["contrast","split","metric","percent","first_lower","blocks_lower","seeds_lower","origins_lower"]].round(4).to_string(index=False))
    print(tables["balance"].round(5).to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--primary-only",action="store_true")
    parser.add_argument("--blocks",type=int,default=BLOCKS)
    args=parser.parse_args()
    with threadpool_limits(1):
        run(args.blocks,not args.primary_only,OUT if args.blocks==BLOCKS and not args.primary_only
            else OUT/"interim"/str(args.blocks))
