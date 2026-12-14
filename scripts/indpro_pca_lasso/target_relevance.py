"""Audit PC1, measure target-specific relevance, and match new comparison pools."""
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from pca_decomposition import decompose_auxiliary_series, load_fredmd_vintage
from relevance_design import OUT, P, CSV, FIXED, SWEEP, FIELDS, BLOCKS, SEEDS, inputs, draw, statistics

TWIN = np.array([.002,.008,.020,.020,.004,.025,.075])


def forecast(y,x,cutoff,origins):
    """At cutoff, fit one direct regression per horizon and each auxiliary.
    Frisch-Waugh-Lovell gives all single-X fits without stacking regressions.
    """
    assert origins.min()>=cutoff and origins.max()+3<len(y)
    design=np.column_stack([np.ones(len(y)),y,np.roll(y,1),np.roll(y,2)])
    out=[]
    for h in [1,2,3]:
        idx=np.arange(2,cutoff-h+1)
        assert idx.max()+h<=cutoff
        base=design[idx]
        response=y[idx+h]
        X=x[idx]
        mu,sd=X.mean(0),X.std(0)
        xs=(X-mu)/np.where(sd>0,sd,1.)
        beta=np.linalg.lstsq(base,response,rcond=None)[0]
        gamma=np.linalg.lstsq(base,xs,rcond=None)[0]
        rx=xs-base@gamma
        ry=response-base@beta
        den=(rx**2).sum(0)
        weight=np.divide(rx.T@ry,den,out=np.zeros_like(den),where=den>1.e-10)
        pred=design[origins]@beta
        new=(x[origins]-mu)/np.where(sd>0,sd,1.)
        extra=(new-design[origins]@gamma)*weight
        extra[~np.isfinite(new)]=0.
        expanded=pred[:,None]+extra
        for j in (0,len(weight)//2,len(weight)-1):
            if den[j]>1.e-10 and np.isfinite(new[:,j]).all():
                b=np.linalg.lstsq(np.column_stack([base,xs[:,j]]),response,rcond=None)[0]
                check=np.column_stack([design[origins],new[:,j]])@b
                np.testing.assert_allclose(check,expanded[:,j],atol=1.e-12,rtol=1.e-8)
        out.append((pred,expanded,y[origins+h]))
    return out


def study_scores(names,common,ac):
    d=load_fredmd_vintage(CSV,through=P["train_end"]).loc[P["train_start"]:]
    assert len(d)==480
    y,x=d.INDPRO.values,d[names].values
    assert np.isfinite(x).all()
    pca=decompose_auxiliary_series(CSV,"INDPRO",train_start=P["train_start"],train_end=P["train_end"])
    assert pca.factors.shape[1]==1
    f=pca.factors.iloc[:,0]
    ratios=pca.common[names].std().values/x.std(0,ddof=1)
    correlations=np.array([abs(f.corr(d.INDPRO.shift(-h))) for h in [1,2,3]])
    score=ratios*correlations.mean()
    np.testing.assert_allclose(score,common,atol=1.e-12,rtol=1.e-10)
    np.testing.assert_array_equal(np.argsort(common),np.argsort(ratios))
    base=np.zeros(3)
    plus=np.zeros((3,len(names)))
    audit=[]
    for cutoff in range(239,479,12):
        # First origin Dec 1999, last Sep 2019. All future labels in training.
        origins=np.arange(cutoff,min(cutoff+12,len(d)-3))
        rows=forecast(y,x,cutoff,origins)
        audit.append(dict(train_through=d.index[cutoff].strftime("%Y-%m"),origins=len(origins),
                          first_origin=d.index[origins[0]].strftime("%Y-%m"),
                          latest_outcome=d.index[origins[-1]+3].strftime("%Y-%m")))
        for k,(pred,expanded,actual) in enumerate(rows):
            base[k]+=np.sum((pred-actual)**2)
            plus[k]+=np.sum((expanded-actual[:,None])**2,axis=0)
    gain=100*(1.-plus/base[:,None])
    assert sum(a["origins"] for a in audit)==238
    t=pd.DataFrame(dict(series=names,common=common,pc1_sd_share=ratios,lag1=ac[:,0],
                       lag2=ac[:,1],lag3=ac[:,2],gain1=gain[0],gain2=gain[1],
                       gain3=gain[2],gain=gain.mean(0)))
    info=dict(pc1_share=float(pca.explained_variance_ratio.iloc[0]),factors=1,
              abs_target_correlation=correlations.tolist(),common_multiplier=float(correlations.mean()),
              max_difference=float(np.max(abs(score-common))),order_identical=True,
              score_vs_gain=t.common.corr(t.gain),score_vs_gain_spearman=t.common.corr(t.gain,method="spearman"),
              folds=audit)
    return t,info


def match_candidates(z,m,score_table,names):
    frozen=json.loads((OUT/"design.json").read_text())["pools"]
    valid=[r for r in frozen if r["condition"] in ("low","middle","high")]
    lookup={name:i for i,name in enumerate(names)}
    vals=score_table.gain.rank(pct=True).values
    gain=vals[z].mean(1)
    from scipy.spatial import cKDTree
    tree=cKDTree(m/TWIN)
    options=[]
    for r in valid:
        anchor=np.array([lookup[n] for n in r["series"]])
        q=np.array([r[k] for k in FIELDS])
        ii=np.array(tree.query_ball_point(q/TWIN,r=1.,p=np.inf),int)
        ii=ii[~(z[ii]==anchor).all(1)]
        for i in ii:
            sgap=abs(np.sort(score_table.lag1.values[anchor])-np.sort(score_table.lag1.values[z[i]])).mean()
            if sgap>.105:
                continue
            options.append((r["block"],r["condition"],int(i),float(vals[anchor].mean()),float(gain[i]),m[i]-q))
    return options

def select_counterparts(options,z,ac,common,corr,names):
    # One matched counterpart per training-only block. Maximize separation
    # in percentile ranks, lightly penalizing individual and group imbalance.
    ix=np.array([o[2] for o in options])
    block=np.array([o[0] for o in options])
    gap=np.array([o[4]-o[3] for o in options])
    error=np.array([o[5] for o in options])*np.sign(gap)[:,None]/TWIN
    w=np.array([3.,3.,1.,1.,3.,.5,.5])
    cost=-abs(gap)+.002*(error**2@w)
    picks={k:np.argmin(np.where(block==k,cost,np.inf)) for k in range(1,BLOCKS+1)}
    for _ in range(8):
        for k in picks:
            others=[v for j,v in picks.items() if j!=k]
            subtotal=error[others].sum(0)
            value=cost+.003*((error+subtotal)**2@w)
            picks[k]=np.argmin(np.where((block==k)&~np.isin(ix,ix[others]),value,np.inf))
    out=[]
    for k,j in picks.items():
        b,label,i,rank_a,rank_b,_=options[j]
        assert b==k and abs(gap[j])>.075
        stats=statistics(z[i:i+1],common,ac,corr)[0]
        out.append(dict(block=k,condition="counterpart",anchor=label,series=names[z[i]].tolist(),
                        anchor_gain_rank=rank_a,counterpart_gain_rank=rank_b,**dict(zip(FIELDS,stats))))
    return out


def build():
    names,common,ac,corr=inputs()
    scores,info=study_scores(names,common,ac)
    scores["gain_rank"]=scores.gain.rank(pct=True)
    seeds=[315088,315089,315090]
    groups=[draw(len(names)-2,common,ac,corr,seed) for seed in seeds]
    z,m=map(np.concatenate,zip(*groups))
    options=match_candidates(z,m,scores,names)
    rows=select_counterparts(options,z,ac,common,corr,names)
    assert len({tuple(r["series"]) for r in rows})==BLOCKS
    print(pd.DataFrame(rows)[["block","anchor","anchor_gain_rank","counterpart_gain_rank"]].round(3).to_string(index=False))
    info.update(protocol=P,draws=len(z),draw_seeds=seeds,seeds=SEEDS,blocks=BLOCKS,
                candidate_matches=len(options),match_limits=dict(zip(FIELDS,TWIN)),pools=rows)
    return scores,info


if __name__=="__main__":
    with threadpool_limits(1):
        table,design=build()
    data=json.dumps(design,indent=2,allow_nan=False)
    path=OUT/"target_design.json"
    if path.exists() and path.read_text()!=data:
        raise RuntimeError("Use a fresh output directory for a different design.")
    if not path.exists():
        path.write_text(data)
    table.to_csv(OUT/"candidate_relevance.csv",index=False)
