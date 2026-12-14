"""Additional sensitivity checks. None of these scores determined any new neural pool."""
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scipy.stats import rankdata
from transfer_scores import panel,partial,apply_rule,OUT,PRIOR,ROOT
from transfer_summary import read,truth,check_probes,boot,METRICS,SPLITS

def ridge_direct(x,y,end,origins,lags,delay,penalty=.1):
    # Provide the same y history to both models. Each augmented fit uses the last L readings of one X.
    # All columns are standardized by the eligible prefix of their own series.
    tr=x[:end+1-delay]
    z=(x-tr.mean(0))/tr.std(0)
    ym,ys=y[:end+1].mean(),y[:end+1].std()
    target=(y-ym)/ys
    train=np.arange(lags-1+delay,end-2)
    assert train.max()+3<=end and np.min(train)-lags+1-delay>=0
    all_ix=np.r_[train,origins][:,None]+np.arange(1-lags,1)
    a=target[all_ix]
    b=target[train[:,None]+np.arange(1,4)]
    xw=z[all_ix-delay].transpose(2,0,1)
    assert np.isfinite(xw).all()
    def predict(values):
        obs=values[:,:len(train),:]
        mean=obs.mean(1,keepdims=True)
        A=obs-mean
        reg=penalty*len(train)*np.eye(A.shape[-1])
        W=np.linalg.solve(A.transpose(0,2,1)@A+reg,A.transpose(0,2,1)@(b-b.mean(0)))
        return ((values[:,len(train):,:]-mean)@W+b.mean(0))*ys+ym
    Y=np.broadcast_to(a,(len(xw),*a.shape))
    baseline=predict(a[None])[0]
    extra=predict(np.concatenate([Y,xw],axis=2)).transpose(1,2,0)
    return baseline,extra

def alternative():
    d,names=panel()
    y,x=d.INDPRO.values,d[names].values
    s=pd.read_csv(OUT/'candidates.csv',index_col=0).loc[names]
    detail=[]
    variants=[]
    for lags,penalty,delay in [(3,.1,0),(12,.1,0),(24,.1,0),(24,.01,0),(24,1.,0),(24,.1,1)]:
        totals=np.zeros((2,3,len(names)))
        denom=np.zeros(3)
        for end in range(239,479,12):
            ix=np.arange(end,min(end+12,len(d)-3))
            y0=y[ix[:,None]+np.arange(1,4)]
            base,plus=ridge_direct(x,y,end,ix,lags,delay,penalty)
            transfer=apply_rule(x,y,end,ix,lags,penalty)
            denom+=np.sum((base-y0)**2,0)
            totals+=np.stack([((v-y0[:,:,None])**2).sum(0) for v in [plus,transfer]])
        direct,trans=100*(1-totals/denom[None,:,None]).mean(1)
        variants.append(pd.DataFrame(dict(series=names,lags=lags,penalty=penalty,delay=delay,direct=direct,transfer=trans)))
        detail.append(dict(lags=lags,penalty=penalty,delay=delay,
                           original_direct_vs_alternate_transfer=partial(s.direct,trans),
                           alternate_direct_vs_alternate_transfer=partial(direct,trans),
                           alternate_direct_vs_original_transfer=partial(direct,s.transfer),
                           original_vs_alternate_direct=partial(s.direct,direct),
                           original_vs_alternate_transfer=partial(s.transfer,trans)))
    table=pd.DataFrame(detail)
    pd.concat(variants).to_csv(OUT/'alternative_scores.csv',index=False)
    table.to_csv(OUT/'window_checks.csv',index=False)
    print(table.round(3).to_string(index=False))
    with np.load(OUT/'training_forecasts.npz') as p:
        actual=p['actual']
        b=(actual-p['base'])**2
        losses=[(actual[:,:,None]-p[q])**2 for q in ['direct','transfer']]
    # Leave whole blocks of 12 consecutive origins out, recomputing both relative gains.
    rows=[]
    for k in range(20):
        ok=np.arange(len(actual))//12!=k
        a,t=[(1-loss[ok].sum(0)/b[ok].sum(0)[:,None]).mean(0) for loss in losses]
        rows.append(dict(omit_fold_starts=1999+k,remaining_origins=ok.sum(),rho=partial(a,t)))
    pd.DataFrame(rows).to_csv(OUT/'omit_fold.csv',index=False)
    print('Omitting one scoring fold',pd.DataFrame(rows).rho.agg(['min','max']).to_dict())

def earlier():
    # Reuse each old pool once, including exactly one counterpart per relevance block.
    study=ROOT/'results'/'patchtst'
    p=pd.read_csv(study/'pool_stats.csv').query('pair>0 and seed==0')
    pools=[('persistence',v.condition,v.pair,json.loads(v.series)) for v in p.itertuples()]
    for file in ['design.json','target_design.json']:
        for r in read(PRIOR/file)['pools']:
            pools.append(('relevance',r['condition'],r['block'],r['series']))
    info=pd.read_csv(OUT/'candidates.csv',index_col=0)
    d,names=panel()
    corr=d[names].corr().abs()
    rows=[]
    assert len(pools)==155 and len({tuple(sorted(pool)) for _,_,_,pool in pools})==155
    for family,path in [('persistence',study),('relevance',PRIOR)]:
        tab=pd.read_csv(path/'by_fit.csv')
        if 'horizon' in tab.columns:tab=tab[tab.horizon==0]
        for fam,label,b,pool in pools:
            if family!=fam:continue
            sub=tab[(tab.condition==label)&(tab.pair==b)]
            for split,a in sub.groupby('split'):
                assert len(a)==5 and sorted(a.seed)==list(range(5))
                stats=info.loc[pool,['direct_rank','transfer_rank','lag1','lag2','lag3','common']].mean().to_dict()
                c=corr.loc[pool,pool].values[np.triu_indices(15,1)].mean()
                rows.append(dict(study=family,group=label,block=b,split=split,redundancy=c,**stats,
                             mse=a.mse.mean(),mae=a.mae.mean()))
    df=pd.DataFrame(rows)
    assert len(df)==310
    df.to_csv(OUT/'earlier_pools.csv',index=False)
    summary=[]
    for (family,split),t in df.groupby(['study','split']):
        for metric in METRICS:
            for score in ['direct_rank','transfer_rank','lag1']:
                covars=['lag1','lag2','lag3','common','redundancy'] if score!='lag1' else ['common','redundancy']
                summary.append(dict(study=family,split=split,metric=metric,score=score,pools=len(t),
                        rho=partial(t[score],-t[metric]),conditional=partial(t[score],-t[metric],t[covars].values.T)))
    out=pd.DataFrame(summary)
    out.to_csv(OUT/'earlier_correlations.csv',index=False)
    print(out.query("metric=='mse'").round(3).to_string(index=False))

def probe_intervals():
    info,preds=check_probes()
    _,_,actual=truth()
    idx=boot()
    # Resample common dates for every candidate and seed, then rebuild rankings.
    weights=np.array([np.bincount(i,minlength=34) for i in idx])/34.
    def unit_rank(x):
        x=rankdata(x,axis=-1)
        x-=x.mean(axis=-1,keepdims=True)
        return x/np.linalg.norm(x,axis=-1,keepdims=True)
    rows=[]
    for k,split in enumerate(SPLITS):
        for metric,fun in METRICS.items():
            v=fun(preds[:,2:,k]-actual[k]).mean((0,3))
            a=unit_rank(-(weights@v.T))
            for field in ['direct','transfer','lag1','common']:
                u=unit_rank(info[field].values)
                q=a@u
                lo,hi=np.quantile(q,[.025,.975])
                rows.append(dict(split=split,metric=metric,score=field,
                            correlation=unit_rank(-v.mean(1))@u,lower=lo,upper=hi))
    out=pd.DataFrame(rows)
    out.to_csv(OUT/'probe_date_sensitivity.csv',index=False)
    print(out.round(3).to_string(index=False))

if __name__=='__main__':
    import sys
    with threadpool_limits(1):
        if '--probes' not in sys.argv:
            earlier()
            alternative()
        if '--historical' not in sys.argv:
            probe_intervals()
