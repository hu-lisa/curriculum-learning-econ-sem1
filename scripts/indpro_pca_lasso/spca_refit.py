"""Refit the VIP residual LASSO on ordinary or supervised PCA within each fold."""
import json
import sys
import warnings
from sklearn.exceptions import ConvergenceWarning
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from threadpoolctl import threadpool_limits
from patchtst_design import CSV,P,SWEEP,ROOT,controls,load_fredmd_vintage
from spca_trial import build as pilot_design, CAPS, OUT as PILOT
from pca_decomposition import _fit_lasso, _factor_design, _weighted_correlation, _select_ranked_series
from run_redundancy_sweep import select_capped_pool

OUT=ROOT/"results"/"spca_refit"
RATIOS=np.geomspace(1.,.01,25)

def components(X,y,end,h,scaled,k):
    """Estimate all transforms on the prefix [0, end), project remaining rows for CV."""
    tr=X[:end]
    sd=tr.std(axis=0)
    z=(X-tr.mean(axis=0))/np.where(sd>0,sd,1.)
    w=np.ones(z.shape[1])
    if scaled:
        v=z[:end-h]-z[:end-h].mean(axis=0)
        u=y[h:end]
        den=np.sum(v*v,axis=0)
        w=np.divide(v.T@(u-u.mean()),den,out=np.zeros_like(w),where=den>1e-12)
    _,s,vt=np.linalg.svd(z[:end]*w,full_matrices=False)
    assert s[k-1]>1e-12
    f=(z*w)@vt[:k].T
    return _factor_design(f),vt[0]

def refit(X,y,names,scaled,k):
    scores=pd.DataFrame(index=pd.Index(names,name='series'))
    trace=[]
    for h in P['scoring_horizons']:
        loss=np.zeros(len(RATIOS))
        for fold,(tr,va) in enumerate(TimeSeriesSplit(n_splits=P['cv_splits']).split(X)):
            end=int(tr[-1])+1
            fg,_=components(X,y,end,h,scaled,k)
            i=np.arange(end-h)
            j=np.arange(end-1,va[-1]+1-h)
            assert (i+h).max()==end-1 and (j+h).min()>=end and (j+h).max()==va[-1]
            fit=_fit_lasso(X[i],fg[i],y[i+h],RATIOS,max_iter=100000)
            e=fit.validation_errors(X[j],fg[j],y[j+h])
            loss+=e
            trace.extend(dict(h=h,fold=fold,train_months=end,ratio=r,loss=v) for r,v in zip(RATIOS,e))
        best=RATIOS[np.argmin(loss)]
        fg,loading=components(X,y,len(y),h,scaled,k)
        i=np.arange(len(y)-h)
        fit=_fit_lasso(X[i],fg[i],y[i+h],np.array([best]),max_iter=100000)
        scores[f'idiosyncratic_h{h}']=np.abs(fit.coefficients[:,0])
        # Reconstruct ORIGINAL indicators by projection to keep the VIP common score
        # on the same scale as the original pipeline, even under supervised extraction.
        common=fg@np.linalg.lstsq(fg,X,rcond=None)[0]
        weights=common.std(axis=0)/X.std(axis=0)
        scores[f'common_h{h}']=_weighted_correlation(common[i],y[i+h],weights)
        scores[f'loading_h{h}']=abs(loading)
        trace.append(dict(h=h,fold='refit',train_months=len(X),ratio=best,alpha=fit.alphas[0],loss=loss.min()))
    for prefix in ('idiosyncratic','common','loading'):
        scores[prefix+'_score']=scores[[f'{prefix}_h{h}' for h in P['scoring_horizons']]].mean(axis=1)
    return scores,trace

def build():
    ref=pd.read_csv(SWEEP/'candidate_scores.csv',index_col=0)
    d=load_fredmd_vintage(CSV,through=P["train_end"]).loc[P["train_start"]:]
    names=[n for n in d if n in ref.index]
    tr=d[names]
    assert tr.shape==(480,124) and np.isfinite(tr.values).all()
    c=tr.corr().abs()
    pilot,ranks,_,_=pilot_design()
    known={tuple(sorted(r['pool'])):('spca_trial',r['condition']) if r['condition'].startswith('spca_')
           else ('patchtst',r['reference']) for r in pilot}
    records,all_scores,all_trace=[],[],[]
    for kind in ('pca','spca'):
        for k in (1,5):
            scores,trace=refit(tr.values,d.INDPRO.values,names,kind=='spca',k)
            model=f'{kind}{k}'
            all_scores.append(scores.assign(model=model))
            all_trace.extend(dict(model=model,**x) for x in trace)
            if k==1:
                np.testing.assert_allclose(scores.loading_score,ranks.loc[names,kind+'_score'],atol=1e-10)
                if kind=='pca':
                    for col in ref.columns:
                        if col in scores:
                            np.testing.assert_allclose(scores[col],ref.loc[names,col],atol=1e-9)
            # A separate one-factor ablation changes only LASSO from the frozen pilot.
            for method in (['common','loading'] if model=='spca1' else ['common']):
                variant=model if method=='common' else 'spca1_loading'
                work=scores.assign(common_score=scores[method+'_score'])
                sel=_select_ranked_series(work,**{x+'_k':v for x,v in P['selection_counts_requested'].items()})
                pick=sel.selected
                anchors=pick.loc[pick.selection_group.isin(['both','idiosyncratic'])].sort_index().sort_values(
                    'idiosyncratic_score',ascending=False,kind='stable').index.tolist()
                order=work.sort_index().sort_values('common_score',ascending=False,kind='stable').index
                priority=list(dict.fromkeys(anchors+list(order)))
                print(variant,'nonzero',int((work.idiosyncratic_score>0).sum()),'anchors',anchors)
                for key,cap in CAPS.items():
                    label=f'{variant}_{key}'
                    pool=sel.series if key=='unrestricted' else select_capped_pool(priority,c,cap,15)
                    old=controls(0)[key]
                    if model=='pca1':
                        assert set(pool)==set(old)
                    pair=c.loc[pool,pool].values[np.triu_indices(15,1)]
                    assert len(set(pool))==15 and pair.max()<=cap
                    folder,source=known.setdefault(tuple(sorted(pool)),('spca_refit',label))
                    records.append(dict(label=label,method=method,basis=model,cap=key,pool=pool,
                        folder=folder,source=source,mean_abs_corr=pair.mean(),max_abs_corr=pair.max(),
                        overlap=len(set(old)&set(pool)),anchors=anchors,kept=[n for n in anchors if n in pool]))
                    print(' ',key,'source',source,'overlap',records[-1]['overlap'])
    OUT.mkdir(parents=True,exist_ok=True)
    pd.concat(all_scores).to_csv(OUT/'scores.csv')
    pd.DataFrame(all_trace).to_csv(OUT/'penalty_search.csv',index=False)
    (OUT/'design.json').write_text(json.dumps(records,indent=2))

if __name__=='__main__':
    if sys.argv[1:]==['--design']:
        warnings.simplefilter('error',ConvergenceWarning)
        with threadpool_limits(1):
            build()
    else:
        import run_patchtst as runner
        rows=json.loads((OUT/'design.json').read_text())
        def tasks(seed,pairs,smoke):
            for r in rows:
                if r['label']==r['source'] and r['folder']=='spca_refit':
                    yield r['label'],0,r['pool']
        runner.jobs=tasks
        runner.OUT=OUT
        runner.main()
