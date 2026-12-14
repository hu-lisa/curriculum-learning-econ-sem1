"""Two separate training-only questions. Does X predict Y? Does X's forecasting rule work on Y?"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from patchtst_design import ROOT,CSV,P,SWEEP,load_fredmd_vintage
from target_relevance import forecast

OUT=ROOT/'results'/'transfer'
PRIOR=ROOT/'results'/'economic_relevance'

def panel():
    d=load_fredmd_vintage(CSV,through=P['train_end']).loc[P['train_start']:]
    names=sorted(pd.read_csv(SWEEP/'candidate_scores.csv',index_col=0).index)
    assert len(d)==480 and len(names)==124 and 'INDPRO' not in names
    assert np.isfinite(d[names+['INDPRO']].values).all()
    return d,names

def apply_rule(x,y,end,origins,lags,ridge):
    """Standardize each series on its prefix. Y enters only as history and scaling.
    Each ridge has a separate intercept, 3 simultaneous direct horizons and no cross-series input.
    """
    n=end+1
    assert origins.min()>=end and lags+3<n
    tr=x[:n]
    std=tr.std(axis=0)
    assert np.all(std>0)
    z=(tr-tr.mean(axis=0))/std
    ym,ys=y[:n].mean(),y[:n].std()
    # Include only windows with all three future months observed by cutoff.
    w=np.lib.stride_tricks.sliding_window_view(z,lags+3,axis=0).transpose(1,0,2)
    A,B=w[:,:,:lags],w[:,:,lags:]
    mx,my=A.mean(1,keepdims=True),B.mean(1,keepdims=True)
    a,b=A-mx,B-my
    gram=a.transpose(0,2,1)@a
    beta=np.linalg.solve(gram+len(a[0])*ridge*np.eye(lags),a.transpose(0,2,1)@b)
    v=(y[origins[:,None]+np.arange(-lags+1,1)]-ym)/ys
    pred=ym+ys*(my+(v[None]-mx)@beta)
    return pred.transpose(1,2,0)

def partial(a,b,controls=()):
    def rank(x):
        return rankdata(np.asarray(x),method='average')
    Z=np.column_stack([np.ones(len(a)),*[rank(c) for c in controls]])
    vals=np.column_stack([rank(a),rank(b)])
    residual=vals-Z@np.linalg.lstsq(Z,vals,rcond=None)[0]
    return float(np.corrcoef(residual.T)[0,1])

def calculate():
    d,names=panel()
    x,y=d[names].values,d.INDPRO.values
    rows=[]
    for cutoff in range(239,479,12):
        ix=np.arange(cutoff,min(cutoff+12,len(d)-3))
        r=forecast(y,x,cutoff,ix)
        baseline,expanded,actual=[np.stack(a,axis=1) for a in zip(*r)]
        assert np.array_equal(actual,y[ix[:,None]+np.arange(1,4)])
        tr24=apply_rule(x,y,cutoff,ix,24,.10)
        tr3=apply_rule(x,y,cutoff,ix,3,0.)
        if cutoff==239:
            # No future auxiliary observation or target after the origin can enter a transfer forecast.
            np.testing.assert_allclose(tr24[:1],apply_rule(x[:240],y[:240],cutoff,ix[:1],24,.1))
            # Independent scalar ridge fit for one candidate and one fold.
            from sklearn.linear_model import Ridge
            z=(x[:240,7]-x[:240,7].mean())/x[:240,7].std()
            w=np.lib.stride_tricks.sliding_window_view(z,27)
            m=Ridge(alpha=len(w)*.1).fit(w[:,:24],w[:,24:])
            ym,ys=y[:240].mean(),y[:240].std()
            v=(y[ix[:,None]+np.arange(-23,1)]-ym)/ys
            np.testing.assert_allclose(m.predict(v)*ys+ym,tr24[:,:,7],atol=1e-12)
        rows.append((ix,actual,baseline,expanded,tr24,tr3))
    ix,actual,base,direct,tr24,tr3=map(np.concatenate,zip(*rows))
    assert np.array_equal(ix,np.arange(239,477)) and np.isfinite(tr24).all()
    info=pd.read_csv(PRIOR/'candidate_relevance.csv',index_col='series').loc[names]
    result=info[['common','lag1','lag2','lag3']].copy()
    result['abs_lag1']=abs(result.lag1)
    result['mean_abs_corr']=(d[names].corr().abs().sum()-1)/123
    result['outlier']=np.max(abs((x-x.mean(0))/x.std(0)),axis=0)
    # Positive gains beat the same AR(3) benchmark. Ranks, not sign, define high/low.
    for period,mask in [('all',np.ones(len(ix),bool)),('early',ix<359),('late',ix>=359)]:
        for label,pred in [('direct',direct),('transfer',tr24),('short',tr3)]:
            for name,func in [('mse',np.square),('mae',np.abs)]:
                denom=func(base[mask]-actual[mask]).sum(0)
                gain=100*(1-func(pred[mask]-actual[mask,:,None]).sum(0)/denom[:,None])
                if period=='all' and name=='mse':
                    for k in range(3): result[label+str(k+1)]=gain[k]
                    result[label]=gain.mean(0)
                    result[label+'_rank']=rankdata(gain.mean(0))/len(names)
                else:
                    result[f'{label}_{period}_{name}']=gain.mean(0)
    np.testing.assert_allclose(result.direct,info.gain,atol=1.e-10)
    np.testing.assert_allclose(result.direct_rank,info.gain_rank,atol=1.e-10)
    stats=[]
    for a,b in [('direct','transfer'),('direct','short'),('transfer','short'),
                ('direct_all_mae','transfer_all_mae'),('direct_early_mse','transfer_early_mse'),
                ('direct_late_mse','transfer_late_mse'),('direct_early_mse','transfer_late_mse'),
                ('direct_late_mse','transfer_early_mse'),('direct_early_mse','direct_late_mse'),
                ('transfer_early_mse','transfer_late_mse'),('direct','lag1'),('transfer','lag1'),
                ('transfer','abs_lag1'),('common','transfer'),('common','direct'),
                *[(f'direct{h}',f'transfer{h}') for h in (1,2,3)]]:
        z=result
        x1,x2=z[a],z[b]
        rho=partial(x1,x2)
        top=len(z)//4
        values=[partial(x1.drop(i),x2.drop(i)) for i in z.index]
        stats.append(dict(first=a,second=b,rho=rho,
            partial_rho=partial(x1,x2,[z.lag1,z.lag2,z.lag3,z.abs_lag1,z.mean_abs_corr,z.common])
                if a not in ['common'] and b not in ['lag1','abs_lag1'] else None,
            top_quarter_overlap=len(set(x1.nlargest(top).index)&set(x2.nlargest(top).index)),
            min_omit_one=min(values),max_omit_one=max(values)))
    OUT.mkdir(parents=True,exist_ok=True)
    stats=pd.DataFrame(stats)
    stats.to_csv(OUT/'rank_correlations.csv',index=False)
    result.to_csv(OUT/'candidates.csv')
    np.savez_compressed(OUT/'training_forecasts.npz',origin=ix,names=np.array(names),base=base,actual=actual,
                        direct=direct,transfer=tr24,short=tr3)
    print(stats[['first','second','rho','partial_rho','top_quarter_overlap']].round(3).to_string(index=False))
    print(result[['direct','transfer','short','lag1']].describe().round(3))
    print(result.nlargest(8,'direct')[['direct','transfer','direct_rank','transfer_rank','lag1']].round(3))
    print(result.nlargest(8,'transfer')[['direct','transfer','direct_rank','transfer_rank','lag1']].round(3))

if __name__=='__main__':
    with threadpool_limits(1):
        calculate()
