"""Separate checks of one-step direct forecasting, independent of neural selection."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from patchtst_design import CSV,P,SWEEP,load_fredmd_vintage
from spca_refit import components,OUT

def lags(y):
    return np.column_stack([np.ones(len(y))]+[np.roll(y,i) for i in range(12)])

def order(ar,y):
    # Compare 1-12 AR orders on common rows, without any factor, then share the order.
    ix=np.arange(11,len(y)-1)
    b=y[ix+1]
    def criterion(p):
        a=ar[ix,:1+p]
        r=b-a@np.linalg.lstsq(a,b,rcond=None)[0]
        return len(ix)*np.log(np.mean(r*r))+(p+1)*np.log(len(ix))
    return min(range(1,13),key=criterion)

def direct(X,y,forecast_rows,ar,p,delay=0):
    n=len(y)
    assert min(forecast_rows)>=n-1 and len(X)==len(ar)
    ids=np.arange(max(p-1,delay),n-1)
    b=y[ids+1]
    res={}
    for kind in ('pca','spca'):
        # With a one-month information delay, X[t-1] is paired with y[t+1].
        F,_=components(X,y[delay:],n-delay,1,kind=='spca',5)
        for k in (1,5):
            train=np.column_stack([ar[ids,:p+1],F[ids-delay,1:k+1]])
            test=np.column_stack([ar[forecast_rows,:p+1],F[forecast_rows-delay,1:k+1]])
            res[f'{kind}{k}']=test@np.linalg.lstsq(train,b,rcond=None)[0]
    res['AR']=ar[forecast_rows,:p+1]@np.linalg.lstsq(ar[ids,:p+1],b,rcond=None)[0]
    res['zero']=np.zeros(len(forecast_rows))
    return res

def run():
    d=load_fredmd_vintage(CSV,through=P["test_end"]).loc["1960-01":]
    initial=d.iloc[:300].drop(columns="INDPRO")
    keep=initial.columns[initial.notna().all() & (initial.std()>0)]
    history=d.loc[:P["train_end"]]
    x=history[keep].values
    y=history.INDPRO.values
    assert x.shape==(720,120) and np.isfinite(x).all()
    records=[]
    for n in range(300,720):
        a=lags(y[:n])
        p=order(a,y[:n])
        predictions=direct(x[:n],y[:n],np.array([n-1]),a,p)
        records.append(dict(scenario="expanding",month=history.index[n].strftime("%Y-%m"),lag_order=p,
                            predictors=len(keep),actual=y[n],**{m:v[0] for m,v in predictions.items()}))
    # Fixed 1980-2019 training and the same 34 first-month outcomes as the project.
    starts=d.loc[P["train_start"]:]
    names=pd.read_csv(SWEEP/'candidate_scores.csv',index_col=0).index
    X=starts[names]
    assert len(starts)==552 and X.iloc[514:549].notna().all().all()
    X=X.fillna(X.iloc[:480].mean()).values
    t=np.arange(515,549)
    y=starts.INDPRO.values
    for delay in [0,1]:
        fc=direct(X,y[:480],t,lags(y),3,delay)
        for i,idx in enumerate(t):
            records.append(dict(scenario='fixed_delay_'+str(delay),month=starts.index[idx+1].strftime('%Y-%m'),
                        lag_order=3,predictors=len(names),actual=y[idx+1],**{m:v[i] for m,v in fc.items()}))
    forecasts=pd.DataFrame(records)
    forecasts.to_csv(OUT/'one_month_checks.csv',index=False)
    results=[]
    for scenario,ds in forecasts.groupby('scenario'):
        mse_ar=((ds.AR-ds.actual)**2).mean()
        for model in fc:
            error=ds[model]-ds.actual
            results.append(dict(scenario=scenario,model=model,n=len(error),mse=(error**2).mean(),
                                mae=abs(error).mean(),r2_vs_AR=1-(error**2).mean()/mse_ar))
    out=pd.DataFrame(results)
    check=pd.read_csv(OUT.parent/'spca_trial'/'means.csv').query("split=='test'").set_index('model')
    for m,s in [('pca5','AR3_pca_5'),('spca5','AR3_spca_5'),('AR','AR3'),('zero','zero')]:
        v=out[(out.scenario=='fixed_delay_0')&(out.model==m)].iloc[0]
        np.testing.assert_allclose([v.mse,v.mae],check.loc[s,['mse_h1','mae_h1']].to_numpy(float),rtol=1e-9)
    print(out.to_string(float_format=lambda x:f'{x:.9f}',index=False))
    out.to_csv(OUT/'one_month_scores.csv',index=False)
if __name__=='__main__':
    with threadpool_limits(1):
        run()
