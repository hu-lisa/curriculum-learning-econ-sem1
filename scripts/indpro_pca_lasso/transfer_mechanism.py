"""Exploratory diagnostics for forecast magnitude, alignment and lag sensitivity."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from transfer_summary import OUT,truth,check_probes,partial,SPLITS,read,ROOT
from transfer_design import jobs

def decompose(pred,actual):
    f2=np.mean(pred**2)
    link=2*np.mean(pred*actual)
    err=np.mean((pred-actual)**2)
    zero=np.mean(actual**2)
    np.testing.assert_allclose(zero+f2-link,err,rtol=1.e-12)
    return dict(mse=err,mae=np.mean(abs(pred-actual)),forecast_rms=np.sqrt(f2),
                power=f2,twice_product=link,zero=zero,excess_mse=err-zero)

def analyze():
    info,probes=check_probes()
    d,origins,actual=truth()
    alt=pd.read_csv(OUT/'alternative_scores.csv')
    out=[]
    sensitivities=[]
    for k,split in enumerate(SPLITS):
        values=probes[:,2:,k]
        loss=((values-actual[k])**2).mean((0,2,3))
        for (l,p,delay),sub in alt.groupby(['lags','penalty','delay']):
            v=sub.set_index('series').loc[info.index]
            sensitivities.append(dict(split=split,lags=l,penalty=p,delay=delay,
                direct_vs_neural=partial(v.direct,-loss),transfer_vs_neural=partial(v.transfer,-loss)))
        for field in ['lag1','direct','transfer','common']:
            order=np.argsort(info[field].values)
            for j,part in enumerate(np.split(order,4)):
                out.append(dict(split=split,measure=field,quartile=j+1,
                             average_score=info[field].values[part].mean(),
                             **decompose(values[:,part],actual[k])))
    t=pd.DataFrame(out)
    t.to_csv(OUT/'probe_quartiles.csv',index=False)
    print(t.query("split=='test' and measure in ('direct','lag1','transfer')")[
        ['measure','quartile','average_score','mse','forecast_rms','power','twice_product']].to_string(index=False,float_format=lambda v:f'{v:.9f}'))
    sensitivity=pd.DataFrame(sensitivities)
    sensitivity.to_csv(OUT/'probe_alternatives.csv',index=False)
    print(sensitivity.round(3).to_string(index=False))
    if not (OUT/'audit.csv').exists(): return
    ps=pd.read_csv(OUT/'audit.csv')
    main=[]
    for label,g in ps.groupby('label'):
        for j,split in enumerate(SPLITS):
            preds=[read(ROOT/f)[split] for f in g.path]
            pred=np.stack([np.array(x['prediction']) for x in preds])
            sens=np.stack([np.array(x['sensitivity']) for x in preds])
            main.append(dict(label=label,split=split,sensitivity=sens.mean(),sensitivity_h1=sens[:,:,0].mean(),
                        **decompose(pred,actual[j])))
    pd.DataFrame(main).to_csv(OUT/'pool_decomposition.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(1):
        analyze()
