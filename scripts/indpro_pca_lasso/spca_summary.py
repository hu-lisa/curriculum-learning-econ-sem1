"""Audit every saved fit, summarize horizons and quantify paired time-series uncertainty."""
import hashlib
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from patchtst_design import CSV,ROOT,P,controls,load_fredmd_vintage
from spca_refit import OUT, PILOT, CAPS

def read(path):
    return json.loads(path.read_text())
def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def bootstrap(results,split):
    """Descriptive percent changes with circular 6-origin block intervals. Average seeds first."""
    n=34
    rng=np.random.default_rng(608)
    idx=((rng.integers(0,n,size=(10000,6,1))+np.arange(6))%n).reshape(10000,-1)[:,:n]
    models=list(results)
    pairs=[('AR3_spca_5','AR3_pca_5'),('AR3_pca_5','zero'),('AR3_spca_5','zero')]
    for k in CAPS:
        pairs.extend([('spca_'+k,k),('spca1_'+k,k),('spca5_'+k,'pca5_'+k),
                      ('spca1_loading_'+k,'spca_'+k)])
    pairs.extend([(m,b) for m in models if results[m].shape[0]==5 for b in ['zero','random','cap_40'] if m!=b])
    for a,b in dict.fromkeys(pairs):
        for hn,h in [('overall',slice(None)),('h1',slice(0,1))]:
            for m,transform in [('mse',np.square),('mae',np.abs)]:
                x=transform(results[a][:,:,h]).mean(axis=2)
                y=transform(results[b][:,:,h]).mean(axis=2)
                u,v=x.mean(0),y.mean(0)
                changes=100*(u[idx].mean(1)/v[idx].mean(1)-1)
                lo,hi=np.quantile(changes,[.025,.975])
                yield dict(split=split,model=a,reference=b,scope=hn,metric=m,
                           percent_change=100*(u.mean()/v.mean()-1),lower=lo,upper=hi,
                           seed_wins=int((x.mean(1)<y.mean(1)).sum()) if len(x)==5 else None,
                           origin_wins=int((u<v).sum()))

def run():
    d=load_fredmd_vintage(CSV,through=P['test_end']).loc[P['train_start']:]
    cols=['INDPRO',*sorted(n for n in d if n!='INDPRO' and d[n].loc[:P["train_end"]].notna().all())]
    design=read(OUT/'design.json')
    pilot=read(PILOT/'selection.json')
    forecast=pd.read_csv(PILOT/'direct_forecasts.csv',float_precision="round_trip")
    all_scores=[]
    audits=[]
    pairs=[]
    for split,start in [('validation',480),('test',516)]:
        origins=np.arange(start-1,start+33)
        actual=d.INDPRO.values[origins[:,None]+np.arange(1,4)]
        labels=d.index[origins+1].strftime('%Y-%m').tolist()
        errors={}
        def add(model,seed,pred):
            e=pred-actual
            assert e.shape==(34,3) and np.isfinite(e).all()
            errors.setdefault(model,[]).append(e)
            scores=dict(model=model,seed=seed,split=split,mse=(e**2).mean(),mae=np.abs(e).mean())
            for j in range(3):
                scores[f'mse_h{j+1}']=(e[:,j]**2).mean()
                scores[f'mae_h{j+1}']=np.abs(e[:,j]).mean()
            all_scores.append(scores)
            return scores
        add('zero',-1,np.zeros_like(actual))
        for label,sub in forecast.loc[forecast.split==split].groupby('model'):
            assert sub.origin.unique().tolist()==d.index[origins].strftime('%Y-%m').tolist()
            assert np.array_equal(sub.horizon,np.tile([1,2,3],34))
            assert np.allclose(sub.actual.values.reshape(34,3),actual,rtol=0,atol=1e-14)
            add(label,-1,sub.prediction.values.reshape(34,3))
        for seed in range(5):
            folders={name:ROOT/'results'/name/'fits'/str(seed) for name in ['patchtst','spca_trial','spca_refit']}
            old=folders['patchtst']
            config=read(old/'settings.json')
            assert config['protocol']==P and config['seed']==seed
            with np.load(old/'plan.npz') as p:
                samples=p['samples']
                aux=p['aux']
            assert digest(samples)==config['plan_sha256']
            assert aux.sum()==300 and (np.bincount(samples[aux,:,0].ravel())==640).all()
            for path in folders.values():
                assert read(path/'settings.json')==config
                with np.load(path/'plan.npz') as p:
                    assert np.array_equal(p['samples'],samples) and np.array_equal(p['aux'],aux)
            jobs=[dict(label=key,source=key,folder='patchtst',pool=controls(seed)[key])
                  for key in [*CAPS,'random','target_only']]
            jobs+=[dict(label=r['condition'],source=r['condition'],folder='spca_trial',pool=r['pool'])
                   for r in pilot['pools'] if r['condition'].startswith('spca_')]
            jobs+=[r for r in design if r['basis']!='pca1']
            hashes=set()
            for r in jobs:
                label=r['label']
                pool=sorted(r['pool'])
                path=folders[r['folder']]/("000_"+r['source']+'.json')
                fit=read(path)
                assert fit['seed']==seed and fit['condition']==r['source'] and sorted(fit['pool'])==pool
                assert fit['optimizer_updates']==500 and fit['target_updates']==(200 if pool else 500)
                assert fit['auxiliary_updates']==(300 if pool else 0)
                plan=samples.copy()
                mapping=np.array([cols.index(n) for n in pool] if pool else [0]*15)
                plan[aux,:,0]=mapping[plan[aux,:,0]]
                assert digest(plan)==fit['samples_sha256']
                hashes.add(fit['initial_sha256'])
                val=fit[split]
                assert val['first_month']==labels
                np.testing.assert_allclose(val['actual'],actual,atol=1e-13,rtol=0)
                s=add(label,seed,np.array(val['prediction']))
                for m in ('mse','mae'):
                    np.testing.assert_allclose(s[m],fit[split+'_origin_'+m],rtol=1e-10)
                    np.testing.assert_allclose(s[m],fit[split+'_'+m],rtol=2e-6,atol=1e-12)
                if split=='test':
                    audits.append(dict(label=label,seed=seed,path=path.relative_to(ROOT).as_posix(),
                                      sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                      initial=fit['initial_sha256'],schedule=fit['samples_sha256']))
            assert len(hashes)==1
        errors={k:np.stack(v) for k,v in errors.items()}
        assert all(len(v) in (1,5) for v in errors.values())
        pairs.extend(bootstrap(errors,split))
    audits=pd.DataFrame(audits)
    runs=pd.DataFrame(all_scores)
    means=runs.drop(columns='seed').groupby(['split','model']).mean()
    diff=pd.DataFrame(pairs)
    assert audits.path.nunique()==95 and audits.shape[0]==100
    audits.to_csv(OUT/'verified_fits.csv',index=False)
    runs.to_csv(OUT/'all_runs.csv',index=False)
    means.to_csv(OUT/'all_means.csv')
    diff.to_csv(OUT/'contrasts.csv',index=False)
    print(audits.path.nunique(),'unique neural fits verified.')
    print(means.loc['test'][['mse','mae','mse_h1','mae_h1']].sort_values('mse').to_string(float_format=lambda x:f'{x:.9f}'))
    print(means.loc['validation'][['mse','mae']].sort_values('mse').to_string(float_format=lambda x:f'{x:.9f}'))
if __name__=='__main__':
    with threadpool_limits(1):
        run()
