"""Validate transfer runs and produce tables from monthly forecasts with no fitting."""
import json,hashlib
import pandas as pd
import numpy as np
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from transfer_design import inputs,stats,FIELDS,LABELS,CAP,BLOCKS,jobs
from transfer_scores import OUT,PRIOR,ROOT,P,CSV,load_fredmd_vintage,partial,apply_rule,forecast

SEEDS=range(5)
SPLITS=['validation','test']
METRICS={'mse':np.square,'mae':np.abs}

def read(path):
    return json.loads(path.read_text())

def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def truth():
    d=load_fredmd_vintage(CSV,through=P['test_end']).loc[P['train_start']:]
    assert len(d)==552
    origins=np.stack([np.arange(s-1,s+33) for s in (480,516)])
    y=d.INDPRO.values
    return d,origins,y[origins[:,:,None]+np.arange(1,4)]

def boot():
    # Date resampling operates on the common 34 origins, after averaging other dimensions.
    rng=np.random.default_rng(68031)
    return ((rng.integers(0,34,size=(10000,6,1))+np.arange(6))%34).reshape(-1,36)[:,:34]

def validate():
    d,origins,y=truth()
    names,C,Q=inputs()
    cols=['INDPRO',*names]
    checks=[]
    values={}
    plan=read(OUT/'design.json')
    for r in plan['pools']:
        ix=np.array([list(names).index(n) for n in r['pool']])
        st,m=stats(ix[None,:],Q,C)
        assert len(set(ix))==15 and m[0]<=CAP
        np.testing.assert_allclose(st[0],[r[f] for f in FIELDS],atol=1.e-11)
    assert len({tuple(r['pool']) for r in plan['pools']})==31
    f=pd.DataFrame(plan['pools']).query('block>0')
    for b in range(1,BLOCKS+1):
        r=f[f.block==b].set_index('label').loc[LABELS]
        for col,j in [('direct_rank',1),('transfer_rank',0)]:
            g=r[col].values.reshape(2,2)
            assert np.diff(g,axis=j).min()>.10 and abs(np.diff(g,axis=1-j)).max()<.015
        assert r.lag1.max()-r.lag1.min()<.016 and np.ptp(r.redundancy.values)<.004
    f.groupby('label')[FIELDS+['max_corr']].mean().to_csv(OUT/'balance.csv')
    for seed in SEEDS:
        ref=ROOT/'results'/'patchtst'/'fits'/str(seed)
        folder=OUT/'fits'/str(seed)
        old=read(ref/'000_cap_40.json')
        setup=read(ref/'settings.json')
        assert read(folder/'settings.json')==setup and setup['protocol']==P
        with np.load(ref/'plan.npz') as a,np.load(folder/'plan.npz') as b:
            samples,aux=a['samples'],a['aux']
            assert np.array_equal(samples,b['samples']) and np.array_equal(aux,b['aux'])
            assert digest(samples)==setup['plan_sha256']
            assert (np.bincount(samples[aux,:,0].ravel())==640).all() and aux.sum()==300
        for label,block,pool in [*jobs(seed,0,False),('cap_40',0,old['pool']),
                                ('random',0,read(ref/'000_random.json')['pool'])]:
            source=ref if label in ('cap_40','random') else folder
            path=source/f'{block:03d}_{label}.json'
            run=read(path)
            assert run['initial_sha256']==old['initial_sha256']
            assert run['seed']==seed and run['pair']==block and run['condition']==label and run['pool']==pool
            assert (run['optimizer_updates'],run['target_updates'],run['auxiliary_updates'])==(500,200,300)
            actual=samples.copy()
            mapping=np.array([cols.index(n) for n in sorted(pool)])
            actual[aux,:,0]=mapping[actual[aux,:,0]]
            assert digest(actual)==run['samples_sha256']
            checks.append(dict(label=label,block=block,seed=seed,
                path=path.relative_to(ROOT).as_posix(),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                init=run['initial_sha256'],samples=run['samples_sha256']))
            for k,split in enumerate(SPLITS):
                obs=run[split]
                assert obs['first_month']==d.index[origins[k]+1].strftime('%Y-%m').tolist()
                np.testing.assert_allclose(obs['actual'],y[k],atol=1.e-13,rtol=0)
                pred=np.asarray(obs['prediction'])
                assert np.isfinite(pred).all() and pred.shape==(34,3)
                for m,fun in METRICS.items():
                    e=fun(pred-y[k]).mean()
                    np.testing.assert_allclose(e,run[f'{split}_origin_{m}'],rtol=1e-10)
                    np.testing.assert_allclose(e,run[f'{split}_{m}'],rtol=2.e-6)
                values[split,label,block,seed]=pred-y[k]
    assert len(checks)==145 and len(values)==290
    pd.DataFrame(checks).to_csv(OUT/'audit.csv',index=False)
    pd.DataFrame([dict(split=s,label=l,block=b,seed=t,mse=np.mean(e**2),mae=np.mean(abs(e)))
        for (s,l,b,t),e in values.items()]).to_csv(OUT/'by_fit.csv',index=False)
    return values,y

def compare(values,y):
    table,contrasts,detail=[],[],[]
    idx=boot()
    for k,split in enumerate(SPLITS):
        # Arrays have block, seed, origin, horizon axes. All contrasts pair like with like.
        scores={l:np.stack([[values[split,l,b,s] for s in SEEDS] for b in (range(1,BLOCKS+1)
                     if l in LABELS else [0])]) for l in [*LABELS,'cap_40','random','random_cap','top_direct','top_transfer']}
        scores['zero']=-y[k][None,None,:,:]
        for h in range(4):
            sl=slice(h-1,h) if h else slice(None)
            for m,fun in METRICS.items():
                z={l:fun(v[:,:,:,sl]).mean(axis=3) for l,v in scores.items()}
                for axis,low,high in [('direct',['low_low','low_high'],['high_low','high_high']),
                                      ('transfer',['low_low','high_low'],['low_high','high_high'])]:
                    z[axis+'_low']=sum(z[v] for v in low)/2
                    z[axis+'_high']=sum(z[v] for v in high)/2
                for label,loss in z.items():
                    table.append(dict(split=split,horizon=h,label=label,metric=m,loss=loss.mean()))
                pairs=[('direct_high','direct_low'),('transfer_high','transfer_low'),
                       ('high_high','low_low'),('high_low','low_low'),('high_high','low_high'),
                       ('low_high','low_low'),('high_high','high_low'),
                       *[(a,b) for a in ['top_direct','top_transfer','random_cap','cap_40']
                         for b in ['random_cap','random','cap_40','zero'] if a!=b]]
                for a,b in pairs:
                    x,w=z[a],z[b]
                    diff=x-w
                    left,right=x.mean((0,1)),w.mean((0,1))
                    change=100*(left.mean()/right.mean()-1)
                    if h==0:
                        q=100*(left[idx].mean(1)/right[idx].mean(1)-1)
                        lo,hi=np.quantile(q,[.025,.975])
                        for i,block in enumerate(diff):
                            for j,seed in enumerate(block):
                                detail.append(dict(split=split,first=a,second=b,metric=m,block=i+1 if len(diff)>1 else 0,
                                                   seed=j,difference=seed.mean()))
                    else:
                        lo=hi=np.nan
                    contrasts.append(dict(split=split,horizon=h,first=a,second=b,metric=m,
                         first_loss=x.mean(),second_loss=w.mean(),change_pct=change,
                         block_low=lo,block_high=hi,lower_sets=int((diff.mean((1,2))<0).sum()),
                         sets=len(diff),lower_seeds=int((diff.mean((0,2))<0).sum()),
                         lower_origins=int((left<right).sum())))
    table=pd.DataFrame(table).pivot(index=['split','label','horizon'],columns='metric',values='loss').reset_index()
    table.to_csv(OUT/'means.csv',index=False)
    contrasts=pd.DataFrame(contrasts)
    contrasts.to_csv(OUT/'contrasts.csv',index=False)
    pd.DataFrame(detail).to_csv(OUT/'paired_effects.csv',index=False)
    print(table.query('horizon==0').to_string(index=False,float_format=lambda x:f'{x:.9f}'))
    print(contrasts[(contrasts.horizon==0)&(contrasts['first'].isin(['transfer_high','direct_high']))][
        ['split','first','metric','change_pct','block_low','block_high','lower_sets','lower_seeds']].round(3).to_string(index=False))

def check_probes():
    d,origins,actual=truth()
    info=pd.read_csv(OUT/'candidates.csv',index_col=0)
    names=info.index.tolist()
    predictions=[]
    rows=[]
    for seed in SEEDS:
        src=ROOT/'results'/'patchtst'/'fits'/str(seed)
        with np.load(OUT/'probe'/f'{seed}.npz') as v,np.load(src/'plan.npz') as plan:
            assert int(v['seed'])==seed and v['names'].tolist()==['INDPRO',*names]
            assert str(v['initial'])==read(src/'000_cap_40.json')['initial_sha256']
            assert v['splits'].tolist()==SPLITS and np.array_equal(origins,v['origins'])
            np.testing.assert_allclose(v['actual'],actual,atol=1.e-13,rtol=0)
            samples=plan['samples']
            pool=samples[plan['aux']].reshape(-1,2)
            assert np.array_equal(pool[pool[:,0]==0,1].reshape(20,32),v['dates'])
            assert np.array_equal(samples[~plan['aux'],:,1],v['initial_dates'])
            preds=np.concatenate([v['warm'][None],v['forecast']])
            assert preds.shape==(126,2,34,3) and np.isfinite(preds).all()
            predictions.append(preds)
            for k,split in enumerate(SPLITS):
                for i,series in enumerate(['no_update','INDPRO',*names]):
                    e=preds[i,k]-actual[k]
                    rows.append(dict(split=split,seed=seed,series=series,mse=np.mean(e**2),mae=np.mean(abs(e))))
    raw=pd.DataFrame(rows)
    raw.to_csv(OUT/'probe_by_seed.csv',index=False)
    return info,np.stack(predictions)

def interventions():
    d,origins,actual=truth()
    info,predictions=check_probes()
    names=info.index.tolist()
    y,x=d.INDPRO.values,d[names].values
    control=info[['lag1','lag2','lag3','abs_lag1','mean_abs_corr','common']].to_numpy().T
    stats=[]
    summaries=[]
    data=[]
    q=len(names)//4
    for split,ix in enumerate(origins):
        # A fixed 2019 training window and the same origins as the neural models.
        out=forecast(y,x,479,ix)
        ar,direct,truths=[np.stack(a,axis=1) for a in zip(*out)]
        tr=apply_rule(x,y,479,ix,24,.1)
        np.testing.assert_array_equal(truths,actual[split])
        for metric,fun in METRICS.items():
            loss=fun(predictions[:,:,split]-truths).mean((3,2))
            means=loss.mean(0)
            # Positive changes here indicate lower error, including vs 20 more target steps.
            gains=100*(1-means[2:]/means[1])
            own=100*(1-means[2:]/means[0])
            lc=fun(ar-truths).sum(0)
            actual_direct=100*(1-fun(direct-truths[:,:,None]).sum(0)/lc[:,None]).mean(0)
            actual_transfer=100*(1-fun(tr-truths[:,:,None]).sum(0)/lc[:,None]).mean(0)
            tmp=pd.DataFrame(dict(split=SPLITS[split],metric=metric,series=names,
                training_direct=info.direct.values,training_transfer=info.transfer.values,
                direct_heldout=actual_direct,transfer_heldout=actual_transfer,
                probe_loss=means[2:],probe_gain_vs_target=gains,probe_gain_vs_warm=own))
            data.append(tmp)
            for name,score in [('direct',info.direct.values),('transfer',info.transfer.values),
                               ('short',info.short.values),('lag1',info.lag1.values),
                               ('common',info.common.values),('realized_direct',actual_direct),
                               ('realized_transfer',actual_transfer)]:
                order=np.argsort(score)
                top,bottom=order[-q:],order[:q]
                per_seed=np.array([partial(score,-v[2:]) for v in loss])
                omit=np.array([partial(score,-np.delete(loss,s,axis=0)[:,2:].mean(0)) for s in SEEDS])
                corr=partial(score,gains)
                adj=partial(score,gains,control) if name not in ['lag1','common'] else np.nan
                stats.append(dict(split=SPLITS[split],metric=metric,predictor=name,rho_neural=corr,
                    rho_neural_adjusted=adj,seed_min=per_seed.min(),seed_max=per_seed.max(),
                    omit_seed_min=omit.min(),omit_seed_max=omit.max(),seeds_positive=(per_seed>0).sum(),
                    rho_direct=partial(score,actual_direct),rho_transfer=partial(score,actual_transfer),
                    top_loss=means[2:][top].mean(),bottom_loss=means[2:][bottom].mean(),
                    top_vs_bottom_pct=100*(means[2:][top].mean()/means[2:][bottom].mean()-1),
                    top31_overlap=len(set(top)&set(np.argsort(gains)[-q:]))))
            summaries.append(dict(split=SPLITS[split],metric=metric,warm=means[0],extra_target=means[1],
                               average_candidate=means[2:].mean(),num_better_than_warm=sum(own>0),
                               num_better_than_target=sum(gains>0)))
    tab=pd.concat(data)
    tab.to_csv(OUT/'probe_candidates.csv',index=False)
    corr=pd.DataFrame(stats)
    corr.to_csv(OUT/'probe_correlations.csv',index=False)
    summary=pd.DataFrame(summaries)
    summary.to_csv(OUT/'probe_controls.csv',index=False)
    print(corr[['split','metric','predictor','rho_neural','rho_neural_adjusted','rho_direct','rho_transfer',
                'top_vs_bottom_pct','seeds_positive']].round(3).to_string(index=False))
    print(summary.to_string(index=False,float_format=lambda x:f'{x:.9f}'))

if __name__=='__main__':
    import sys
    with threadpool_limits(1):
        if '--probe-only' not in sys.argv:
            compare(*validate())
        if '--pools-only' not in sys.argv:
            interventions()
