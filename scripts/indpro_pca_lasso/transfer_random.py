"""Follow-up: five fresh random orders each crossed with all seeds, with and without a cap."""
import json,sys
from threadpoolctl import threadpool_limits
import numpy as np
import pandas as pd
from transfer_design import inputs,stats,greedy,FIELDS,CAP
from transfer_scores import OUT,ROOT,P
from transfer_summary import read,digest,truth,SPLITS,METRICS,boot

FOLDER=OUT/'random_check'
DRAWS=5
def design():
    names,C,Q=inputs()
    records=[]
    for draw in range(1,DRAWS+1):
        ix=np.random.default_rng(742900+draw).permutation(len(names))
        for label,ids in [('plain',ix[:15]),('capped',greedy(ix,C))]:
            s,peak=stats(np.array([ids]),Q,C)
            assert label=='plain' or peak[0]<=CAP
            records.append(dict(draw=draw,order_seed=742900+draw,label=label,pool=sorted(names[ids].tolist()),
                                max_corr=peak[0],**dict(zip(FIELDS,s[0]))))
    FOLDER.mkdir(exist_ok=True)
    text=json.dumps(records,indent=2)
    path=FOLDER/'design.json'
    if path.exists() and path.read_text()!=text:raise RuntimeError('Random design changed.')
    path.write_text(text)
    print(pd.DataFrame(records).groupby('label')[FIELDS+['max_corr']].mean().round(4).T)

def jobs(seed,pairs,smoke):
    for r in read(FOLDER/'design.json'):
        yield r['label'],r['draw'],r['pool']

def evaluate():
    d,origins,y=truth()
    cols=['INDPRO',*inputs()[0]]
    scores={}
    checks=[]
    for seed in range(5):
        folder=FOLDER/'fits'/str(seed)
        ref=ROOT/'results'/'patchtst'/'fits'/str(seed)
        cap=read(ref/'000_cap_40.json')
        assert read(folder/'settings.json')==read(ref/'settings.json')
        with np.load(folder/'plan.npz') as a,np.load(ref/'plan.npz') as b:
            samples,aux=b['samples'],b['aux']
            assert np.array_equal(samples,a['samples']) and np.array_equal(aux,a['aux'])
            assert aux.sum()==300 and (np.bincount(samples[aux,:,0].ravel())==640).all()
        for label,j,pool in jobs(seed,0,False):
            path=folder/f'{j:03d}_{label}.json'
            r=read(path)
            assert r['seed']==seed and r['condition']==label and r['pair']==j and r['pool']==pool
            assert r['initial_sha256']==cap['initial_sha256']
            assert (r['optimizer_updates'],r['target_updates'],r['auxiliary_updates'])==(500,200,300)
            p=samples.copy()
            p[aux,:,0]=np.array([cols.index(n) for n in sorted(pool)])[p[aux,:,0]]
            assert digest(p)==r['samples_sha256']
            checks.append(dict(draw=j,label=label,seed=seed,initial=r['initial_sha256'],schedule=r['samples_sha256']))
            for k,split in enumerate(SPLITS):
                val=r[split]
                assert val['first_month']==d.index[origins[k]+1].strftime('%Y-%m').tolist()
                np.testing.assert_allclose(val['actual'],y[k],rtol=0,atol=1e-13)
                err=np.array(val['prediction'])-y[k]
                for m,fun in METRICS.items():
                    np.testing.assert_allclose(fun(err).mean(),r[f'{split}_{m}'],rtol=2.e-6)
                scores[split,label,j,seed]=err
        refs={'cap_40':cap,'direct':read(OUT/'fits'/str(seed)/'000_top_direct.json'),
              'transfer':read(OUT/'fits'/str(seed)/'000_top_transfer.json'),
              'scaled5_cap40':read(ROOT/'results'/'spca_refit'/'fits'/str(seed)/'000_spca5_cap_40.json')}
        for label,r in refs.items():
            assert r['initial_sha256']==cap['initial_sha256'] and r['optimizer_updates']==500
            for k,split in enumerate(SPLITS):
                np.testing.assert_allclose(r[split]['actual'],y[k],atol=1.e-13,rtol=0)
                scores[split,label,0,seed]=np.array(r[split]['prediction'])-y[k]
    pd.DataFrame(checks).to_csv(FOLDER/'audit.csv',index=False)
    pd.DataFrame([dict(split=s,label=l,draw=j,seed=t,mse=np.mean(e**2),mae=np.mean(abs(e)))
        for (s,l,j,t),e in scores.items()]).to_csv(FOLDER/'by_fit.csv',index=False)
    idx=boot()
    contrast=[]
    for k,split in enumerate(SPLITS):
        e={l:np.stack([[scores[split,l,j,s] for s in range(5)] for j in (range(1,DRAWS+1)
                 if l in ['plain','capped'] else [0])]) for l in ['plain','capped',*refs]}
        e['zero']=-y[k][None,None,:,:]
        for m,fun in METRICS.items():
            losses={l:fun(v).mean(3) for l,v in e.items()}
            for b in losses:
                if b=='capped':continue
                a,c=losses['capped'],losses[b]
                delta=a-c
                left,right=a.mean((0,1)),c.mean((0,1))
                pct=100*(left.mean()/right.mean()-1)
                lo,hi=np.quantile(100*(left[idx].mean(1)/right[idx].mean(1)-1),[.025,.975])
                contrast.append(dict(split=split,metric=m,reference=b,capped_mean=left.mean(),reference_mean=right.mean(),
                    pct=pct,lo=lo,hi=hi,draws_lower=int((delta.mean((1,2))<0).sum()),
                    seeds_lower=int((delta.mean((0,2))<0).sum()),runs_lower=int((delta.mean(2)<0).sum())))
    t=pd.DataFrame(contrast)
    t.to_csv(FOLDER/'contrasts.csv',index=False)
    print(t[['split','metric','reference','pct','lo','hi','draws_lower','seeds_lower']].round(3).to_string(index=False))

if __name__=='__main__':
    if sys.argv[1:]==['--design']:
        with threadpool_limits(1):design()
    elif sys.argv[1:]==['--evaluate']:
        with threadpool_limits(1):evaluate()
    else:
        import run_patchtst as runner
        runner.OUT=FOLDER
        runner.jobs=jobs
        runner.main()
