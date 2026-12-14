"""Freeze a crossed design using training-period scores only."""
import json,hashlib,sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from transfer_scores import OUT,panel,P

LABELS=['low_low','high_low','low_high','high_high']
FIELDS=['direct_rank','transfer_rank','lag1','lag2','lag3','common','lag1_sd','redundancy','outlier','direct','transfer']
BLOCKS=6
I,J=np.triu_indices(15,1)
CAP=.40
SEED=704129
def inputs():
    d,names=panel()
    s=pd.read_csv(OUT/'candidates.csv',index_col=0).loc[names]
    C=d[names].corr().abs().values
    Q=s[['direct_rank','transfer_rank','lag1','lag2','lag3','common','outlier','direct','transfer']].values
    return np.array(names),C,Q

def stats(z,Q,C):
    a=Q[z]
    m=a.mean(axis=1)
    c=C[z[:,I],z[:,J]]
    return np.column_stack([m[:,:6],a[:,:,2].std(axis=1),c.mean(axis=1),m[:,6:]]),c.max(axis=1)

def greedy(order,C):
    p=[]
    for i in order:
        if not p or np.all(C[i,p]<=CAP):
            p.append(i)
            if len(p)==15:break
    assert len(p)==15
    return p

def build():
    names,C,Q=inputs()
    rng=np.random.default_rng(SEED)
    # Avoid the exceptional NONBORRES observation for the balanced design only.
    ok=np.flatnonzero(names!='NONBORRES')
    def random_pool():
        return greedy(rng.permutation(ok),C)
    pilot=np.array([random_pool() for _ in range(2000)])
    m,_=stats(pilot,Q,C)
    print('random capped mean/SD',np.round(m.mean(0),3),np.round(m.std(0),3),flush=True)
    # Six centers use the same control targets across all four cells in a block.
    # Matching is by training statistics. Random restarts help find feasible pools.
    target=np.tile(m.mean(0),(BLOCKS,1))
    offset=np.array([-1.,.5,1.,-.5,.75,-.75])
    target[:,2:5]+=offset[:,None]*[.033,.028,.025]
    target[:,5]+=offset*.004
    target[:,7]+=offset*.004
    target[:,1]+=offset*.014
    target[:,10]+=offset*2
    goal=np.repeat(target,4,axis=0)
    directions=np.tile(np.array([[-1,-1],[1,-1],[-1,1],[1,1]]),(BLOCKS,1))
    goal[:,:2]+=directions*[.077,.057]
    goal[:,9:]+=directions*[.75,6.]
    weights=np.array([.014,.012,.012,.018,.018,.006,.028,.005,.36,.55,6.])
    repeats=24
    goal=np.repeat(goal,repeats,axis=0)
    count=len(goal)
    row=np.arange(count)
    z=pilot[:count].copy()
    def loss(ids):
        val,maximum=stats(ids,Q,C)
        return np.sum(((val-goal)/weights)**2,axis=1)+1.e6*(maximum>CAP+1.e-12)
    e=loss(z)
    best=z.copy()
    ebest=e.copy()
    for step in range(2400):
        a=z.copy()
        pos=rng.integers(0,15,count)
        ix=rng.choice(ok,count)
        a[row,pos]=ix
        f=loss(a)
        temp=3.5*(.01**(step/2400))
        choose=(f-e)<(-temp*np.log(rng.random(count)))
        z[choose]=a[choose]
        e[choose]=f[choose]
        take=e<ebest
        best[take]=z[take]
        ebest[take]=e[take]
    # Keep one diverse solution per cell. Do not inspect any fitted network results.
    used=np.zeros(len(names))
    final=[]
    for i in range(4*BLOCKS):
        ids=np.arange(i*repeats,(i+1)*repeats)
        value=ebest[ids]+.10*used[best[ids]].sum(1)
        b=best[ids[value.argmin()]]
        final.append(b)
        used[b]+=1
    pools=[]
    def append(block,label,ix,seed=None):
        ix=np.array(ix)
        val,peak=stats(ix.reshape(1,-1),Q,C)
        assert peak[0]<=CAP and len(set(ix))==15
        pools.append(dict(block=block,label=label,pool=sorted(names[ix].tolist()),seed=seed,
                          max_corr=peak[0],**dict(zip(FIELDS,val[0]))))
    for i,z in enumerate(final):
        append(i//4+1,LABELS[i%4],z)
    for k,item in enumerate(['top_direct','top_transfer']):
        append(0,item,greedy(np.argsort(-Q[:,k]),C))
    for seed in range(5):
        append(0,'random_cap',greedy(np.random.default_rng(48260+seed).permutation(len(names)),C),seed)
    f=pd.DataFrame(pools)
    trial=f[f.block>0]
    print(trial.groupby('label')[FIELDS].mean().round(4).T)
    print('largest within-set ranges',trial.groupby('block')[FIELDS].agg(np.ptp).max().round(4))
    print('unique indicators',sum(used>0),'max uses',int(used.max()),'unique pools',len(set(tuple(r['pool']) for r in pools)))
    print(f[f.block==0].groupby('label')[FIELDS].mean().round(3).T)
    for col,bit in [('direct_rank',0),('transfer_rank',1)]:
        values=trial[col].values.reshape(BLOCKS,2,2)
        print(col,'minimum separation',np.diff(values,axis=2-bit).min(),'cross gap',np.abs(np.diff(values,axis=1+bit)).max())
    design=dict(candidates_hash=hashlib.sha256((OUT/'candidates.csv').read_bytes()).hexdigest(),
                protocol=P,cap=CAP,blocks=BLOCKS,seed=SEED,pools=pools)
    path=OUT/'design.json'
    content=json.dumps(design,indent=2,allow_nan=False)
    if path.exists() and path.read_text()!=content and (OUT/'fits').exists():
        raise RuntimeError("Training design already frozen")
    path.write_text(content)
    f.assign(pool=f.pool.map(json.dumps)).to_csv(OUT/'pool_summary.csv',index=False)

def jobs(seed,pairs,smoke):
    data=json.loads((OUT/'design.json').read_text())
    assert data['protocol']==P and data['candidates_hash']==hashlib.sha256((OUT/'candidates.csv').read_bytes()).hexdigest()
    for item in data['pools']:
        if item['seed'] in (None,seed):
            yield item['label'],item['block'],item['pool']

if __name__=='__main__':
    if sys.argv[1:]==['--design']:
        with threadpool_limits(1):
            build()
    else:
        import run_patchtst as runner
        runner.jobs=jobs
        runner.OUT=OUT
        runner.main()
