"""Selection experiment inspired by Huang et al. (2022), doi:10.1287/mnsc.2021.4020.
Only the PC ranking changes. Scaling is used during factor extraction only.
Run spca_trial.py --seed 0 through --seed 4, then spca_evaluate.py.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from patchtst_design import CSV,P,SWEEP,ROOT,controls,load_fredmd_vintage
from run_redundancy_sweep import select_capped_pool

OUT=ROOT/"results"/"spca_trial"
CAPS={"unrestricted":1.0,"cap_50":.50,"cap_40":.40}

def build():
    scores=pd.read_csv(SWEEP/"candidate_scores.csv",index_col=0)
    names=scores.index.tolist()
    anchors=scores[scores.idiosyncratic_score>0].sort_values("idiosyncratic_score",ascending=False).index.tolist()
    assert anchors==["S&P div yield","BAA"] and len(names)==124
    d=load_fredmd_vintage(CSV,through=P["train_end"]).loc[P["train_start"]:]
    tr=d[names]
    assert tr.notna().all().all() and len(tr)==480
    z=((tr-tr.mean())/tr.std(ddof=0)).values
    c=tr.corr().abs()
    acf=tr.corrwith(tr.shift())
    records=[]
    V={}
    ranks=pd.DataFrame(index=scores.index)
    for h in (1,2,3):
        y=d.INDPRO.values[h:]
        x=z[:-h]-z[:-h].mean(0)
        b=x.T@(y-y.mean())/np.sum(x*x,axis=0)
        ranks[f"slope_{h}"]=b
        for label,w in [("pca",np.ones_like(b)),("spca",b)]:
            # Centered, standardized once. Re-standardization would erase the weights.
            _,_,vt=np.linalg.svd(z*w,full_matrices=False)
            V[label,h]=w[:,None]*vt[:5].T
            ranks[f"{label}_{h}"]=abs(vt[0])
        corr=abs(np.corrcoef(z@V["pca",h][:,0],z@V["spca",h][:,0])[0,1])
        records.append(dict(horizon=h,absolute_pc1_correlation=corr))
    pools=[]
    for label in ["pca","spca"]:
        # Mean absolute PC1 direction coefficients in the extraction space.
        score=ranks[[f"{label}_{i}" for i in [1,2,3]]].mean(axis=1)
        ranks[label+"_score"]=score
        ranked=list(dict.fromkeys([*anchors,*score.sort_values(ascending=False).index]))
        for key,cap in CAPS.items():
            pool=select_capped_pool(ranked,c,cap,15)
            ref=controls(0)[key]
            assert len(pool)==15 and (label!="pca" or set(ref)==set(pool))
            pairs=c.loc[pool,pool].values[np.triu_indices(15,1)]
            pools.append(dict(condition=label+"_"+key,reference=key,pool=pool,
                       overlap=len(set(pool)&set(ref)),redundancy=pairs.mean(),persistence=acf.loc[pool].mean(),
                       removed=sorted(set(ref)-set(pool)),added=sorted(set(pool)-set(ref))))
    return pools,ranks,records,V

if __name__=="__main__":
    import run_patchtst as runner
    with threadpool_limits(1):
        pools,ranks,records,_=build()
    def tasks(seed,pairs,smoke):
        for r in pools:
            if r["condition"].startswith("spca_"):
                yield r["condition"],0,r["pool"]
    # Only this process uses the custom job list and a fresh output path.
    runner.jobs=tasks
    runner.OUT=OUT
    runner.main()
