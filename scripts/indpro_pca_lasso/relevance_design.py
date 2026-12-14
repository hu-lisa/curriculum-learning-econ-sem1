"""Choose high, middle and low common-score pools using only the training vintage."""
from pathlib import Path
import hashlib
import json
import os

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from pca_decomposition import load_fredmd_vintage, score_auxiliary_series
from patchtst_design import CSV, P, FIXED, SWEEP, ROOT

OUT = Path(os.environ.get("RELEVANCE_OUT", ROOT/"results"/"economic_relevance")).resolve()
LABELS = ("low","middle","high","no_lasso")
BLOCKS = 20
SEEDS = list(range(5))
I,J = np.triu_indices(15,1)
FIELDS = ["common","lag1","lag2","lag3","redundancy","lag1_sd","max_corr"]
# Maximum within-block ranges, in the order of FIELDS after 'common'.
TOL = np.array([.005,.015,.015,.004,.025,.075])
SWAP = np.array([.0035,.010,.025,.025,.005,.025,.075])


def inputs(refit=False):
    panel=load_fredmd_vintage(CSV,through=P["train_end"]).loc[P["train_start"]:]
    assert len(panel)==480
    scores=pd.read_csv(SWEEP/"candidate_scores.csv",index_col=0)
    if refit:
        fresh=score_auxiliary_series(CSV,"INDPRO",train_start=P["train_start"],train_end=P["train_end"],
                                     horizons=P["scoring_horizons"],cv_splits=P["cv_splits"]).scores
        assert set(fresh.index)==set(scores.index)
        np.testing.assert_allclose(fresh.to_numpy(),scores.loc[fresh.index,fresh.columns].to_numpy(),atol=1.e-8,rtol=1.e-6)
    assert set(scores.index[scores.idiosyncratic_score>0])==set(FIXED)
    names=np.array(sorted(set(scores.index)-set(FIXED))+FIXED)
    x=panel[names]
    ac=np.array([x.corrwith(x.shift(h)).to_numpy() for h in [1,2,3]]).T
    return names,scores.loc[names,"common_score"].to_numpy(),ac,x.corr().abs().to_numpy()


def statistics(ids,score,ac,corr):
    c=corr[ids[:,I],ids[:,J]]
    a=ac[ids]
    return np.column_stack([score[ids].mean(1),a.mean(1),c.mean(1),a[:,:,0].std(1),c.max(1)])


def draw(n,score,ac,corr,seed=315088):
    ids,m=[],[]
    rng=np.random.default_rng(seed)
    for _ in range(60):
        ix=np.argpartition(rng.random((10000,n)),12,axis=1)[:,:13]
        z=np.column_stack([np.sort(ix,1),np.tile([n,n+1],(len(ix),1))]).astype(np.int16)
        ids.append(z)
        m.append(statistics(z,score,ac,corr))
    return np.concatenate(ids),np.concatenate(m)


def find_triples(z,m,ac):
    low=np.flatnonzero(m[:,0]<.070)
    high=np.flatnonzero(m[:,0]>.120)
    mid=np.flatnonzero(abs(m[:,0]-.095)<.005)
    v=m[:,1:]/TOL
    dl,il=cKDTree(v[low]).query(v[mid],p=np.inf,distance_upper_bound=1.)
    dh,ih=cKDTree(v[high]).query(v[mid],p=np.inf,distance_upper_bound=1.)
    ok=np.flatnonzero((dl<1)&(dh<1))
    triples=np.column_stack([low[il[ok]],mid[ok],high[ih[ok]]])
    # Check low vs high directly as well as both against the middle tier.
    triples=triples[(np.ptp(v[triples],axis=1)<=1).all(1)]
    distributions=np.sort(ac[z[triples],0],axis=2)
    distance=np.ptp(distributions,axis=1).mean(1)
    return triples[distance<=.105]


def options(z,m,triples,n,score,ac,corr):
    pairs=np.column_stack(np.triu_indices(n,1))
    ok=(np.abs(score[pairs].sum(1)-score[-2:].sum())/15<=SWAP[0])
    ok &= (np.abs(ac[pairs].sum(1)-ac[-2:].sum(0))/15<=SWAP[1:4]).all(1)
    ok &= np.max(abs(np.sort(ac[pairs,0],axis=1)-np.sort(ac[-2:,0])),axis=1)<=.22
    entries=[]
    for a,b in pairs[ok]:
        middle=z[triples[:,1]]
        alt=middle.copy()
        # BAA shares its slot with the replacement with the higher common score.
        alt[:,-2:]=[a,b] if score[a]>=score[b] else [b,a]
        error=statistics(alt,score,ac,corr)-m[triples[:,1]]
        keep=~np.isin(middle,[a,b]).any(1)&(abs(error)<=SWAP).all(1)
        for idx in np.flatnonzero(keep):
            entries.append((idx,alt[idx],error[idx],(int(a),int(b))))
    return entries


def choose(triples,entries,m,z,ac):
    # Prefer balance in each block and in aggregate, penalize repeated controls.
    ti=np.array([x[0] for x in entries])
    swaps=np.array([x[2] for x in entries])/SWAP
    t=triples[ti]
    gap=(m[t[:,2],1:]-m[t[:,0],1:])/TOL
    curvature=(m[t[:,1],1:]-(m[t[:,0],1:]+m[t[:,2],1:])/2)/TOL
    dist=np.ptp(np.sort(ac[z[t],0],axis=2),axis=1).mean(1)
    vectors=np.column_stack([gap,curvature,swaps])
    weight=np.array([3,1,1,3,.5,.3]*2+[3,3,1,1,3,.5,.3])
    cost=(vectors**2*weight).sum(1)+3*(dist/.10)**2
    chosen=[]
    available=np.ones(len(entries),dtype=bool)
    total=np.zeros(len(weight))
    repeat=np.zeros(len(entries))
    for _ in range(BLOCKS):
        balance=((total+vectors)**2*weight).sum(1)
        k=np.argmin(np.where(available,cost+1.7*balance+repeat,np.inf))
        if not available[k]:
            raise ValueError("Too few distinct triples")
        chosen.append(entries[k])
        total+=vectors[k]
        # Distinct full pools in each block. Encourage different replacements.
        available &= ~np.isin(t,t[k]).any(1)
        repeat += np.array([3.0*(x[3]==entries[k][3]) for x in entries])
    return chosen

def design():
    names,score,ac,corr=inputs(True)
    n=len(names)-2
    z,m=draw(n,score,ac,corr)
    trials=find_triples(z,m,ac)
    entries=options(z,m,trials,n,score,ac,corr)
    print("Eligible triples / eligible counterfactuals",len(trials),len(entries))
    selected=choose(trials,entries,m,z,ac)
    rows=[]
    for block,(idx,alt,_,_) in enumerate(selected,1):
        groups=np.vstack([z[trials[idx]],alt])
        stats=statistics(groups,score,ac,corr)
        for key,ids,row in zip(LABELS,groups,stats):
            rows.append(dict(block=block,condition=key,series=names[ids].tolist(),**dict(zip(FIELDS,row))))
    assert len({tuple(sorted(x["series"])) for x in rows})==4*BLOCKS
    print(pd.DataFrame(rows).groupby("condition")[FIELDS].mean().round(6).to_string())
    print(pd.Series([', '.join(r["series"][-2:]) for r in rows if r["condition"]=="no_lasso"]).value_counts())
    return dict(protocol=P,common_persistence_correlation=np.corrcoef(score,ac[:,0])[0,1],
                design_seed=315088,draws=len(z),eligible_triples=len(trials),eligible_swaps=len(entries),
                blocks=BLOCKS,seeds=SEEDS,main_range_limits=dict(zip(FIELDS[1:],TOL)),
                swap_range_limits=dict(zip(FIELDS,SWAP)),pools=rows)


if __name__=="__main__":
    with threadpool_limits(1):
        plan=design()
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/"design.json"
    content=json.dumps(plan,indent=2,allow_nan=False)
    if path.exists() and path.read_text()!=content:
        raise RuntimeError("Use a fresh output directory for a different design.")
    if not path.exists():
        path.write_text(content)
    print(hashlib.sha256(path.read_bytes()).hexdigest())
