"""Freeze matched pools from training data before neural evaluation."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from pca_decomposition import load_fredmd_vintage

ROOT = Path(__file__).resolve().parent
OUT = Path(os.environ.get("PATCHTST_OUT", ROOT / "results" / "patchtst")).resolve()
SWEEP = ROOT / "results" / "threshold_sweep"
CSV = ROOT / "2026-09-md.csv"
BENCH = json.loads((ROOT / "fredmd_patchtst_seed_comparison.json").read_text())
P = BENCH["protocol"]
FIXED = ["BAA", "S&P div yield"]
CAPS = json.loads((SWEEP / "sweep_pools.json").read_text())
assert CAPS["protocol"] == P
assert hashlib.sha256(CSV.read_bytes()).hexdigest() == P["dataset"]["sha256"]
assert [r["seed"] for r in BENCH["runs"]] == list(range(5))


def controls(seed):
    pools = {r["condition"]:r["auxiliary_series"] for r in CAPS["conditions"]}
    pools["random"] = CAPS["random_controls"][seed]["auxiliary_series"]
    selected, random = BENCH["runs"][seed]["results"]
    assert pools["unrestricted"] == selected["auxiliary_series"]
    assert pools["random"] == random["auxiliary_series"]
    return {k:pools[k] for k in ["unrestricted", "random", *[f"cap_{i}" for i in range(90,39,-10)]]} | {"target_only":[]}


def design():
    train = load_fredmd_vintage(CSV, through=P["train_end"]).loc[P["train_start"]:]
    assert len(train)==480
    acf = train.corrwith(train.shift(1))
    corr = train.corr().abs()
    scores = pd.read_csv(SWEEP / "candidate_scores.csv", index_col=0)
    top = scores[scores.idiosyncratic_score.eq(0)].nlargest(40, "common_score")
    names = np.array([*top.index, *FIXED])
    cs = scores.loc[names, "common_score"].values
    ac = acf.loc[names].values
    cor = corr.loc[names, names].values
    i,j = np.triu_indices(15, 1)

    def features(ids):
        return np.column_stack([cor[ids[:,i],ids[:,j]].mean(1)/.005, cs[ids].mean(1)/.001])
    pilot = pd.read_csv(ROOT/"results/persistence/matched_linear_pilot.csv",
                        usecols=["pair","group","series","mean_acf1","mean_common_score","mean_absolute_correlation"])
    lookup = {name:k for k,name in enumerate(names)}
    pairs = np.array([sorted(lookup[n] for n in json.loads(row)) for row in pilot.series]).reshape(100,2,15)
    assert list(pilot.group)==["target_like","higher"]*100 and list(pilot.pair)==list(np.repeat(np.arange(1,101),2))
    assert (pairs[:,:,-2:]==[40,41]).all()
    flat = pairs.reshape(-1,15)
    feat = features(flat)
    assert np.allclose(feat * [.005,.001],pilot[["mean_absolute_correlation","mean_common_score"]],atol=1e-10,rtol=0)
    assert np.allclose(ac[flat].mean(1),pilot.mean_acf1,atol=1e-10,rtol=0)
    assert (np.abs(feat[::2]-feat[1::2])<=1).all()
    assert (np.abs(cs[pairs[:,0,:13]]-cs[pairs[:,1,:13]]).mean(1)<=.01).all()
    # Draw toward less persistent series from the same top 40. Impose the
    # original three tolerances against BOTH members of each saved pair.
    rng = np.random.default_rng(607)
    draws = []
    for k in range(40):
        logits = rng.gumbel(size=(20000,40)) - (3+k%5)*ac[:40]
        ids = np.argpartition(-logits,12,axis=1)[:,:13]
        m = (ac[ids].sum(1) + ac[-2:].sum())/15
        draws.append(np.sort(ids[(m>=.12)&(m<=.2)],axis=1))
    ids = np.unique(np.vstack(draws),axis=0)
    ids = np.column_stack([ids,np.tile([40,41],(len(ids),1))])
    f = features(ids)
    tree = cKDTree(f)
    chosen, used = {}, set()
    for k,(a,b) in enumerate(pairs):
        fa,fb = feat[2*k:2*k+2]
        candidates = np.array(tree.query_ball_point((fa+fb)/2,r=1,p=np.inf),dtype=int)
        dist = np.maximum(abs(f[candidates]-fa),abs(f[candidates]-fb)).max(1)
        ranks = cs[ids[candidates,:13]]
        gap = np.maximum(abs(ranks-cs[a[:13]]).mean(1),abs(ranks-cs[b[:13]]).mean(1))
        for t in np.argsort(dist+gap/.01):
            q = candidates[t]
            if q not in used and dist[t]<=1 and gap[t]<=.01:
                chosen[k] = ids[q]
                used.add(q)
                break
    rows = []
    for k,(a,b) in enumerate(pairs):
        groups = {"target_like":a,"higher":b}
        if k in chosen:
            groups["lower"] = chosen[k]
        for label, row in groups.items():
            rows.append(dict(pair=k+1,group=label,series=names[row].tolist(),mean_acf1=ac[row].mean(),
                             mean_common_score=cs[row].mean(),mean_absolute_correlation=cor[row[i],row[j]].mean(),
                             max_rank_gap=max(abs(cs[row[:13]]-cs[r[:13]]).mean() for r in groups.values())))
    return dict(target_acf1=acf["INDPRO"],draws=800000,distinct_lower_candidates=len(ids),
                complete_triples=len(chosen),pools=rows)


if __name__=="__main__":
    plan = design()
    OUT.mkdir(exist_ok=True,parents=True)
    path = OUT / "matched_design.json"
    data = json.dumps(plan,indent=2,allow_nan=False)
    if path.exists() and path.read_text()!=data:
        raise RuntimeError("Refusing to overwrite a changed design")
    path.write_text(data)
    print({k:v for k,v in plan.items() if k!="pools"})
    print(pd.DataFrame(plan["pools"]).groupby("group").mean(numeric_only=True))
