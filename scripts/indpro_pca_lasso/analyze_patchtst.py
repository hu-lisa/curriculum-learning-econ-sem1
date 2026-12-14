"""Audit all completed fits, then compare paired forecasts in log-growth units."""
import hashlib
import json
import numpy as np
import pandas as pd

from patchtst_design import BENCH, CSV, FIXED, OUT, P, SWEEP, controls, load_fredmd_vintage

KEYS = ["condition","pair","seed"]
METRICS = ["mse","mae","forecast_rms","sensitivity","abs_sensitivity","sensitivity_h1"]

def summary(frame):
    y = frame.actual.to_numpy()
    p = frame.prediction.to_numpy()
    d = frame.sensitivity.to_numpy()
    return dict(mse=np.mean((p-y)**2),mae=np.mean(abs(p-y)),forecast_rms=np.sqrt(np.mean(p**2)),
                sensitivity=d.mean(),abs_sensitivity=abs(d).mean(),sensitivity_h1=d[frame.horizon==1].mean() if (frame.horizon==1).any() else np.nan,
                excess_mse=np.mean(p**2-2*y*p),power=np.mean(p**2),alignment=np.mean(2*y*p),
                abs_beat_zero=np.mean(abs(y-p)<abs(y)))

def evaluate(ref, split, y, start):
    val = ref[split]
    a,p,d = (np.asarray(val[k]) for k in ("actual","prediction","sensitivity"))
    assert (a.shape==p.shape==d.shape==(34,3)) and np.isfinite([a,p,d]).all()
    assert np.allclose(a,np.lib.stride_tricks.sliding_window_view(y.iloc[start:start+36].values,3),rtol=0,atol=1e-14)
    assert val["first_month"]==list(y.index[start:start+34].strftime("%Y-%m"))
    past = y.iloc[start-1:start+33]
    data = dict(split=split,**{k:ref[k] for k in KEYS})
    frame = pd.DataFrame(dict(**data,origin=np.repeat(past.index.strftime("%Y-%m"),3),
                            latest=np.repeat(past.values,3),horizon=np.tile([1,2,3],34),
                            month=y.index[(start+np.arange(34)[:,None]+np.arange(3)).ravel()].strftime("%Y-%m"),
                            actual=a.ravel(),prediction=p.ravel(),sensitivity=d.ravel()))
    frame["error"] = frame.prediction-frame.actual
    full = summary(frame)
    for m in ["mse","mae"]:
        assert np.isclose(full[m],ref[split+"_origin_"+m],rtol=1e-10,atol=1e-14)
    hrows = [dict(**data,horizon=h,**summary(part)) for h,part in frame.groupby("horizon")]
    return frame,dict(**data,**full,runner_mse=ref[split+"_mse"],runner_mae=ref[split+"_mae"]),hrows

def compare(frame, label, other):
    first = frame[frame.condition==label].set_index(["pair","seed","split"])
    second = frame[frame.condition==other].set_index(["pair","seed","split"])
    ids = first.index.intersection(second.index)
    delta = first.loc[ids,METRICS]-second.loc[ids,METRICS]
    delta["contrast"] = label + "_minus_" + other
    return delta.reset_index()

def collect(n):
    plan = json.loads((OUT/"matched_design.json").read_text())
    testpools = {(r["pair"],r["group"]):r["series"] for r in plan["pools"] if r["pair"]<=n}
    panel = load_fredmd_vintage(CSV,through=P["test_end"]).loc[P["train_start"]:]
    train = panel.loc[:P["train_end"]]
    column_id = {name:k+1 for k,name in enumerate(sorted(c for c in train
                       if c!="INDPRO" and train[c].notna().all()))}
    corr = train.corr().abs()
    acf = train.corrwith(train.shift(1))
    scores = pd.read_csv(SWEEP/"candidate_scores.csv",index_col=0)
    frames,rows,hr,rep,pools = [],[],[],[],[]
    hashes = set()
    for seed in range(5):
        folder = OUT/"fits"/str(seed)
        with np.load(folder/"plan.npz") as batch:
            s,aux = batch["samples"],batch["aux"]
        checks = json.loads((folder/"settings.json").read_text())
        assert checks["protocol"]==P and checks["seed"]==seed
        assert checks["plan_sha256"]==hashlib.sha256(s.tobytes()).hexdigest()
        assert checks["threads"]==1 and checks["device"]=="cpu"
        assert abs(checks["training_mean"]-train.INDPRO.mean())<1e-13
        assert abs(checks["training_scale"]-train.INDPRO.std(ddof=0))<1e-13
        assert s.shape==(500,32,2) and np.all(s[~aux,:,0]==0)
        assert aux.sum()==300 and (np.bincount(s[aux,:,0].ravel())==640).all()
        assert 24<=s[:,:,1].min()<=s[:,:,1].max()<=477
        expected = {(0,k):v for k,v in controls(seed).items()} | testpools
        init = set()
        for (pair,label),pool in expected.items():
            file = folder/f"{pair:03d}_{label}.json"
            r = json.loads(file.read_text())
            assert (seed,label,pair,pool)==(r["seed"],r["condition"],r["pair"],r["pool"])
            assert (r["target_updates"],r["auxiliary_updates"],r["optimizer_updates"])==((200,300,500) if pool else (500,0,500))
            samples = s.copy()
            mapping = np.array([column_id[k] for k in sorted(pool)] or [0]*15)
            samples[aux,:,0] = mapping[s[aux,:,0]]
            assert hashlib.sha256(samples.tobytes()).hexdigest()==r["samples_sha256"]
            init.add(r["initial_sha256"])
            item = {k:r[k] for k in KEYS}
            if pool:
                assert len(set(pool))==len(pool)==15 and "INDPRO" not in pool
                c = corr.loc[pool,pool].values[np.triu_indices(15,1)]
                item.update(mean_acf1=acf[pool].mean(),redundancy=c.mean(),max_corr=c.max(),
                            common=scores.loc[pool,"common_score"].mean(),lasso_kept=len(set(pool)&set(FIXED)))
                if label.startswith("cap_"):
                    assert c.max()<=int(label[-2:])/100+1e-9
            pools.append(dict(**item,seconds=r["seconds"],series=json.dumps(pool)))
            for split,start in [("validation",480),("test",516)]:
                z,m,h = evaluate(r,split,panel.INDPRO,start)
                frames.append(z)
                rows.append(m)
                hr.extend(h)
                if label in ["unrestricted","random"]:
                    b = BENCH["runs"][seed]["results"][int(label=="random")]
                    for metric in ["mse","mae"]:
                        key = split+"_"+metric
                        rep.append(dict(seed=seed,condition=label,split=split,metric=metric,
                                        archived=b[key],runner=r[key],origin=m[metric],relative_change=r[key]/b[key]-1))
        assert len(init)==1
        hashes.update(init)
    assert len(hashes)==5
    for z in frames[:2]:
        zero = z.copy()
        zero["condition"],zero["seed"],zero["prediction"],zero["sensitivity"],zero["error"]="zero",-1,0.,0.,-zero.actual
        data = zero.iloc[0][KEYS+["split"]].to_dict()
        frames.append(zero)
        rows.append(dict(**data,**summary(zero)))
        hr.extend(dict(**data,horizon=h,**summary(part)) for h,part in zero.groupby("horizon"))
    return pd.concat(frames,ignore_index=True),pd.DataFrame(rows),pd.DataFrame(hr),pd.DataFrame(rep),pd.DataFrame(pools)

def run(n):
    z,f,h,rep,pools = collect(n)
    assert len(z)==(len(pools)+1)*204
    assert np.allclose(f.mse-f.excess_mse, np.where(f.split.eq("test"),.000030610210418,.000889275848685),rtol=1e-8)
    for k in ["mse","mae"]:
        rows = f[f.condition!="zero"]
        assert np.allclose(rows[k],rows["runner_"+k],rtol=2e-6,atol=1e-12)
    panels = {"by_fit":f, "horizons_by_fit":h,"replication":rep,"pool_stats":pools}
    z.to_csv(OUT/"per_origin.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    matched = pd.concat([compare(f,k,b) for k,b in [
        ("higher","target_like"),("lower","target_like"),("higher","lower"),
        ("unrestricted","random"),("unrestricted","target_only"),("random","target_only"),
        *[(f"cap_{c}",b) for c in range(90,39,-10) for b in ["unrestricted","random"]]
    ]],ignore_index=True)
    panels["differences"]=matched
    for var in ["pair","seed"]:
        panels["differences_by_"+var]=matched.groupby(["contrast","split",var])[METRICS].mean().reset_index()
    summaries = []
    for (contrast,split),d in matched.groupby(["contrast","split"]):
        first,second = contrast.split("_minus_")
        comp = f[f.split.eq(split)&f.pair.isin(d.pair)&f.condition.isin([first,second])]
        for key in METRICS:
            a,b = [comp.loc[comp.condition==c,key].mean() for c in (first,second)]
            dpool,dseed = d.groupby("pair")[key].mean(),d.groupby("seed")[key].mean()
            assert np.isclose(a-b,d[key].mean())
            summaries.append(dict(contrast=contrast,split=split,metric=key,first=a,second=b,
                                  difference=a-b,percent=100*(a/b-1) if b else np.nan,
                                  fits_per_group=len(d),pairs=len(dpool),seeds=len(dseed),
                                  first_smaller=int((d[key]<0).sum()),pairs_smaller=int((dpool<0).sum()),
                                  seeds_smaller=int((dseed<0).sum()),ties=int((d[key]==0).sum())))
    panels["contrasts"]=pd.DataFrame(summaries)
    cols = METRICS+["power","alignment","excess_mse","abs_beat_zero"]
    panels["means"]=f.groupby(["split","condition"])[cols].mean().join(f.groupby(["split","condition"]).size().rename("fits")).reset_index()
    panels["horizons"]=h.groupby(["split","condition","horizon"])[[c for c in cols if c!="sensitivity_h1"]].mean().reset_index()
    triple = f[f.pair.isin(f.loc[f.condition.eq("lower"),"pair"])]
    panels["complete_triples"]=triple.groupby(["split","condition"])[cols].mean().reset_index()
    panels["balance"]=pools.groupby("condition")[["mean_acf1","redundancy","common","lasso_kept"]].mean().reset_index()
    panels["triple_balance"]=pools[pools.pair.isin(triple.pair)].groupby("condition")[["mean_acf1","redundancy","common","lasso_kept"]].mean().reset_index()
    z["year"]=z.month.str[:4]
    z["sq"]=z.error**2
    z["ab"]=z.error.abs()
    panels["year_of_outcome"]=z.groupby(["split","condition","year"]).agg(mse=("sq","mean"),mae=("ab","mean")).reset_index()
    # Forecast origins are shared. Average over fits before counting origin wins.
    by_origin=z.groupby(["split","condition","origin"]).agg(mse=("sq","mean"),mae=("ab","mean"),latest=("latest","first"),slope=("sensitivity","mean")).reset_index()
    panels["by_origin"]=by_origin
    for key,df in panels.items():
        df.to_csv(OUT/f"{key}.csv",index=False)
    print(f"Verified {len(pools)} fits. Median time {pools.seconds.median():.1f}s.")
    print("Largest absolute difference in relative terms vs archive",rep.relative_change.abs().max())
    print(panels["means"][["split","condition","fits","mse","mae","forecast_rms","sensitivity_h1"]].to_string(index=False,float_format=lambda x:f"{x:.9f}"))
    if n:
        key=panels["contrasts"]
        print(key[key.contrast.isin(["higher_minus_target_like","lower_minus_target_like"]) & key.metric.isin(["mse","mae","sensitivity_h1","forecast_rms"])].to_string(index=False))
    return panels

if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs",type=int,required=True)
    run(parser.parse_args().pairs)
