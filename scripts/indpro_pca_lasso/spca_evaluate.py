"""Check saved neural trials and separately forecast INDPRO from recent growth and factors."""
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from spca_trial import CSV,ROOT,OUT,P,build,controls,load_fredmd_vintage

def evaluate():
    pools,rank,correlations,v=build()
    d=load_fredmd_vintage(CSV,through=P['test_end']).loc[P['train_start']:]
    y=d.INDPRO.values
    panel=d[rank.index]
    tr=panel.iloc[:480]
    # At forecast origins only, replace missing transformed values with training means.
    z=((panel-tr.mean())/tr.std(ddof=0)).fillna(0.).values
    ar=np.column_stack([np.ones(len(y)),y,np.roll(y,1),np.roll(y,2)])
    records=[]
    direct=[]
    def record(label,seed,split,actual,pred):
        assert actual.shape==pred.shape==(34,3)
        err=pred-actual
        assert np.isfinite(err).all()
        records.append(dict(model=label,seed=seed,split=split,mse=np.mean(err**2),mae=np.mean(abs(err)),
                            mse_h1=np.mean(err[:,0]**2),mae_h1=np.mean(abs(err[:,0]))))
    for split,start in [('validation',480),('test',516)]:
        origins=np.arange(start-1,start+33)
        actual=y[origins[:,None]+np.arange(1,4)]
        record("zero",-1,split,actual,np.zeros_like(actual))
        for label,k in [("AR3",0),("pca",1),("spca",1),("pca",5),("spca",5)]:
            model="AR3" if not k else f"AR3_{label}_{k}"
            forecasts=[]
            for h in [1,2,3]:
                inputs=ar if not k else np.column_stack([ar,z@v[label,h][:,:k]])
                rows=np.arange(2,480-h)
                assert rows.max()+h==479
                coef=np.linalg.lstsq(inputs[rows],y[rows+h],rcond=None)[0]
                forecasts.append(inputs[origins]@coef)
            pred=np.column_stack(forecasts)
            record(model,-1,split,actual,pred)
            for i,t in enumerate(origins):
                for j in range(3):
                    direct.append(dict(model=model,origin=d.index[t].strftime("%Y-%m"),split=split,horizon=j+1,
                                       prediction=pred[i,j],actual=actual[i,j],missing_X=int(panel.iloc[t].isna().sum())))
        for seed in range(5):
            old=ROOT/"results"/"patchtst"/"fits"/str(seed)
            new=OUT/"fits"/str(seed)
            a,b=[json.loads((base/"settings.json").read_text()) for base in (old,new)]
            assert a==b
            with np.load(old/"plan.npz") as p,np.load(new/"plan.npz") as q:
                assert all(np.array_equal(p[k],q[k]) for k in ("samples","aux"))
            initial=set()
            for r in pools+[dict(condition="pca_random",reference="random",pool=controls(seed)["random"])]:
                scaled=r["condition"].startswith("spca_")
                label=r["condition"] if scaled else r["reference"]
                run=json.loads(((new if scaled else old)/f"000_{label}.json").read_text())
                assert sorted(run["pool"])==sorted(r["pool"]) and run["seed"]==seed
                assert (run["optimizer_updates"],run["target_updates"],run["auxiliary_updates"])==(500,200,300)
                initial.add(run["initial_sha256"])
                val=run[split]
                assert np.allclose(val["actual"],actual,atol=1.e-13,rtol=0)
                record(label,seed,split,actual,np.asarray(val["prediction"]))
                for m in ["mse","mae"]:
                    assert np.isclose(records[-1][m],run[split+"_"+m],rtol=2.e-6,atol=1.e-12)
            assert len(initial)==1
    (OUT/"selection.json").write_text(json.dumps(dict(pools=pools,correlations=correlations),indent=2))
    rank.to_csv(OUT/"training_scores.csv")
    pd.DataFrame(direct).to_csv(OUT/"direct_forecasts.csv",index=False)
    data=pd.DataFrame(records)
    data.to_csv(OUT/"runs.csv",index=False)
    means=data.groupby(["split","model"])[["mse","mae","mse_h1","mae_h1"]].mean()
    means.to_csv(OUT/"means.csv")
    print(pd.DataFrame(pools)[["condition","overlap","redundancy","persistence"]].to_string(index=False))
    print(means.to_string(float_format=lambda x:f"{x:.9f}"))
    for split,df in data[data.seed.ge(0)].groupby("split"):
        for key in ["unrestricted","cap_50","cap_40"]:
            for stat in ["mse","mae"]:
                t=df.pivot(index="seed",columns="model",values=stat)
                first=t["spca_"+key]
                print(split,key,stat,round(100*(first.mean()/t[key].mean()-1),3),
                      "wins vs ordinary / random",sum(first<t[key]),sum(first<t.random))

if __name__=="__main__":
    with threadpool_limits(1):
        evaluate()
