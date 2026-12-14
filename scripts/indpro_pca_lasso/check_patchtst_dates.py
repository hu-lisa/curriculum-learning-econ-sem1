"""Descriptive checks on the limited number of shared, overlapping origins.

Comparisons average the paired losses over seeds and pools before resampling
dates. The circular-block ranges measure sensitivity to the observed dates.
They are not formal confidence intervals and do not include vintage risk.
"""
import numpy as np
import pandas as pd

from patchtst_design import OUT, P, CSV, load_fredmd_vintage

def date_checks():
    panel = load_fredmd_vintage(CSV,through=P["test_end"]).loc[P["train_start"]:]
    y = panel.INDPRO.to_numpy()
    lagrows = []
    for split,start,stop in [("training",24,480),("validation",480,516),("test",516,552)]:
        s = np.arange(start,stop-2)
        for h in range(3):
            x,actual = y[s-1],y[s+h]
            lagrows.append(dict(split=split,horizon=h+1,origins=len(s),
                                correlation=np.corrcoef(x,actual)[0,1],
                                slope=np.polyfit(x,actual,1)[0],same_sign=np.mean((x*actual)>0)))
    pd.DataFrame(lagrows).to_csv(OUT/"latest_growth.csv",index=False)
    z = pd.read_csv(OUT/"per_origin.csv.gz")
    z["mse"] = z.error**2
    z["mae"] = z.error.abs()
    z["power"] = z.prediction**2
    z["alignment"] = 2*z.prediction*z.actual
    z["direction"] = (z.prediction*z.actual>0).astype(float)
    z.loc[z.condition.eq("zero"),"direction"] = np.nan
    contrasts = [("unrestricted","random"), ("cap_40","random"),("cap_50","random"),
                 ("cap_40","unrestricted"),("cap_50","unrestricted"),
                 ("higher","target_like"),("lower","target_like"),("random","zero")]
    date_rows, horizons, per_origin = [],[],[]
    rng = np.random.default_rng(10107)
    starts = rng.integers(0,34,size=(10000,6))
    block_indices = ((starts[:,:,None]+np.arange(6))%34).reshape(len(starts),36)[:,:34]
    for a,b in contrasts:
        if a not in set(z.condition):
            continue
        pools = set(z[z.condition==a].pair) & set(z[z.condition==b].pair)
        for split in ["validation","test"]:
            cut = z[(z.split==split)&z.pair.isin(pools)]
            columns = ["mse","mae","prediction","actual","sensitivity","power","alignment","direction"]
            sets = [cut[cut.condition==label].groupby(["origin","horizon"])[columns].mean() for label in (a,b)]
            assert sets[0].index.equals(sets[1].index)
            dif = sets[0]-sets[1]
            assert np.allclose(dif.mse,dif.power-dif.alignment,atol=1e-14,rtol=0)
            tag = dict(contrast=a+"_minus_"+b,split=split)
            for h,d in dif.groupby(level="horizon"):
                horizons.append(dict(**tag,horizon=h,**d.drop(columns="actual").mean().to_dict()))
            avg = dif.groupby(level="origin").mean()
            for origin,row in avg.iterrows():
                per_origin.append(dict(**tag,origin=origin,**row.drop("actual").to_dict()))
            for metric in ("mse","mae"):
                values = avg[metric].values
                assert len(values)==34
                drop_one = (values.sum()-values)/33
                drop_three = (values.sum()-np.convolve(values,np.ones(3),mode="valid"))/31
                q = np.quantile(values[block_indices].mean(1),[.025,.975])
                date_rows.append(dict(**tag,metric=metric,mean=values.mean(),
                              first_smaller_origins=(values<0).sum(),ties=(values==0).sum(),
                              omit_one_min=drop_one.min(),omit_one_max=drop_one.max(),
                              omit_three_min=drop_three.min(),omit_three_max=drop_three.max(),
                              resample_q025=q[0],resample_q975=q[1]))
    pd.DataFrame(date_rows).to_csv(OUT/"date_sensitivity.csv",index=False)
    pd.DataFrame(horizons).to_csv(OUT/"horizon_differences.csv",index=False)
    pd.DataFrame(per_origin).to_csv(OUT/"origin_differences.csv",index=False)
    print(pd.DataFrame(date_rows).query("split=='test' and metric=='mse'").to_string(index=False))

if __name__=="__main__":
    date_checks()
