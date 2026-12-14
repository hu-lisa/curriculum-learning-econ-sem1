"""Exercise the unmodified public comparison interface on seed zero."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import numpy as np
import pandas as pd
import torch
from basicts.models.PatchTST import PatchTSTConfig, PatchTSTForForecasting

from patchtst_design import P, CSV, OUT, controls
from basicts_auxiliary_run import compare_auxiliary_selection

def check():
    """
    Independently build both original pools together as in the archived benchmark.
    The resumable sweep uses a wider panel. Match samples by name and month.
    """
    torch.set_num_threads(1)
    pools = {k:v for k,v in controls(0).items() if k in ("unrestricted","random")}
    fits = OUT/"fits"/"0"
    plan = np.load(fits/"plan.npz")
    s,aux = plan["samples"],plan["aux"]
    details = []
    with TemporaryDirectory(prefix="verify_",ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)/"controls"
        keys = ("train_start","train_end","validation_end","test_end","target_updates","auxiliary_updates",
                "lookback","horizon","batch_size")
        results = compare_auxiliary_selection(CSV,"INDPRO",**{k:P[k] for k in keys},seed=0,
                   model=PatchTSTForForecasting,model_config=PatchTSTConfig(**P["model_config"]),
                   output_dir=root,auxiliary_pools=pools)
        with np.load(root/"windows.npz") as data:
            cols = data["series"]
            assert len(data["val"])==len(data["test"])==34
        for label,pool in pools.items():
            original = np.load(root/f"{label}_training.npy").reshape(500,32,2)
            expected = np.full(s[:,:,0].shape,"INDPRO",dtype=cols.dtype)
            expected[aux]=np.asarray(sorted(pool))[s[aux,:,0]]
            assert np.array_equal(cols[original[:,:,0]],expected)
            assert np.array_equal(original[:,:,1],s[:,:,1])
            r=json.loads((fits/f"000_{label}.json").read_text())
            assert r["optimizer_updates"]==results.loc[label,"optimizer_updates"]==500
            for split in ["validation","test"]:
                for m in ["mse","mae"]:
                    metric = split+"_"+m
                    old,new = results.loc[label,metric],r[metric]
                    details.append(dict(condition=label,metric=metric,public_interface=old,
                                        checkpointed_runner=new,relative_difference=new/old-1))
    df = pd.DataFrame(details)
    df.to_csv(OUT/"interface_check.csv",index=False)
    print(df.to_string(index=False))
    np.testing.assert_allclose(df.public_interface,df.checkpointed_runner,atol=0,rtol=2e-6)

if __name__=="__main__":
    check()
