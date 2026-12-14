"""Resumable CPU PatchTST fits using the archived BasicTS protocol."""
import argparse
import gc
import hashlib
import importlib.metadata as pkg
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import torch
from basicts.models.PatchTST import PatchTSTConfig, PatchTSTForForecasting
from easytorch.device import set_device_type

from basicts_auxiliary_run import _window_origins, _sample_batches, _run_basicts
from patchtst_design import ROOT, OUT, P, BENCH, CSV, controls, load_fredmd_vintage

def digest(data):
    return hashlib.sha256(data).hexdigest()

def array_hash(a):
    return digest(np.ascontiguousarray(a).tobytes())

def model_hash(state):
    return digest(b"".join(v.cpu().numpy().tobytes() for v in state.values()))

def env():
    packages = ["torch","basicts","easy-torch","numpy","scipy","pandas","transformers",
                "tensorboard","scikit-learn","matplotlib","setuptools","tqdm"]
    return dict(python=sys.version,packages={k:pkg.version(k) for k in packages},
                threads=torch.get_num_threads(),device="cpu",protocol=P)

def jobs(seed, pairs, smoke=False):
    for label,pool in controls(seed).items():
        if not smoke or label in ("unrestricted","random"):
            yield label,0,pool
    if pairs and not smoke:
        for r in json.loads((OUT/"matched_design.json").read_text())["pools"]:
            if r["pair"]<=pairs:
                yield r["group"],r["pair"],r["series"]

def get_data():
    panel = load_fredmd_vintage(CSV,through=P["test_end"]).loc[P["train_start"]:]
    cols = ["INDPRO",*sorted(n for n in panel if n!="INDPRO" and panel[n].loc[:P["train_end"]].notna().all())]
    panel = panel[cols]
    train = panel.loc[:P["train_end"]]
    mean,scale = train.mean(),train.std(ddof=0)
    old = json.loads((ROOT/"fredmd_patchtst_benchmark.json").read_text())
    for k,x in [("mean",mean),("scale",scale)]:
        assert abs(x.INDPRO-old["target_training_"+k])<1e-13
    values = ((panel-mean)/scale).to_numpy(dtype=np.float32)
    assert np.isfinite(values[:480]).all()
    dates = [pd.Timestamp(P[k]) for k in ("train_end","validation_end","test_end")]
    t,u,v,w = _window_origins(values[:,0],panel.index,*dates,24,3)
    assert np.array_equal(t,u) and (len(t),len(v),len(w))==(454,34,34)
    return panel,values,mean.INDPRO,scale.INDPRO,t,u,v,w

def get_plan(seed,t,u):
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    targets,samples = _sample_batches(t,u,15,200,300,32,rng)
    aux = samples[:,0,0]>=0
    assert aux.sum()==300 and (np.bincount(samples[aux,:,0].ravel())==640).all()
    samples[~aux] = targets
    assert samples[:,:,1].min()>=24 and samples[:,:,1].max()<=477
    return samples,aux

def predict(model,values,origins,mean,scale):
    model.eval()
    x = torch.from_numpy(values[origins[:,None]+np.arange(-24,0),0,None])
    def forward(batch):
        pred = model(batch)
        if isinstance(pred,dict):
            pred = pred["prediction"]
        assert pred.shape==(len(batch),3,1)
        return pred[:,:,0].detach().cpu().numpy().astype(float)
    with torch.no_grad():
        pred = np.concatenate([forward(batch) for batch in x.split(32)])
        change = torch.zeros_like(x)
        change[:,-1,0] = .01
        slope = (forward(x+change)-forward(x-change))/.02
    return pred*scale+mean, slope

def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--seed",type=int,choices=range(5),required=True)
    a.add_argument("--pairs",type=int,choices=range(101),default=0,metavar="N")
    a.add_argument("--smoke",action="store_true")
    group=a.add_mutually_exclusive_group()
    group.add_argument("--relevance",action="store_true",
                   help="Run the separate frozen economic-relevance design with fixed slot assignments")
    group.add_argument("--target-relevance",action="store_true",
                   help="Run the matched counterparts for target-specific training scores")
    args = a.parse_args()
    seed = args.seed
    torch.set_num_threads(1)
    set_device_type("cpu")
    panel,values,mean,scale,t,u,v,w = get_data()
    samples,aux = get_plan(seed,t,u)
    config = env()
    if args.relevance or args.target_relevance:
        from relevance_design import OUT as study, BLOCKS
        design_path=study/("target_design.json" if args.target_relevance else "design.json")
        design=json.loads(design_path.read_text())
        assert design["protocol"]==P and design["blocks"]==BLOCKS and seed in design["seeds"]
        config.update(design_sha256=digest(design_path.read_bytes()),slot_order="as_listed")
        tasks=[(x["condition"],x["block"],x["series"]) for x in design["pools"]
               if x["block"]<=(1 if args.smoke else (args.pairs or BLOCKS))]
        folder=study/("target_fits" if args.target_relevance else "fits")/str(seed)
    else:
        tasks=jobs(seed,args.pairs,args.smoke)
        folder=OUT/"fits"/str(seed)
    folder.mkdir(parents=True,exist_ok=True)
    config.update(training_mean=mean,training_scale=scale,plan_sha256=array_hash(samples),
                  train_origins=len(t),val_origins=len(v),test_origins=len(w),seed=seed)
    manifest = folder/"settings.json"
    if manifest.exists() and json.loads(manifest.read_text())!=config:
        raise RuntimeError("Incompatible environment or batch plan")
    manifest.write_text(json.dumps(config,indent=2))
    np.savez_compressed(folder/"plan.npz",samples=samples,aux=aux)
    initial = None
    expected_hash = None
    for label,pair,pool in tasks:
        start = time.monotonic()
        path = folder/f"{pair:03d}_{label}.json"
        ordered=pool if args.relevance or args.target_relevance else sorted(pool)
        mapping = np.array([panel.columns.get_loc(n) for n in ordered] if pool else [0]*15)
        plan = samples.copy()
        plan[aux,:,0] = mapping[plan[aux,:,0]]
        assert (plan[:,:,0]==0).sum()==32*(200 if pool else 500)
        info = dict(condition=label,pair=pair,seed=seed,pool=pool,samples_sha256=array_hash(plan),
                    target_updates=200 if pool else 500,auxiliary_updates=300 if pool else 0)
        if path.exists():
            r = json.loads(path.read_text())
            assert all(r[k]==val for k,val in info.items()) and r["optimizer_updates"]==500
            assert expected_hash is None or r["initial_sha256"]==expected_hash
            expected_hash = r["initial_sha256"]
            continue
        with tempfile.TemporaryDirectory(prefix="vip_",ignore_cleanup_errors=True) as tmp:
            tmp = Path(tmp)
            np.savez(tmp/"data.npz",values=values,val=v,test=w)
            np.save(tmp/"train.npy",plan.reshape(-1,2))
            def evaluate(model):
                for split,origins in [("validation",v),("test",w)]:
                    pred, slope = predict(model,values,origins,mean,scale)
                    actual = panel.INDPRO.values[origins[:,None]+np.arange(3)]
                    info[split] = dict(first_month=panel.index[origins].strftime("%Y-%m").tolist(),
                                      actual=actual.tolist(),prediction=pred.tolist(),sensitivity=slope.tolist())
                    info[split+"_origin_mse"] = np.mean((actual-pred)**2)
                    info[split+"_origin_mae"] = np.mean(abs(actual-pred))
            metrics,initial = _run_basicts(dataset_path=tmp/"data.npz",training_path=tmp/"train.npy",
                checkpoint_dir=tmp/"ckpt",model=PatchTSTForForecasting,
                model_config=PatchTSTConfig(**P["model_config"]),initial_state=initial,
                lookback=24,horizon=3,updates=500,batch_size=32,seed=seed,target_scale=float(scale),
                after_fit=evaluate)
            info.update(metrics)
            info["initial_sha256"] = model_hash(initial)
            assert expected_hash is None or info["initial_sha256"]==expected_hash
            expected_hash = info["initial_sha256"]
            info["seconds"] = time.monotonic()-start
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(info,allow_nan=False))
            temp.replace(path)
            print("FIT",seed,pair,label,round(info["seconds"],2),
                  {k:round(info[k],10) for k in info if k.endswith(("mse","mae"))},flush=True)
            if label in ["unrestricted","random"]:
                ref = BENCH["runs"][seed]["results"][int(label=="random")]
                print("RELATIVE TO ARCHIVE",{k:metrics[k]/ref[k]-1 for k in metrics},flush=True)
            gc.collect()

if __name__=="__main__":
    main()
