"""Short intervention on the actual PatchTST. No held-out score is used to form a pool."""
import argparse,json
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
from basicts.models.PatchTST import PatchTSTForForecasting,PatchTSTConfig
from run_patchtst import P,get_data,get_plan,model_hash,array_hash
from transfer_scores import OUT,ROOT

def output(model,b):
    f=model(b)
    if isinstance(f,dict): f=f['prediction']
    assert f.shape==(len(b),3,1)
    return f

def probe(seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    panel,values,mean,scale,t,u,v,w=get_data()
    samples,aux=get_plan(seed,t,u)
    archived=ROOT/'results'/'patchtst'/'fits'/str(seed)
    with np.load(archived/'plan.npz') as ref:
        assert np.array_equal(samples,ref['samples']) and np.array_equal(aux,ref['aux'])
    base=json.loads((archived/'000_cap_40.json').read_text())
    model=PatchTSTForForecasting(PatchTSTConfig(**P['model_config']))
    initial=model_hash(model.state_dict())
    assert initial==base['initial_sha256'],(initial,base['initial_sha256'])
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    X=torch.from_numpy(values)
    batches=samples[~aux,:,1]
    pool=samples[aux].reshape(-1,2)
    dates=pool[pool[:,0]==0,1].reshape(20,32)
    assert batches.shape==(200,32) and dates.min()>=24 and dates.max()+2<480
    def learn(ids,i):
        model.train()
        a=X[ids[:,:,None]+np.arange(-24,3),i,None]
        for batch in a:
            opt.zero_grad(set_to_none=True)
            loss=(output(model,batch[:,:24])-batch[:,24:]).square().mean()
            if not torch.isfinite(loss): raise FloatingPointError()
            loss.backward()
            opt.step()
    @torch.no_grad()
    def predict():
        model.eval()
        # Same input/scale at evaluation for every branch.
        inputs=X[np.r_[v,w][:,None]+np.arange(-24,0),0,None]
        pred=torch.cat([output(model,r) for r in inputs.split(32)])
        return pred[:,:,0].numpy().astype(float).reshape(2,34,3)*scale+mean
    learn(batches,0)
    state=deepcopy(model.state_dict())
    optim=deepcopy(opt.state_dict())
    rng=torch.get_rng_state()
    nms=panel.columns.tolist()
    assert nms[0]=='INDPRO' and len(nms)==125
    warm=predict()
    def intervention(i):
        model.load_state_dict(state)
        opt.load_state_dict(deepcopy(optim))
        torch.set_rng_state(rng)
        assert model_hash(model.state_dict())==model_hash(state)
        learn(dates,i)
        assert all(int(vv['step'])==220 for vv in opt.state.values())
        return predict()
    forecasts=[]
    for i in range(len(nms)):
        forecasts.append(intervention(i))
        if i%25==0:print('seed',seed,'column',i,flush=True)
    # Confirm exact restoration of weights, Adam state and dropout for a repeated branch.
    np.testing.assert_array_equal(forecasts[1],intervention(1))
    target=panel.INDPRO.values[np.r_[v,w][:,None]+np.arange(3)].reshape(2,34,3)
    assert np.isfinite(forecasts).all()
    path=OUT/'probe'
    path.mkdir(parents=True,exist_ok=True)
    tmp=path/f'tmp_{seed}.npz'
    np.savez_compressed(tmp,names=np.array(nms),seed=seed,initial=initial,warm_state=model_hash(state),
        warm=warm,actual=target,forecast=np.stack(forecasts),dates=dates,initial_dates=batches,
        origins=np.stack([v-1,w-1]),splits=np.array(['validation','test']))
    tmp.replace(path/f'{seed}.npz')
    print('verified',seed,len(nms))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True,choices=range(5))
    probe(p.parse_args().seed)
