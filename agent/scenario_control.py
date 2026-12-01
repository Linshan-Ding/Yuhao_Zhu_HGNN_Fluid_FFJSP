"""Scenario-conditioned neural control variates for paired dispatch returns."""
from dataclasses import replace
import numpy as np
import torch
from torch import nn

from agent._causal_six_population import belief, closed_worlds
from agent.experience_graph import decision_features
from agent.recourse_features import public_catalog
from agent.recourse_scenarios import _Scenarios,scenario_outcomes


def scenario_batch(state,seeds):
    posterior=belief(state)
    blocks=[closed_worlds(state,posterior,int(s)) for s in seeds]
    width=max(v.product.shape[1] for v in blocks)
    def stack(name):
        parts=[getattr(v,name) for v in blocks]
        return np.concatenate([np.pad(v,((0,0),(0,width-v.shape[1]))) for v in parts])
    return _Scenarios(np.concatenate([b.count for b in blocks]),stack("product"),stack("arrival"),stack("due"))


def subset(draws,indices):
    return _Scenarios(*(np.ascontiguousarray(x[indices]) for x in
                        (draws.count,draws.product,draws.arrival,draws.due)))


def candidates(state,anchor,prior):
    result=[anchor]
    first=state.raw_actions[anchor]
    kinds=set()
    for j in np.argsort(-prior,kind="stable"):
        if j==anchor:
            continue
        t,m,o=state.raw_actions[j]
        kind=(t<0 or first[0]<0,m==first[1],o==first[2])
        if kind not in kinds or len(prior)<=4:
            result.append(int(j))
            kinds.add(kind)
    return np.asarray(result[:4],np.intp)


def encode_worlds(state,ids,draws):
    """Action and offer features for hypothetical calendars drawn independently of the actual future."""
    cat=public_catalog(state)
    base,_=decision_features(state)
    base=base[ids]
    reduced=replace(state,raw_actions=tuple(state.raw_actions[j] for j in ids))
    cheap,_=scenario_outcomes(reduced,cat,draws)
    worlds,actions=cheap.shape[:2]
    relative=cheap-cheap[:,:1]
    # Per-world differences keep each prediction independent of which other draws are batched.
    scalar=np.concatenate((np.broadcast_to(base,(worlds,*base.shape)),
         relative.reshape(worlds,actions,-1),cheap[:,:,:,0]-draws.count[:,None,None],
         cheap[:,:,:,4],cheap[:,:,:,2]),axis=-1).astype(np.float32)
    scale=max(float(state.t_ref),1.)
    product=draws.product
    mask=np.arange(product.shape[1])[None,:]<draws.count[:,None]
    tokens=np.zeros((worlds,actions,product.shape[1],10),np.float32)
    stages=state.instance.stage_count
    route=cat.remaining[product,0]
    fast=cat.fast
    total=fast.sum(axis=1)
    for j,k in enumerate(ids):
        task,machine,order=state.raw_actions[int(k)]
        phase=0 if task<0 else int(state.stage[order])
        duration=0 if task<0 else cat.durations[task,machine]
        available=np.zeros_like(route) if task<0 else cat.durations[product*stages+phase,machine]
        reach=draws.arrival+total[product]-cat.remaining[product,phase]
        overlap=np.maximum(duration-reach,0.)*(available>0)
        tokens[:,j]=np.stack((draws.arrival/scale,(draws.due-draws.arrival)/scale,route/scale,
            (draws.due-draws.arrival)/np.maximum(route,1.),reach/scale,(available>0).astype(float),
            available/scale,fast[product,phase]/scale,overlap/scale,(draws.due-reach-duration)/scale),axis=-1)
    tokens*=mask[:,None,:,None]
    return scalar,tokens,mask,relative[:,:,:,0].mean(2).astype(np.float32)


class WorldReturn(nn.Module):
    """Predict within-world return differences. A paired residual corrects the predicted mean."""
    def __init__(self,width=40):
        super().__init__()
        self.offer=nn.Sequential(nn.Linear(10,width),nn.SiLU(),nn.Linear(width,width),nn.LayerNorm(width))
        self.action=nn.Sequential(nn.Linear(64,width),nn.LayerNorm(width),nn.SiLU(),nn.Linear(width,width))
        self.query=nn.Linear(width,width,bias=False)
        self.key=nn.Linear(width,width,bias=False)
        self.output=nn.Sequential(nn.Linear(3*width,width),nn.LayerNorm(width),nn.SiLU(),
                                  nn.Linear(width,width),nn.SiLU(),nn.Linear(width,1))
        self.cheap=nn.Parameter(torch.tensor(.5))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self,x,tokens,mask,physical):
        action=self.action(x.clamp(-10,10))
        offer=self.offer(tokens.clamp(-10,10))
        weights=(self.query(action)[:,:,None]*self.key(offer)).sum(-1)/np.sqrt(action.shape[-1])
        weights=weights.masked_fill(~mask[:,None,:],-1e4).softmax(-1)*mask[:,None,:]
        observed=(weights[:,:,:,None]*offer).sum(2)
        y=self.output(torch.cat((action,observed,action*observed),-1)).squeeze(-1)
        return y-y[:,:1]+self.cheap*physical


def corrected_returns(actual, all_predictions, physical_indices):
    """Return the cheap integration estimate plus its paired exact-model correction."""
    idx=np.asarray(physical_indices,dtype=int)
    p=np.asarray(all_predictions)
    y=np.asarray(actual)
    if (p.ndim!=2 or y.shape!=(len(idx),p.shape[1]) or not len(idx) or len(set(idx.tolist()))!=len(idx)
            or idx.min()<0 or idx.max()>=len(p)):
        raise ValueError("The exact outcomes must correspond to distinct, identified common scenarios")
    return p.mean(0)+(y-p[idx]).mean(0)
