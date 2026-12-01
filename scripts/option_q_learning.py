"""Quantile option returns, partial-feedback comparisons and multi-step double Q-learning."""
from functools import lru_cache
import numpy as np
import torch
from torch.nn import functional as F

from agent.experience_graph import pack
from environment.public import SchedulingEnv
from pack_option_returns import ASSET,METADATA,read
from resource_price_learning import PriceGraph,PriceReturns
from result.storage import digest


def quantile_loss(predicted,observed,fractions):
    # Last two axes hold distribution quantiles and physically matched futures.
    delta=observed.unsqueeze(-2)-predicted.unsqueeze(-1)
    absolute=delta.abs()
    huber=torch.where(absolute<=1.,.5*delta.square(),absolute-.5)
    return ((fractions[:,None]-(delta.detach()<0).float()).abs()*huber).mean()


class OptionCorpus:
    def __init__(self):
        self.meta=read(METADATA)
        if digest(ASSET)!=self.meta["sha256"]:
            raise ValueError("The complete option-return data changed")
        with np.load(ASSET,allow_pickle=False) as z:
            split=z["offsets"][1:-1]
            self.frames=np.split(z["frames"],split)
            self.values=np.split(z["returns"],split)
        self.nonzero=[i for i,v in enumerate(self.values) if np.any((v!=-32768)&(v!=0))]
        if not self.nonzero:
            raise ValueError("No crossed policy has an observed action-value difference")
        self.partial=PriceReturns()

    def option_loss(self,model,rng,size):
        ids=np.r_[rng.integers(0,len(self.frames),size=size//2),rng.choice(self.nonzero,size=size-size//2)]
        x,allowed=pack([self.frames[i] for i in ids])
        _,_,q=model.distributions(x,allowed)
        j,k,y=[],[],[]
        for pos,i in enumerate(ids):
            observed=self.values[i]
            choices=np.flatnonzero(observed[:,0,0]!=-32768)
            j.extend([pos]*len(choices))
            k.extend(choices)
            y.extend(observed[choices])
        return quantile_loss(q[j,k],torch.from_numpy(np.asarray(y,dtype=np.float32)),model.fractions)

    def partial_loss(self,model,rng,size):
        data=self.partial
        ids=np.r_[rng.choice(data.strict,size=size//2),rng.choice(data.branches,size=size-size//2)]
        frame,mask=pack([data.frames[i] for i in ids])
        logits,_=model(frame,mask)
        left,right,value=[],[],[]
        for i in ids:
            obs=data.returns[i]
            a,b=rng.choice(np.flatnonzero(obs!=-32768),size=2,replace=False)
            left.append(a)
            right.append(b)
            value.append(np.clip(obs[a]-obs[b],-3,3))
        predicted=logits[torch.arange(len(ids)),left]-logits[torch.arange(len(ids)),right]
        return F.smooth_l1_loss(predicted,torch.tensor(value,dtype=torch.float32))


class OptionGraph(PriceGraph):
    def values(self):
        choices={}
        @lru_cache(None)
        def backup(k):
            if k<0:
                return 0
            choices[k]={a:d+backup(tail) for a,(tail,d) in self.edges[k].items()}
            return max(choices[k].values())
        optimum=backup(self.root)+self.initial_paid
        return choices,optimum


@torch.no_grad()
def execute(model,shop,cfg,space,cache,rng,epsilon,role,witness=(),policy=None):
    env=SchedulingEnv(shop,cfg)
    n_chosen=n_random=0
    trajectory=[]
    tape=[]
    fork=int(rng.integers(len(witness))) if role=="branch_explore" and witness else -1
    while not env.done:
        exposed=env.candidate_actions()
        a=0
        if len(exposed)>1:
            k=space.observe(env)
            if k not in cache:
                score,_=model(*pack([space.frames[k]]))
                cache[k]=int(score.argmax())
            a=cache[k]
            if role=="epsilon_greedy":
                n_chosen+=1
                if rng.random()<epsilon:
                    a=int(rng.integers(len(exposed)))
                    n_random+=1
            elif role=="witness_replay" or (role=="branch_explore" and len(trajectory)<fork):
                j=len(trajectory)
                if j>=len(witness) or witness[j][0]!=k:
                    raise ValueError("The known trajectory cannot be physically followed")
                a=witness[j][1]
            elif role=="branch_explore" and len(trajectory)==fork:
                a=int(rng.choice(np.flatnonzero(np.arange(len(exposed))!=witness[fork][1])))
            elif role=="branch_explore":
                a=(policy or {}).get(k,a)
            trajectory.append((k,a,env.n_completed))
        tape.append(exposed[a])
        env.step(exposed[a])
    total=int(env.n_completed)
    if env.truncated or np.any(env.order_outcome<0) or total!=int(env.order_outcome.sum()):
        raise ValueError("A Q-learning epoch must settle every order")
    space.commit(trajectory,total)
    row=dict(role=role,completed=total,orders=shop.order_count,eta=total/shop.order_count,steps=env.step_count,
             actions=tape,waits=env.stats.noop_used,sampled_decisions=n_chosen,random_decisions=n_random)
    return row,trajectory


def transitions(graph,path,total,rng,limit=20):
    ids=sorted(rng.choice(len(path),size=min(len(path),limit),replace=False)) if path else []
    output=[]
    for j in ids:
        k,a,paid=path[j]
        later=min(j+5,len(path))
        tail,amount=(None,total) if later==len(path) else (graph.frames[path[later][0]],path[later][2])
        output.append((graph.frames[k],a,float(amount-paid),tail,float(total-paid)))
    return output


def double_loss(model,target,bank,rng,size):
    sample=[bank[i] for i in rng.integers(len(bank),size=size)]
    frames,actions,reward,successor,returns=zip(*sample,strict=True)
    scores,v=model(*pack(frames))
    chosen=v+scores[torch.arange(size),list(actions)]
    next_target=torch.tensor(reward,dtype=torch.float32)
    nonterminal=[i for i,f in enumerate(successor) if f is not None]
    with torch.no_grad():
        if nonterminal:
            args=pack([successor[i] for i in nonterminal])
            best=model(*args)[0].argmax(1)
            recourse,baseline=target(*args)
            next_target[nonterminal]+=baseline+recourse[torch.arange(len(nonterminal)),best]
    td=F.smooth_l1_loss(chosen,next_target)
    mc=F.smooth_l1_loss(chosen,torch.tensor(returns,dtype=torch.float32))
    return td,mc


def fixed_comparisons(model,space,values,witness,rng):
    branch=[k for k,_ in witness if len(values[k])>1]
    if not branch:
        return next(model.parameters()).sum()*0
    nodes=rng.choice(branch,size=48)
    left,right,delta=[],[],[]
    for k in nodes:
        q=values[k]
        best=max(q,key=q.get)
        other=int(rng.choice([a for a in q if a!=best]))
        left.append(best)
        right.append(other)
        delta.append(min(3.,q[best]-q[other]))
    scores,_=model(*pack([space.frames[k] for k in nodes]))
    pred=scores[torch.arange(len(nodes)),left]-scores[torch.arange(len(nodes)),right]
    return F.smooth_l1_loss(pred,torch.tensor(delta,dtype=torch.float32))
