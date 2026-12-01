"""Back up observed terminal rewards through public-state transpositions during training."""
from dataclasses import dataclass
import hashlib

import numpy as np
import torch

from agent.query_dispatch import pack
from environment.env import IN_PROCESS,WAITING
from environment.public import SchedulingEnv
from train_drl_epochs import advance


def public_node(state):
    active=np.flatnonzero((state.status==WAITING)|(state.status==IN_PROCESS))
    h=hashlib.blake2b(digest_size=20)
    # The graph is local to one immutable training stream. Routes of resolved
    # orders cannot change a future transition. Its reward is measured from now.
    for a in (np.asarray([state.now,len(state.status)],dtype=np.float64),
              state.original_ids[active],state.stage[active],state.status[active],
              state.machine_free,state.machine_busy,np.asarray(state.raw_actions,dtype=np.int64)):
        h.update(a.tobytes())
    return h.digest()


@dataclass
class Edge:
    visits:int=0
    total:float=0.
    maximum:float=-np.inf
    reward:int=0
    successor:object=None


class ExperienceTree:
    def __init__(self):
        self.nodes={}
        self.rollouts=0
        self.joins=0

    def menu(self,key,count):
        edges=self.nodes.setdefault(key,[Edge() for _ in range(count)])
        if len(edges)!=count:raise ValueError('Incompatible legal menus reached the same scheduling state')
        return edges

    def value(self,key,depth,cache):
        if key is None:return 0.
        if (key,depth) in cache:return cache[key,depth]
        edges=self.nodes[key];values=[]
        for e in edges:
            if not e.visits:continue
            v=e.maximum
            if depth and e.successor is not None:
                v=max(v,e.reward+self.value(e.successor,depth-1,cache))
            values.append(v)
        result=max(values,default=-np.inf);cache[key,depth]=result
        return result

    def select(self,key,prior,rng,explore,depth,cache):
        edges=self.menu(key,len(prior));n=np.asarray([e.visits for e in edges])
        if not n.sum():
            return int(rng.choice(len(prior),p=prior)) if explore else int(prior.argmax())
        best=max(e.maximum for e in edges if e.visits)
        scores=[]
        for i,e in enumerate(edges):
            if e.visits:
                upper=e.maximum
                if e.successor is not None:upper=max(upper,e.reward+self.value(e.successor,depth,cache))
                q=upper+.12*(e.total/e.visits-upper)
            else:q=best-.34
            bonus=(.8+1.45*prior[i])*np.sqrt(np.log1p(n.sum())/(1+n[i])) if explore else 0.
            scores.append(q+bonus+.12*np.log(max(1e-8,prior[i]))+(.16*rng.gumbel() if explore else 0))
        return int(np.argmax(scores))

    def observe(self,history,total):
        for i,(key,choice,paid) in enumerate(history):
            successor=history[i+1][0] if i+1<len(history) else None
            after=history[i+1][2] if i+1<len(history) else total
            e=self.nodes[key][choice];delta=after-paid
            if e.visits and (e.successor!=successor or delta!=e.reward):
                raise ValueError('Different physical successors share a training-tree edge')
            if not e.visits and successor is not None and any(v.visits for v in self.nodes[successor]):self.joins+=1
            e.successor=successor;e.reward=delta;e.visits+=1;e.total+=total-paid;e.maximum=max(e.maximum,total-paid)
        self.rollouts+=1


@torch.no_grad()
def tree_episode(model,shop,cfg,pool,tree,rng,policy_cache,mode,elite=(),*,packer=pack,ppo_trace=None,
                 temperature=1.,epsilon=.05,role=None):
    env=SchedulingEnv(shop,cfg);actions=[];path=[];history=[];value_cache={};deviations=0
    if mode=='prefix' and elite:
        cutoff=int(rng.integers(0,max(1,len(elite)-2)))
    else:cutoff=0
    while not env.done:
        raw=env.candidate_actions();choice=0
        if len(raw)>1:
            public=env.public_state();frame_key,f=pool.get(public);key=public_node(public)
            edges=tree.menu(key,len(raw))
            if frame_key not in policy_cache:
                logits,val=model(*packer([f]));policy_cache[frame_key]=(logits[0].numpy().copy(),float(val[0]))
            scores,value=policy_cache[frame_key]
            z=(scores-scores.max())/.85;p=np.exp(np.clip(z,-14,0));p=.88*p/p.sum()+.12/len(p)
            if mode=='ppo':
                z=(scores-scores.max())/temperature;prob=np.exp(np.clip(z,-80,0));prob=(1-epsilon)*prob/prob.sum()+epsilon/len(prob)
                choice=int(rng.choice(len(prob),p=prob));ppo_trace.append([f,choice,float(np.log(prob[choice])),value,0.])
            elif mode=='greedy':choice=int(scores.argmax())
            elif env.step_count<cutoff:
                choice=raw.index(tuple(elite[env.step_count]))
            else:
                choice=tree.select(key,p,rng,mode!='best',2,value_cache)
            history.append((key,choice,env.n_completed));path.append((f,choice));deviations+=int(choice!=scores.argmax())
        advance(env,raw[choice],ppo_trace if mode=='ppo' else [],actions)
    if env.truncated or np.any(env.order_outcome<0) or env.n_completed!=env.order_outcome.sum():
        raise ValueError('Incomplete scheduling-tree experiment')
    tree.observe(history,int(env.n_completed))
    return dict(role=role or 'tree_'+mode,completed=env.n_completed,orders=shop.order_count,eta=env.eta,steps=env.step_count,
                actions=actions,waits=env.stats.noop_used,sampled_decisions=len(ppo_trace or []),deviations=deviations),path
