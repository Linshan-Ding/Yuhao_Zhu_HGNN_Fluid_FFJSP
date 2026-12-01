"""Public policy improvement from independent recourse backups and learned terminal gains."""
import math

import numpy as np
import torch
from torch import nn

from agent._causal_six_native import closed_margins
from agent._causal_six_population import belief,closed_worlds
from agent.query_dispatch import ADVISER,WIDTH,QueryActorCritic,encode_menu
from agent.recourse_features import public_catalog
from environment.interfaces import Dispatch,Wait
from environment.public import PublicSchedulingState

TOTAL=WIDTH+9
MASK,ALTERNATIVE,MEAN,ERROR,LOW,HIGH,WIN,LOSS,SUPPORT=range(WIDTH,TOTAL)


def pack_tree(frames):
    if not frames:raise ValueError('An action batch must contain at least one public decision')
    sizes=np.asarray([len(f) for f in frames]);x=np.zeros((len(frames),sizes.max(),TOTAL),np.float32)
    for i,f in enumerate(frames):
        if f.shape!=(sizes[i],TOTAL) or not len(f):raise ValueError('Invalid recourse action menu')
        x[i,:len(f)]=f
    return torch.from_numpy(x),torch.from_numpy(np.arange(x.shape[1])[None,:]<sizes[:,None])


def encode_tree(state,spec):
    frame,work=encode_menu(state,spec);root=int(frame[:,ADVISER].argmax());raw=state.raw_actions
    ids=[root];kinds=set();prior=frame[:,106]
    for j in np.argsort(-prior,kind='stable'):
        if j==root:continue
        a,b=raw[root],raw[j];kind=(b[0]<0 or a[0]<0,a[1]==b[1],a[2]==b[2])
        if kind not in kinds or len(raw)<=5:ids.append(int(j));kinds.add(kind)
    ids=ids[:5];extra=np.zeros((len(raw),TOTAL-WIDTH),np.float32);extra[ids,0]=1.
    if len(ids)>1:
        cat=public_catalog(state);post=belief(state);blocks=[]
        for seed in spec['backup_scrambles']:
            values,cost=closed_margins(state,cat,np.asarray(ids),closed_worlds(state,post,seed))
            blocks.append(values);work+=cost
        observed=np.concatenate(blocks);groups=observed.reshape(-1,4,len(ids)).mean(1)
        avg=observed.mean(0);se=groups.std(0,ddof=1)/math.sqrt(len(groups))
        extra[ids,2:]=np.stack((avg,se,groups.min(0),groups.max(0),(observed>0).mean(0),
                                (observed<0).mean(0),np.sign(avg)*np.maximum(abs(avg)-se,0)),axis=1)
        challenger=max(range(1,len(ids)),key=lambda k:(avg[k]-se[k],prior[ids[k]],-k))
        extra[ids[challenger],1]=1.
    else:extra[root,1]=1.
    return np.column_stack((frame,extra)).astype(np.float32),int(work)


class BackupGain(nn.Module):
    """Predict a signed terminal order difference given both options and the sampled reward distribution."""
    def __init__(self):
        super().__init__();self.embedding=nn.Sequential(nn.Linear(111,32),nn.LayerNorm(32),nn.SiLU(),nn.Linear(32,24))
        self.gain=nn.Sequential(nn.Linear(24*3+35+7,48),nn.LayerNorm(48),nn.SiLU(),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,2))
        nn.init.zeros_(self.gain[-1].weight);nn.init.zeros_(self.gain[-1].bias)

    def forward(self,a,b,context,backup):
        u,v=self.embedding(a.clamp(-6,6)),self.embedding(b.clamp(-6,6))
        heads=self.gain(torch.cat((u,v,v-u,context.clamp(-6,6),backup.clamp(-5,5)),1))
        return backup[:,0]+heads[:,0],heads[:,1]


def backup_inputs(x,m):
    if not torch.all(((x[:,:,ALTERNATIVE]>.5)&m).sum(1)==1):
        raise ValueError('Each legal menu needs one counterfactual proposal')
    rows=torch.arange(len(x));root=x[:,:,ADVISER].argmax(1);challenger=x[:,:,ALTERNATIVE].argmax(1)
    nc=m.sum(1,keepdim=True);avg=(x[:,:,:28]*m[:,:,None]).sum(1)/nc
    relation=torch.nn.functional.one_hot(x[:,0,113].long(),6).float()
    context=torch.cat((avg,nc.float().log1p(),relation),1)
    return x[rows,root,:111],x[rows,challenger,:111],context,x[rows,challenger,MEAN:SUPPORT+1]


class TreeActorCritic(QueryActorCritic):
    def __init__(self,spec):
        super().__init__(spec);self.backup=nn.ModuleList(BackupGain() for _ in range(3))
        self.register_buffer('gain_threshold',torch.tensor(.25));self.view='deep'

    def components(self,x,mask):
        # The original causal corpus also trains the first adviser on shared
        # features. A missing second-level query is simply absent from that loss.
        if x.shape[2]==WIDTH:return super().components(x,mask)
        logits,critic,phi,base=super().components(x[:,:,:WIDTH],mask)
        view=self.view
        raw=x[:,:,106];root=x[:,:,ADVISER].argmax(1);alt=x[:,:,ALTERNATIVE].argmax(1);r=torch.arange(len(x))
        a,b,g,backup=backup_inputs(x,mask);mean=torch.stack([head(a,b,g,backup)[0] for head in self.backup]).mean(0)
        eligible=mask&(x[:,:,MASK]>.5)&(x[:,:,LOW]>=.25)&(x[:,:,MEAN]-x[:,:,ERROR]>=.25)
        fixed_value=(x[:,:,MEAN]-x[:,:,ERROR]).masked_fill(~eligible,-1e9)
        tied=eligible&(fixed_value==fixed_value.max(1,keepdim=True).values)
        physical=torch.where(eligible.any(1),raw.masked_fill(~tied,-1e9).argmax(1),root)
        if view in ('prior_only','six_only','cheap_only'):
            target={'prior_only':physical,'six_only':root,'cheap_only':x[:,:,111].argmax(1)}[view]
            scores=torch.zeros_like(base).scatter(1,target[:,None],1.)
            return scores.masked_fill(~mask,-1e9),critic,phi,base
        incumbent=base.argmax(1)
        # The observed backup return is relative to the six-arrival adviser.
        # A distinct short-horizon winner needs a different paired experiment.
        adopt=(incumbent==root)&(mean>self.gain_threshold)&(root!=alt)&(backup[:,0]>0)
        preferred=torch.where(adopt,alt,incumbent)
        bump=base.max(1).values-base[r,preferred]+self.spec['choice_margin']
        base=base+torch.zeros_like(base).scatter(1,preferred[:,None],bump[:,None]*adopt[:,None])
        if view=='transfer_only':scores=base
        elif view=='neural_only':
            learned_difference=mean-backup[:,0]
            scores=logits+torch.zeros_like(base).scatter(1,alt[:,None],learned_difference[:,None])
        else:scores=logits+torch.zeros_like(base).scatter(1,preferred[:,None],bump[:,None]*adopt[:,None])
        return scores.masked_fill(~mask,-1e9),critic,phi,base

    @torch.no_grad()
    def act_public(self,state):
        if not isinstance(state,PublicSchedulingState) or not state.raw_actions:raise ValueError('Expected a public legal decision')
        i=0 if len(state.raw_actions)==1 else int(self(*pack_tree([encode_tree(state,self.spec)[0]]))[0][0].argmax())
        t,m,o=state.raw_actions[i];return Wait() if t<0 else Dispatch(int(state.original_ids[o]),int(m))
