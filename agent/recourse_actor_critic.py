"""Distributional action value and a learned fast continuation policy for counterfactual RL."""
import math
import torch
from torch import nn
from torch.nn import functional as F

from agent.dispatch_actor_critic import DispatchActorCritic, action_batch
from agent.recourse_features import PRIOR_INDEX, encode_public
from environment.interfaces import Dispatch, Wait
from environment.public import PublicSchedulingState


def decision_features(state,spec):
    if spec['encoder']=='conditional_tree':
        from agent.recourse_tree import encode_tree
        return encode_tree(state)
    return encode_public(state,2)


class RecourseActorCritic(DispatchActorCritic):
    """A risk-aware actor, ordered action-return quantiles, and a distilled rollout actor."""
    def __init__(self,spec):
        super().__init__(spec)
        d=spec['width']
        self.distribution=nn.Sequential(nn.Linear(d,d),nn.SiLU(),nn.Linear(d,5))
        self.local_embed=nn.Sequential(nn.Linear(PRIOR_INDEX,d),nn.LayerNorm(d),nn.SiLU(),nn.Linear(d,d),nn.SiLU())
        self.local_head=nn.Sequential(nn.Linear(2*d,d),nn.SiLU(),nn.Linear(d,1))
        self.register_buffer('taus',torch.tensor([.10,.30,.50,.70,.90]))

    def local_logits(self,x,mask):
        h=self.local_embed(x[:,:,:PRIOR_INDEX].clamp(-12,12))
        g=(h*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True)
        return self.local_head(torch.cat([h,h-g[:,None,:]],2)).squeeze(-1).masked_fill(~mask,-1e9)

    def outputs(self,x,mask):
        x=x.clamp(-12,12)
        h=self.embed(x)
        mean=(h*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True)
        scores=self.query(h)@self.key(h).transpose(1,2)/math.sqrt(h.shape[-1])
        other=scores.masked_fill(~mask[:,None,:],-1e9).softmax(2)@self.value(h)
        choice=self.fuse(torch.cat([h,other,h-mean[:,None,:]],2))
        peak=h.masked_fill(~mask.unsqueeze(-1),-1e9).amax(1)
        value=self.critic(torch.cat([mean,peak],1)).squeeze(1)
        raw=self.distribution(choice)
        gaps=torch.cat([torch.zeros_like(raw[:,:,:1]),F.softplus(raw[:,:,1:]).cumsum(2)*.25],2)
        q=raw[:,:,:1]+gaps
        baseline=(q[:,:,2]*mask).sum(1)/mask.sum(1)
        q=q+(value-baseline)[:,None,None]
        contrast=.7*q[:,:,2]+.3*q[:,:,0]
        contrast=contrast-(contrast*mask).sum(1,keepdim=True)/mask.sum(1,keepdim=True)
        logits=self.skip(x).squeeze(-1)+self.readout(choice).squeeze(-1)+self.spec['q_gain']*contrast
        return logits.masked_fill(~mask,-1e9),value,q

    def forward(self,x,mask):
        logits,value,_=self.outputs(x,mask)
        return logits,value

    @torch.no_grad()
    def act_public(self,state):
        if not isinstance(state,PublicSchedulingState) or not state.raw_actions:
            raise ValueError('Expected a public scheduling decision')
        k=0
        if len(state.raw_actions)>1:
            x,m=action_batch([decision_features(state,self.spec)])
            k=int(self(x,m)[0][0].argmax())
        task,machine,order=state.raw_actions[k]
        return Wait() if task<0 else Dispatch(int(state.original_ids[order]),int(machine))
