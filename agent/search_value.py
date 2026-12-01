"""Confidence-weighted neural improvement of an action's feasible search return."""
import torch
from torch import nn
from torch.nn import functional as F

from agent.dispatch_actor_critic import action_batch
from agent.recourse_actor_critic import RecourseActorCritic
from agent.recourse_features import PRIOR_INDEX
from environment.interfaces import Dispatch, Wait
from environment.public import PublicSchedulingState


def search_features(state,spec):
    from agent.belief_beam import encode_beam
    from agent.predictive_demand import marginal_demand_value
    import numpy as np
    frame=encode_beam(state)
    if not len(frame):
        return frame
    change,se=marginal_demand_value(state)
    supported=np.sign(change)*np.maximum(np.abs(change)-se,0.)
    frame[:,PRIOR_INDEX]+=spec['demand_weight']*(supported-supported.mean())
    frame[:,38]=change
    frame[:,39]=se
    return frame


class SearchValueActorCritic(RecourseActorCritic):
    """A masked set policy with bootstrap estimates of the return from changing a commitment."""

    def __init__(self,spec):
        super().__init__(spec)
        d=spec['width']
        self.skip=nn.Linear(1,1,bias=False)
        nn.init.constant_(self.skip.weight,spec['prior_init'])
        self.estimators=nn.ModuleList(nn.Sequential(nn.Linear(d,d//2),nn.SiLU(),nn.Linear(d//2,1))
                                      for _ in range(spec['heads']))

    def estimates(self,x,mask):
        x=x.clamp(-12,12)
        h=self.embed(x)
        denom=mask.sum(1,keepdim=True)
        mean=(h*mask[:,:,None]).sum(1)/denom
        attn=self.query(h)@self.key(h).transpose(1,2)/h.shape[-1]**.5
        context=attn.masked_fill(~mask[:,None,:],-1e9).softmax(2)@self.value(h)
        decision=self.fuse(torch.cat((h,context,h-mean[:,None,:]),2))
        pooled=h.masked_fill(~mask[:,:,None],-1e9).amax(1)
        value=self.critic(torch.cat((mean,pooled),1)).squeeze(1)
        raw=self.distribution(decision)
        gap=torch.cat((torch.zeros_like(raw[:,:,:1]),F.softplus(raw[:,:,1:]).cumsum(2)*.25),2)
        q=raw[:,:,:1]+gap
        center=(q[:,:,2]*mask).sum(1)/denom.squeeze(1)
        q=q+(value-center)[:,None,None]
        predictions=torch.cat([head(decision) for head in self.estimators],2)
        predictions=predictions-(predictions*mask[:,:,None]).sum(1,keepdim=True)/denom[:,:,None]
        dis=predictions.std(2,unbiased=False)
        contrast=.7*q[:,:,2]+.3*q[:,:,0]
        gain=self.readout(decision).squeeze(-1)+self.spec['q_gain']*(contrast+predictions.mean(2))
        gain=gain-(gain*mask).sum(1,keepdim=True)/denom
        radius=self.spec['correction_radius']/(1+self.spec['uncertainty_weight']*dis)
        logits=self.skip(x[:,:,PRIOR_INDEX:PRIOR_INDEX+1]).squeeze(-1)+radius*(gain/radius).tanh()
        return logits.masked_fill(~mask,-1e9),value,q,predictions

    def outputs(self,x,mask):
        return self.estimates(x,mask)[:3]

    @torch.no_grad()
    def act_public(self,state):
        if not isinstance(state,PublicSchedulingState) or not state.raw_actions:
            raise ValueError('Expected an observed shop with legal actions')
        choice=0
        if len(state.raw_actions)>1:
            x,mask=action_batch([search_features(state,self.spec)])
            choice=int(self(x,mask)[0][0].argmax())
        t,m,o=state.raw_actions[choice]
        return Wait() if t<0 else Dispatch(int(state.original_ids[o]),int(m))
