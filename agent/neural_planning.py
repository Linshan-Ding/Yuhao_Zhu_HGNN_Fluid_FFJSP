"""Use a learned continuation policy inside the action-value calculation at dispatch time."""
import numpy as np
import torch
from torch import nn

from agent.dispatch_actor_critic import action_batch
from agent.recourse_actor_critic import RecourseActorCritic
from agent.search_value import search_features
from environment.interfaces import Dispatch,Wait
from environment.public import PublicSchedulingState


class NeuralPlanningActor(RecourseActorCritic):
    def __init__(self,spec):
        from agent.neural_continuation import ContinuationMLP
        super().__init__(spec)
        self.continuation=ContinuationMLP()
        self.target=ContinuationMLP()
        self.target.load_state_dict(self.continuation.state_dict())
        self.target.requires_grad_(False)
        self.reliability=nn.Sequential(nn.Linear(4,12),nn.SiLU(),nn.Linear(12,1))
        nn.init.zeros_(self.reliability[-1].weight);nn.init.zeros_(self.reliability[-1].bias)
        self.skip=nn.Linear(1,1,bias=False)
        nn.init.constant_(self.skip.weight,spec['prior_init'])
        self._packed=None

    def sync(self):
        self.target.load_state_dict(self.continuation.state_dict())
        self._packed=None

    def frame(self,state,base=None):
        from agent.neural_continuation import pack_parameters,continuation_values
        if self._packed is None:
            self._packed=pack_parameters(self.target)
        x=search_features(state,self.spec) if base is None else base.copy()
        v=continuation_values(state,self._packed)
        # All actions are assessed under the same sampled futures and prices.
        # The absolute gain against a fixed continuation is retained for option selection.
        x[:,29]=v[:,1]
        x[:,30]=v[:,6]
        x[:,31]=v[:,7]
        x[:,32]=v[:,9]
        x[:,33]=np.sqrt(np.maximum(v[:,10],0)/5)
        x[:,34]=v[:,2]-v[:,2].mean()
        x[:,35]=v[:,3]-v[:,3].mean()
        x[:,36]=v[:,4]-v[:,4].mean()
        x[:,37]=v[:,8]-v[:,8].mean()
        x[:,38]=v[:,11]-v[:,11].mean()
        x[:,39]=v[:,5]-v[:,5].mean()
        return x

    def outputs(self,x,mask):
        x=x.clamp(-12,12)
        h=self.embed(x);n=mask.sum(1,keepdim=True)
        mean=(h*mask[:,:,None]).sum(1)/n
        att=self.query(h)@self.key(h).transpose(1,2)/h.shape[-1]**.5
        ctx=att.masked_fill(~mask[:,None,:],-1e9).softmax(2)@self.value(h)
        dec=self.fuse(torch.cat((h,ctx,h-mean[:,None]),2))
        high=h.masked_fill(~mask[:,:,None],-1e9).amax(1)
        value=self.critic(torch.cat((mean,high),1)).squeeze(1)
        raw=self.distribution(dec)
        q=raw[:,:,:1]+torch.cat((torch.zeros_like(raw[:,:,:1]),nn.functional.softplus(raw[:,:,1:]).cumsum(2)*.25),2)
        q=q+(value-(q[:,:,2]*mask).sum(1)/n[:,0])[:,None,None]
        evidence=(x[:,:,30:34]*mask[:,:,None]).sum(1)/n
        rel=self.reliability(evidence).clamp(-3,3)
        weight=.06+.42*(rel+2*evidence[:,:1]-evidence[:,3:4]).sigmoid()
        bonus=(x[:,:,30]-x[:,:,33]).clamp_min(0)
        portfolio=(1-weight)*x[:,:,28]+weight*x[:,:,29]+.45*(bonus-(bonus*mask).sum(1,keepdim=True)/n)
        residual=self.readout(dec).squeeze(-1)+self.spec['q_gain']*(.7*q[:,:,2]+.3*q[:,:,0])
        residual=residual-(residual*mask).sum(1,keepdim=True)/n
        radius=self.spec['correction_radius']
        logits=self.skip(portfolio[:,:,None]).squeeze(-1)+radius*(residual/radius).tanh()
        return logits.masked_fill(~mask,-1e9),value,q

    @torch.no_grad()
    def act_public(self,state):
        if not isinstance(state,PublicSchedulingState) or not state.raw_actions:
            raise ValueError('Expected an observed scheduling decision')
        i=0
        if len(state.raw_actions)>1:
            x,m=action_batch([self.frame(state)]);i=int(self(x,m)[0].argmax())
        t,m,o=state.raw_actions[i]
        return Wait() if t<0 else Dispatch(int(state.original_ids[o]),int(m))
