"""Learn both a continuation option and a policy for choosing the next feasible commitment."""
import numpy as np
import torch
from torch import nn

from agent.dispatch_actor_critic import action_batch
from agent.neural_planning import NeuralPlanningActor
from agent.search_value import search_features
from environment.interfaces import Dispatch,Wait


def option_frame(state,spec,parameters,base=None):
    from agent.option_search import option_values
    x=search_features(state,spec) if base is None else base.copy()
    demand=x[:,38].copy()
    v=option_values(state,parameters)
    x[:,29]=v[:,1];x[:,30]=v[:,7]
    x[:,31]=v[:,4]-v[:,4].mean();x[:,32]=v[:,10]-v[:,10].mean()
    x[:,33]=v[:,6]-v[:,6].mean();x[:,34]=v[:,14]-v[:,14].mean()
    x[:,35]=v[:,13];x[:,36]=np.sqrt(np.maximum(v[:,12],0)/5)
    x[:,37]=v[:,15]-v[:,15].mean();x[:,38]=demand;x[:,39]=v[:,9]-v[:,9].mean()
    return x


def reference_score(x):
    bonus=np.maximum(x[:,30]-x[:,36],0)
    return .62*x[:,28]+.38*x[:,29]+.18*(bonus-bonus.mean())


class StaticOptionSearch:
    def __init__(self,spec):
        self.spec=spec

    def act_public(self,s):
        i=int(reference_score(option_frame(s,self.spec,None)).argmax()) if len(s.raw_actions)>1 else 0
        t,m,o=s.raw_actions[i]
        return Wait() if t<0 else Dispatch(int(s.original_ids[o]),int(m))


class OptionIterationActor(NeuralPlanningActor):
    def __init__(self,spec):
        super().__init__(spec)
        self.calibration=nn.Parameter(torch.zeros(8))

    def frame(self,s,base=None):
        from agent.neural_continuation import pack_parameters
        if self._packed is None:self._packed=pack_parameters(self.target)
        return option_frame(s,self.spec,self._packed,base)

    def outputs(self,x,mask):
        x=x.clamp(-12,12);n=mask.sum(1,keepdim=True)
        h=self.embed(x);mean=(h*mask[:,:,None]).sum(1)/n
        att=self.query(h)@self.key(h).transpose(1,2)/h.shape[-1]**.5
        others=att.masked_fill(~mask[:,None,:],-1e9).softmax(2)@self.value(h)
        h2=self.fuse(torch.cat((h,others,h-mean[:,None,:]),2))
        peak=h.masked_fill(~mask[:,:,None],-1e9).amax(1);value=self.critic(torch.cat((mean,peak),1)).squeeze(1)
        raw=self.distribution(h2)
        gap=torch.cat((torch.zeros_like(raw[:,:,:1]),nn.functional.softplus(raw[:,:,1:]).cumsum(2)*.25),2)
        q=raw[:,:,:1]+gap;q=q+(value-(q[:,:,2]*mask).sum(1)/n[:,0])[:,None,None]
        ctx=(x[:,:,[30,34,35,36]]*mask[:,:,None]).sum(1)/n
        mix=.08+.60*(self.reliability(ctx)+self.calibration[0]).sigmoid()
        bonus=(x[:,:,30]-x[:,:,36]).clamp_min(0)
        score=(1-mix)*x[:,:,28]+mix*x[:,:,29]+.18*(bonus-(bonus*mask).sum(1,keepdim=True)/n)
        phi=x[:,:,[31,32,33,34,37,38,39]].clamp(-2.5,2.5)
        score=score+.50*(phi*self.calibration[1:].tanh()).sum(2)
        deep=self.readout(h2).squeeze(-1)+self.spec['q_gain']*(.7*q[:,:,2]+.3*q[:,:,0])
        deep=deep-(deep*mask).sum(1,keepdim=True)/n
        r=self.spec['correction_radius'];logits=self.skip(score[:,:,None]).squeeze(-1)+r*(deep/r).tanh()
        return logits.masked_fill(~mask,-1e9),value,q
