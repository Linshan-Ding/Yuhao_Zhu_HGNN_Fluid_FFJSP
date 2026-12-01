"""Action-set actor–critic with attainable-return learning and a policy update constrained by public-state occupancy."""
import math

import numpy as np
import torch
from torch import nn

from environment.interfaces import Dispatch,Wait
from environment.public import PublicSchedulingState


def forecast_batch(frames):
    if not frames or any(np.ndim(f)!=2 or f.shape[1]!=52 or len(f)==0 for f in frames):
        raise ValueError('At least one legal 52-feature action is required per shop')
    lengths=np.asarray([len(f) for f in frames])
    x=np.zeros((len(frames),int(lengths.max()),52),dtype=np.float32)
    for i,frame in enumerate(frames):x[i,:len(frame)]=frame
    return torch.from_numpy(x),torch.from_numpy(np.arange(x.shape[1])[None,:]<lengths[:,None])


class ForecastSearch:
    def __init__(self,spec):self.spec=spec

    def act_public(self,state):
        from agent.forecast_value import forecast_frame
        if not isinstance(state,PublicSchedulingState) or not state.raw_actions:
            raise ValueError('Expected a public decision with a legal dispatch')
        idx=0 if len(state.raw_actions)==1 else int(forecast_frame(state,self.spec)[:,28].argmax())
        task,machine,order=state.raw_actions[idx]
        return Wait() if task<0 else Dispatch(int(state.original_ids[order]),int(machine))


class ForecastActorCritic(nn.Module):
    def __init__(self,spec):
        super().__init__();self.spec=dict(spec);d=spec['width'];k=spec['projection_width']
        self.embed=nn.Sequential(nn.Linear(52,d),nn.SiLU(),nn.Linear(d,d),nn.LayerNorm(d))
        self.attention=nn.MultiheadAttention(d,3,batch_first=True)
        self.posterior=nn.Sequential(nn.Linear(3*d,d),nn.SiLU(),nn.Linear(d,3))
        self.policy_embed=nn.Sequential(nn.Linear(52+d,d),nn.LayerNorm(d),nn.SiLU(),nn.Linear(d,d),nn.SiLU())
        self.critic=nn.Sequential(nn.Linear(2*d,d),nn.SiLU(),nn.Linear(d,1))
        self.ppo=nn.Linear(d,1,bias=False)
        self.skip=nn.Linear(1,1,bias=False)
        self.projection=nn.Linear(k,1,bias=False)
        self.skip.requires_grad_(False)
        self.projection.requires_grad_(False)
        # Shared stationary Fourier features give the return-constrained natural update a smooth
        # action basis. It contains no trajectory index, shop ID or stored example.
        self.register_buffer('frequencies',torch.randn(52+d,k//2)*spec['projection_frequency'])
        self.register_buffer('phase',torch.rand(k//2)*(2*math.pi))
        with torch.no_grad():
            self.posterior[-1].weight.zero_();self.posterior[-1].bias.zero_()
            self.ppo.weight.zero_();self.projection.weight.zero_()
            self.skip.weight.fill_(spec['logit_scale']*(1-spec['attainable_weight']))

    def attainable(self,x,mask):
        root=(x[:,:,51]>.5)&mask
        if not torch.all(root.sum(1)==1):raise ValueError('Each menu needs one physical reference')
        h=self.embed(x.clamp(-10,10));context,_=self.attention(h,h,h,key_padding_mask=~mask,need_weights=False)
        anchor=(h*root[:,:,None]).sum(1,keepdim=True)
        relative=self.posterior(torch.cat((h,context,h-anchor),dim=2))
        relative=relative-(relative*root[:,:,None]).sum(1,keepdim=True)
        hindsight=x[:,:,35]+relative[:,:,0]
        attainable=x[:,:,35]+relative[:,:,2]
        return hindsight,relative[:,:,1],attainable,context

    def components(self,x,mask):
        _,_,q,context=self.attainable(x,mask)
        # The transfer estimator is fitted to independent terminal returns. The actor and state
        # critic receive PPO gradients without contaminating those targets with fixed-shop noise.
        h=self.policy_embed(torch.cat((x.clamp(-8,8),context.detach()),dim=2))
        n=mask.sum(1,keepdim=True);mean=(h*mask[:,:,None]).sum(1)/n
        maximum=h.masked_fill(~mask[:,:,None],-1e9).amax(1)
        value=self.critic(torch.cat((mean,maximum),dim=1)).squeeze(1)
        z=torch.cat((x.clamp(-4,4).tanh(),context.detach().tanh()),dim=2)
        angle=z@self.frequencies+self.phase
        basis=torch.cat((angle.cos(),angle.sin()),dim=2)/math.sqrt(self.frequencies.shape[1])
        direct=self.skip(x[:,:,28:29]).squeeze(2)
        global_score=direct+self.spec['logit_scale']*self.spec['attainable_weight']*q.detach()
        root=(x[:,:,51]>.5)&mask
        p=self.spec['ppo_radius']*self.ppo(h).squeeze(2).tanh()
        policy=global_score+p-(p*root).sum(1,keepdim=True)+self.projection(basis).squeeze(2)
        return policy.masked_fill(~mask,-1e9),value,basis,global_score.masked_fill(~mask,-1e9)

    def forward(self,x,mask):
        return self.components(x,mask)[:2]

    @torch.no_grad()
    def act_public(self,state):
        from agent.forecast_value import forecast_frame
        if not isinstance(state,PublicSchedulingState) or not state.raw_actions:
            raise ValueError('Expected a public decision with a legal dispatch')
        idx=0
        if len(state.raw_actions)>1:
            x,m=forecast_batch([forecast_frame(state,self.spec)])
            idx=int(self(x,m)[0][0].argmax())
        task,machine,order=state.raw_actions[idx]
        return Wait() if task<0 else Dispatch(int(state.original_ids[order]),int(machine))
