"""A public-action actor–critic with a learned counterfactual choice between two causal advisers."""
import math

import numpy as np
import torch
from torch import nn

from agent.forecast_value import forecast_frame
from agent.recourse_features import public_catalog
from environment.env import IN_PROCESS,WAITING
from environment.interfaces import Dispatch,Wait
from environment.public import PublicSchedulingState


TOKEN=111
CHEAP=111
ADVISER=112
RELATION=113
WIDTH=114


def exchange_kind(raw,a,b):
    action,machine,order=raw[a];other,next_machine,next_order=raw[b]
    if a==b:return 0
    if action<0 or other<0:return 2
    if order==next_order:return 3
    if machine==next_machine:return 4
    return 5


def rival_tokens(state):
    """Consequences for each visible rival order, with phase-aligned features for different shop sizes."""
    raw=np.asarray(state.raw_actions);count=len(raw);cat=public_catalog(state)
    active=np.flatnonzero((state.status==WAITING)|(state.status==IN_PROCESS));prod=state.instance.order_product[active]
    stage=state.stage[active].astype(int);busy=state.status[active]==IN_PROCESS;S=state.instance.stage_count;t=max(float(state.t_ref),1.)
    avail=np.maximum(0.,state.machine_free-state.now);ready=np.zeros(len(active))
    for i in np.flatnonzero(busy):ready[i]=avail[int(np.flatnonzero(state.machine_busy==active[i])[0])]
    free=np.broadcast_to(avail,(count+1,len(avail))).copy();start=np.broadcast_to(ready,(count+1,len(active))).copy()
    next_stage=np.broadcast_to(stage+busy,(count+1,len(active))).copy();own=np.zeros((count,len(active)))
    shared=own.copy();relative=own.copy()
    for i,(task,machine,order) in enumerate(raw):
        if task<0:
            remaining=avail[state.machine_busy>=0]
            if len(remaining):start[i]=np.maximum(start[i],remaining.min())
        else:
            k=int(np.flatnonzero(active==order)[0]);duration=cat.durations[task,machine]
            free[i,machine]=duration;start[i,k]=duration;next_stage[i,k]+=1;own[i,k]=1.
            shared[i]=cat.durations[prod*S+stage,machine]>0;relative[i]=cat.durations[prod*S+stage,machine]/t
    for j,(machines,durations) in enumerate(zip(cat.stage_machines,cat.stage_times,strict=True)):
        earliest=(np.maximum(start[:,:,None],free[:,None,machines])+durations[prod][None,:,:]).min(2)
        start=np.where(next_stage<=j,earliest,start)
    due=state.instance.due_dates[active]-state.now;slack=(due[None,:]-start)/t
    features=[stage/max(S-1,1),busy,ready/t,(state.now-state.instance.arrival_times[active])/t,due/t,slack[-1],cat.remaining[prod,stage]/t]
    for phase in (0.,.5,1.):
        pos=phase*(S-1);left=int(np.floor(pos));right=int(np.ceil(pos));w=pos-left
        features.extend(((cat.fast[prod,left]*(1-w)+cat.fast[prod,right]*w)/t,
            cat.choices[prod*S+left]/len(cat.stage_machines[left])*(1-w)+cat.choices[prod*S+right]/len(cat.stage_machines[right])*w))
    values=np.stack(np.broadcast_arrays(*[np.broadcast_to(v,own.shape) for v in features],own,shared,relative,
                        slack[:-1],(start[:-1]-start[-1])/t),axis=-1).astype(np.float32)
    return np.column_stack((values.mean(1),values.min(1),values.max(1)))


def encode_menu(state,spec,*,adviser=None):
    if not isinstance(state,PublicSchedulingState) or not state.raw_actions:raise ValueError('A public legal action set is required')
    if adviser is None:
        from agent.causal_six import strong_return
        adviser=strong_return
    frame=forecast_frame(state,spec);root=int(frame[:,28].argmax());best,score,prior,signed,valid,work=adviser(state)
    relation=exchange_kind(state.raw_actions,root,best);idx=np.arange(len(frame))
    x=np.column_stack((frame,rival_tokens(state),prior,score,signed,valid,idx==root,idx==best,np.full(len(frame),relation))).astype(np.float32)
    if x.shape!=(len(frame),WIDTH) or not np.isfinite(x).all():raise ValueError('Invalid public dispatch representation')
    return x,int(work)


def pack(frames):
    if not frames:raise ValueError('A dispatch batch cannot be empty')
    lens=np.array([len(f) for f in frames]);x=np.zeros((len(lens),lens.max(),WIDTH),np.float32)
    for i,f in enumerate(frames):
        if f.shape!=(lens[i],WIDTH) or lens[i]<1:raise ValueError('A legal menu has an incompatible action encoding')
        x[i,:lens[i]]=f
    return torch.from_numpy(x),torch.from_numpy(np.arange(x.shape[1])[None,:]<lens[:,None])


class PairedReturn(nn.Module):
    def __init__(self):
        super().__init__();d=32
        self.embed=nn.Sequential(nn.Linear(TOKEN,d),nn.LayerNorm(d),nn.SiLU(),nn.Linear(d,d),nn.SiLU())
        self.context=nn.Sequential(nn.Linear(35,d),nn.SiLU())
        self.pair=nn.Sequential(nn.Linear(4*d,48),nn.SiLU(),nn.Dropout(.10),nn.Linear(48,3))

    def forward(self,a,b,g):
        left=self.embed(a.clamp(-6,6));right=self.embed(b.clamp(-6,6));context=self.context(g.clamp(-6,6))
        def ordered(u,v):return self.pair(torch.cat((u,v,v-u,context),1))
        z=ordered(left,right);w=ordered(right,left)
        return z[:,0]-w[:,0],torch.stack((z[:,2]-w[:,2],.5*(z[:,1]+w[:,1]),w[:,2]-z[:,2]),1)


class QueryActorCritic(nn.Module):
    def __init__(self,spec):
        super().__init__();self.spec=spec;d=spec['width'];k=spec['projection_width']
        self.returns=nn.ModuleList([PairedReturn() for _ in range(spec['return_heads'])]);self.register_buffer('threshold',torch.tensor(0.))
        self.encoder=nn.Sequential(nn.Linear(TOKEN,d),nn.LayerNorm(d),nn.SiLU(),nn.Linear(d,d),nn.SiLU())
        self.attention=nn.MultiheadAttention(d,4,batch_first=True)
        self.fuse=nn.Sequential(nn.Linear(3*d,d),nn.SiLU(),nn.Linear(d,d),nn.LayerNorm(d))
        self.actor=nn.Linear(d,1,bias=False);self.critic=nn.Sequential(nn.Linear(2*d,d),nn.SiLU(),nn.Linear(d,1))
        self.projection=nn.Linear(k,1,bias=False);self.projection.requires_grad_(False)
        self.register_buffer('frequencies',torch.randn(TOKEN,k//2)*spec['projection_frequency']);self.register_buffer('phase',torch.rand(k//2)*2*math.pi)
        self.view='deep'
        with torch.no_grad():self.actor.weight.zero_();self.projection.weight.zero_()

    def components(self,x,mask):
        first=(x[:,:,CHEAP]>.5)&mask;second=(x[:,:,ADVISER]>.5)&mask
        if not torch.all((first.sum(1)==1)&(second.sum(1)==1)):raise ValueError('Each adviser must propose one legal action')
        token=x[:,:,:TOKEN];a=(token*first[:,:,None]).sum(1);b=(token*second[:,:,None]).sum(1)
        length=mask.sum(1,keepdim=True);avg=(x[:,:,:28]*mask[:,:,None]).sum(1)/length
        rel=torch.nn.functional.one_hot(x[:,0,RELATION].long(),6).float();g=torch.cat((avg,length.float().log1p(),rel),1)
        q=torch.stack([head(a,b,g)[0] for head in self.returns]).mean(0)
        preferred=torch.where((q>self.threshold)[:,None],second,first)
        # The physical certificates rank all other legal rivals. The return head chooses one adviser on contested roots.
        scores=self.spec['logit_scale']*x[:,:,107];top=scores.masked_fill(~mask,-1e9).amax(1,keepdim=True)
        base=scores+preferred*(top-(scores*preferred).sum(1,keepdim=True)+self.spec['choice_margin'])
        h=self.encoder(token.clamp(-7,7));context,_=self.attention(h,h,h,key_padding_mask=~mask,need_weights=False)
        mean=(h*mask[:,:,None]).sum(1)/length;rep=self.fuse(torch.cat((h,context,h-mean[:,None,:]),2))
        critic=self.critic(torch.cat((mean,h.masked_fill(~mask[:,:,None],-1e9).amax(1)),1)).squeeze(1)
        theta=token.clamp(-4,4).tanh()@self.frequencies+self.phase
        phi=torch.cat((theta.cos(),theta.sin()),2)/math.sqrt(self.frequencies.shape[1]);ppo=self.spec['ppo_radius']*self.actor(rep).squeeze(2).tanh()
        if self.view=='adviser_only':logits=second.float()
        elif self.view=='cheap_only':logits=first.float()
        elif self.view=='transfer_only':logits=base
        elif self.view=='neural_only':logits=preferred.float()*.05+ppo+self.projection(phi).squeeze(2)
        else:logits=base+ppo+self.projection(phi).squeeze(2)
        return logits.masked_fill(~mask,-1e9),critic,phi,base.masked_fill(~mask,-1e9)

    def forward(self,x,mask):return self.components(x,mask)[:2]

    @torch.no_grad()
    def act_public(self,state):
        if not isinstance(state,PublicSchedulingState) or not state.raw_actions:raise ValueError('A public legal decision is required')
        idx=0 if len(state.raw_actions)==1 else int(self(*pack([encode_menu(state,self.spec)[0]]))[0][0].argmax())
        task,machine,order=state.raw_actions[idx]
        return Wait() if task<0 else Dispatch(int(state.original_ids[order]),int(machine))
