"""Distributional actor–critic for deciding when to depart from a feasible reference dispatch."""
import torch
from torch import nn
from torch.nn import functional as F

from agent.dispatch_actor_critic import action_batch
from agent.recourse_actor_critic import RecourseActorCritic
from environment.interfaces import Dispatch,Wait
from environment.public import PublicSchedulingState


class ClosedSearchPolicy:
    def __init__(self,spec):
        self.spec=spec

    def act_public(self,state):
        from agent.intervention_frame import coherent_reference,intervention_frame
        index=0
        if len(state.raw_actions)>1:
            index=int(coherent_reference(intervention_frame(state,self.spec)).argmax())
        task,machine,order=state.raw_actions[index]
        return Wait() if task<0 else Dispatch(int(state.original_ids[order]),int(machine))


class InterventionActor(RecourseActorCritic):
    """A learned return posterior and a dual price for interventions on new training shops."""
    def __init__(self,spec):
        super().__init__(spec)
        d=spec['width']
        self.posterior=nn.Sequential(nn.Linear(d+8,d),nn.SiLU(),nn.Linear(d,5))
        self.confidence=nn.Sequential(nn.Linear(8,16),nn.SiLU(),nn.Linear(16,1))
        self.skip=nn.Linear(1,1,bias=False)
        self.calibration=nn.Parameter(torch.zeros(6))
        self.register_buffer('price',torch.tensor(float(spec['initial_price'])))
        with torch.no_grad():
            self.posterior[-1].weight.mul_(.03);self.posterior[-1].bias.zero_()
            self.confidence[-1].weight.zero_();self.confidence[-1].bias.fill_(-1.8)
            self.skip.weight.fill_(spec['prior_init'])

    def frame(self,state,base=None):
        from agent.intervention_frame import intervention_frame
        return intervention_frame(state,self.spec,base)

    def decisions(self,x,mask):
        from agent.intervention_frame import coherent_reference
        x=x.clamp(-12,12);n=mask.sum(1,keepdim=True)
        h=self.embed(x)
        mean=(h*mask.unsqueeze(2)).sum(1)/n
        affin=(self.query(h)@self.key(h).transpose(1,2))/h.shape[-1]**.5
        ctx=affin.masked_fill(~mask[:,None,:],-1e9).softmax(2)@self.value(h)
        dec=self.fuse(torch.cat((h,ctx,h-mean[:,None,:]),2))
        peak=h.masked_fill(~mask.unsqueeze(2),-1e9).amax(1)
        value=self.critic(torch.cat((mean,peak),1)).squeeze(1)
        raw=self.distribution(dec)
        q=raw[:,:,:1]+torch.cat((torch.zeros_like(raw[:,:,:1]),F.softplus(raw[:,:,1:]).cumsum(2)*.25),2)
        q=q+(value-(q[:,:,2]*mask).sum(1)/n[:,0])[:,None,None]
        anchors=(x[:,:,30]>1.5)&mask
        if not torch.all(anchors.sum(1)==1):
            raise ValueError('Each public action set requires exactly one reference anchor')
        anchor=anchors.float().unsqueeze(2)
        evidence=torch.stack((x[:,:,33],x[:,:,34],x[:,:,35],x[:,:,36],x[:,:,38],x[:,:,39],
                              (x[:,:,31]-x[:,:,32]).abs(),x[:,:,29].clamp(-3,0)),2)
        post=self.posterior(torch.cat((dec,evidence),2))
        # The sampled count difference is a skip connection for the independent-return target.
        expected=x[:,:,33]+post[:,:,0]-(post[:,:,:1]*anchor).sum(1)
        pclass=post[:,:,1:4]
        noise=F.softplus(post[:,:,4])+.05
        ref=coherent_reference(x)
        # Prefer the known anchor on ties, otherwise retain the original stable legal order.
        ar=torch.arange(len(x),device=x.device)
        maximum=ref.masked_fill(~mask,-1e9).amax(1)
        fixed=torch.where((ref*anchors).sum(1)>=maximum-1e-7,anchors.long().argmax(1),
                          ref.masked_fill(~mask,-1e9).argmax(1))
        is_reference=torch.zeros_like(mask);is_reference[ar,fixed]=True
        gain=expected-expected[ar,fixed,None]
        observed=(x[:,:,30]>.5)&mask
        trust=torch.sigmoid(self.confidence(evidence).squeeze(2)+self.calibration[0])
        probability=pclass.softmax(2)
        directions=(probability[:,:,2]-probability[:,:,0])
        phi=torch.stack((gain,x[:,:,38],x[:,:,33]-ref,directions,x[:,:,37].clamp(-2,2)),2)
        calibration=(phi*self.calibration[1:].tanh()).sum(2)
        rank=self.readout(dec).squeeze(2)+self.spec['q_gain']*(.7*q[:,:,2]+.3*q[:,:,0])
        rank=rank-rank[ar,fixed,None]
        radius=self.spec['correction_radius']
        innovation=(self.spec['posterior_gain']*trust*(gain-(ref-ref[ar,fixed,None]))/(1+x[:,:,34]+.25*noise)
                    +.5*calibration+radius*(rank/radius).tanh())
        # Strongly disfavored unqueried moves remain explorable under PPO's epsilon policy.
        innovation=torch.where(observed,innovation,.22*innovation)
        direct=ref-ref[ar,fixed,None]
        price=self.price*(~is_reference).float()
        logits=self.skip(direct.unsqueeze(2)).squeeze(2)+innovation-price
        return logits.masked_fill(~mask,-1e9),value,q,expected,pclass,noise,is_reference

    def outputs(self,x,mask):
        return self.decisions(x,mask)[:3]

    @torch.no_grad()
    def adjust_price(self,frames):
        if not frames:
            return 0.
        x,m=action_batch(frames)
        logits,_,_,_,_,_,ref=self.decisions(x,m)
        chosen=logits.argmax(1)
        rate=(~ref[torch.arange(len(frames)),chosen]).float().mean()
        self.price.add_(self.spec['dual_rate']*(rate-self.spec['intervention_rate'])).clamp_(
            self.spec['minimum_price'],self.spec['maximum_price'])
        return float(rate)

    @torch.no_grad()
    def act_public(self,state):
        if not isinstance(state,PublicSchedulingState) or not state.raw_actions:
            raise ValueError('Expected a public scheduling decision')
        i=0
        if len(state.raw_actions)>1:
            x,mask=action_batch([self.frame(state)]);i=int(self(x,mask)[0][0].argmax())
        task,machine,order=state.raw_actions[i]
        return Wait() if task<0 else Dispatch(int(state.original_ids[order]),int(machine))
