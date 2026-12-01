"""Learn state-dependent marginal resource prices from actual feasible dispatch outcomes."""
import numpy as np
import torch
from torch import nn

from agent.causal_six import strong_return
from agent.experience_graph import ExperienceGraphActor,pack
from agent.recourse_features import encode_public
from agent.resource_prices import MODES,paired_menu
from environment.interfaces import Dispatch,Wait
from environment.public import PublicSchedulingState


def price_frame(state):
    if not isinstance(state,PublicSchedulingState) or not state.raw_actions:
        raise ValueError("Public legal dispatch commitments are required")
    projected,_,nodes=paired_menu(state)
    winner,scores,_,_,_,work=strong_return(state)
    robust=scores-scores.max()
    robust=np.array(robust,copy=True)
    robust[winner]+=.045
    frame=np.column_stack((encode_public(state,1)[:,:28],projected,robust)).astype(np.float32)
    if frame.shape!=(len(state.raw_actions),37) or not np.isfinite(frame).all():
        raise ValueError("The feasible policy-improvement menu is not action-aligned")
    return frame,nodes,work


class ResourcePriceActor(ExperienceGraphActor):
    """The actor learns a distribution over machine-capacity valuations and an action-value residual."""
    def __init__(self,spec):
        super().__init__(spec)
        width=spec["width"]
        self.prices=nn.Sequential(nn.Linear(2*width,width),nn.LayerNorm(width),nn.SiLU(),nn.Linear(width,9))
        self.veto=nn.Sequential(nn.Linear(2*width,width//2),nn.SiLU(),nn.Linear(width//2,1))
        nn.init.zeros_(self.prices[-1].weight)
        nn.init.zeros_(self.prices[-1].bias)
        self.register_buffer("initial_mix",torch.tensor(spec["price_prior"]).log())
        self.register_buffer("temperature_scale",torch.tensor(float(spec["score_scale"])))

    def outputs(self,x,mask):
        h=self.encoder(x.clamp(-10,10))
        mean=(h*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True)
        maximum=h.masked_fill(~mask[:,:,None],-1e9).amax(1)
        pooled=torch.cat((mean,maximum),-1)
        attention,_=self.attention(h,h,h,key_padding_mask=~mask,need_weights=False)
        z=self.transition(torch.cat((h,attention,h-mean[:,None]),-1))
        atoms=self.advantage(z)
        residual=self.preferences(z).squeeze(-1)+(atoms.softmax(-1)*self.atoms).sum(-1)
        logits=self.prices(pooled)+self.initial_mix
        mix=logits.softmax(-1)
        margins=x[:,:,28:37].clamp(-5.,1.)
        if self.view=="uniform_prices":
            mix=self.initial_mix.softmax(-1).expand(len(x),-1)
        returns=(margins*mix[:,None]).sum(-1)
        base=self.temperature_scale*returns
        # A learned continuous gate limits the movement away from a feasible physical commitment.
        bound=.20+1.80*self.veto(pooled).sigmoid()
        score=base+bound*residual
        if self.view=="prices_only":
            score=base
        elif self.view=="neural_only":
            score=residual
        elif self.view=="prior_only":
            score=self.temperature_scale*(margins*self.initial_mix.softmax(-1)).sum(-1)
        elif self.view=="six_only":
            score=margins[:,:,-1]
        elif self.view in MODES:
            score=margins[:,:,MODES.index(self.view)]
        return score.masked_fill(~mask,-1e9),self.value(pooled).squeeze(1),atoms

    @torch.no_grad()
    def act_public(self,state):
        if not isinstance(state,PublicSchedulingState) or not state.raw_actions:
            raise ValueError("An arrived-order snapshot with feasible machine assignments is required")
        a=0
        if len(state.raw_actions)>1:
            f,_,_=price_frame(state)
            a=int(self(*pack([f]))[0].argmax())
        t,m,j=state.raw_actions[a]
        return Wait() if t<0 else Dispatch(int(state.original_ids[j]),int(m))
