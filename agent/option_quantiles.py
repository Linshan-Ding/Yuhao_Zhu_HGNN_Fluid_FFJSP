"""Action values for executable scheduling continuations under a common uncertain order stream."""
import torch
from torch import nn

from agent.experience_graph import pack
from agent.price_actor import price_frame
from environment.interfaces import Dispatch,Wait
from environment.public import PublicSchedulingState


class OptionQuantileQ(nn.Module):
    """A distributional Q-network with separate continuations and a common physical reference."""
    def __init__(self,spec):
        super().__init__()
        d=spec["width"]
        self.encoder=nn.Sequential(nn.Linear(37,d),nn.LayerNorm(d),nn.SiLU(),nn.Linear(d,d))
        self.attention=nn.MultiheadAttention(d,4,batch_first=True)
        self.actions=nn.Sequential(nn.Linear(3*d,d),nn.LayerNorm(d),nn.SiLU(),nn.Linear(d,d),nn.SiLU())
        self.option_head=nn.Linear(d,15)
        self.state_value=nn.Sequential(nn.Linear(2*d,d),nn.LayerNorm(d),nn.SiLU(),nn.Linear(d,1))
        nn.init.zeros_(self.option_head.weight)
        nn.init.zeros_(self.option_head.bias)
        self.register_buffer("fractions",torch.tensor([.1,.3,.5,.7,.9]))
        self.register_buffer("prior_scale",torch.tensor(float(spec["prior_scale"])))
        self.view="deep"

    def distributions(self,x,mask):
        h=self.encoder(x.clamp(-10,10))
        mean=(h*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True)
        peak=h.masked_fill(~mask[:,:,None],-1e9).amax(1)
        context,_=self.attention(h,h,h,key_padding_mask=~mask,need_weights=False)
        z=self.actions(torch.cat((h,context,h-mean[:,None]),-1))
        residual=self.option_head(z).reshape(*x.shape[:2],3,5)
        physical=x[:,:,36]*self.prior_scale
        anchor=x[:,:,36].masked_fill(~mask,-1e9).argmax(1)
        residual=residual-residual[torch.arange(len(x)),anchor,0,:].mean(-1)[:,None,None,None]
        margin=physical-physical[torch.arange(len(x)),anchor,None]
        quantiles=residual+margin[:,:,None,None]
        v=self.state_value(torch.cat((mean,peak),-1)).squeeze(-1)*8.
        # Reduce over future outcomes before selecting a continuation. A single
        # continuing policy must serve all futures that are still indistinguishable.
        expected=quantiles.mean(-1)
        score=expected.max(-1).values
        if self.view=="single_continuation":
            score=expected[:,:,0]
        elif self.view=="average_continuation":
            score=expected.mean(-1)
        elif self.view=="neural_only":
            score=residual.mean(-1).max(-1).values
        elif self.view in ("prior_only","six_only"):
            score=margin
        elif self.view in ("deadline","low"):
            score=x[:,:,34 if self.view=="deadline" else 29]
        return score.masked_fill(~mask,-1e9),v,quantiles

    def forward(self,x,mask):
        a,v,_=self.distributions(x,mask)
        return a,v

    @torch.no_grad()
    def act_public(self,state):
        if not isinstance(state,PublicSchedulingState) or not state.raw_actions:
            raise ValueError("A public dispatch state is required")
        a=0
        if len(state.raw_actions)>1:
            frame,_,_=price_frame(state)
            a=int(self(*pack([frame]))[0].argmax())
        task,m,j=state.raw_actions[a]
        return Wait() if task<0 else Dispatch(int(state.original_ids[j]),m)
