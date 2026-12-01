from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from agent.experience_graph import pack
from agent.option_quantiles import OptionQuantileQ
from option_q_learning import double_loss,quantile_loss,transitions


def test_initial_reference_and_action_permutation_with_padding():
    torch.manual_seed(21)
    model=OptionQuantileQ(dict(width=32,prior_scale=.85))
    frame=np.random.default_rng(10).normal(size=(4,37)).astype(np.float32)
    order=[2,3,0,1]
    with torch.no_grad():
        initial=model(*pack([frame]))[0]
        assert int(initial.argmax())==int(frame[:,36].argmax())
        model.option_head.weight.normal_()
        score,base,q=model.distributions(*pack([frame]))
        other,v,r=model.distributions(*pack([frame[order],frame[:2]]))
        assert torch.allclose(q[0,order],r[0],atol=4e-6)
        assert torch.allclose(score[0,order],other[0],atol=4e-6) and torch.allclose(base[0],v[0],atol=2e-6)
        assert torch.all(other[1,2:]<-1e8)
        assert torch.allclose(score,q.mean(-1).max(-1).values)


def test_double_q_uses_online_choice_and_target_evaluation():
    class ConstantQ(torch.nn.Module):
        def __init__(self,scores):
            super().__init__()
            self.register_buffer("scores",torch.tensor(scores,dtype=torch.float32))
        def forward(self,x,mask):
            return self.scores.expand(len(x),-1),torch.full((len(x),),2.)
    frame=np.zeros((2,37),np.float32)
    rng=np.random.default_rng(16)
    online,target=ConstantQ([1,3]),ConstantQ([100,4])
    td,mc=double_loss(online,target,[(frame,0,1.,frame,3.)],rng,8)
    assert float(td)==3.5 and float(mc)==0.
    td,mc=double_loss(online,target,[(frame,0,1.,None,3.)],rng,8)
    assert float(td)==1.5 and float(mc)==0.


def test_five_step_order_rewards_and_measured_quantiles():
    frames=[np.full((2,37),i,np.float32) for i in range(7)]
    graph=SimpleNamespace(frames=frames)
    path=[(i,0,3+i//2) for i in range(7)]
    replay=transitions(graph,path,9,np.random.default_rng(1))
    first=replay[0]
    assert first[2]==2. and first[3] is frames[5] and first[4]==6.
    assert replay[-1][2]==3. and replay[-1][3] is None
    target=torch.tensor([[[0.,0.,0.],[2.,2.,2.],[1.,1.,1.]]])
    fitted=target[:,:,:1].expand(-1,-1,5).clone().requires_grad_()
    tau=torch.tensor([.1,.3,.5,.7,.9])
    assert quantile_loss(fitted,target,tau)==0
    loss=quantile_loss(fitted,1.+target,tau)
    loss.backward()
    assert (fitted.grad<0).all() and loss>0
