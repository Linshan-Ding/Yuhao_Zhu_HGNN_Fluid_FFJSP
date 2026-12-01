import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from agent.causal_six import strong_return
from agent.experience_graph import pack
from agent.price_actor import ResourcePriceActor,price_frame
from agent.resource_prices import MODES
from configs.experiment import config,environment_config
from data.generator import load_instance_csv
from environment.public import SchedulingEnv
from resource_price_learning import PriceReturns,paired_loss
from train_drl_epochs import ANCHOR

SPEC=json.loads((ROOT/"configs/drl_rounds/r15.json").read_text(encoding="utf8"))


def test_fixed_price_views_are_feasible_public_actions_and_reproduce_reference():
    env=SchedulingEnv(load_instance_csv(ANCHOR),environment_config(config()))
    while len(env.candidate_actions())==1:
        env.step(env.candidate_actions()[0])
    s=env.public_state()
    frame,nodes,work=price_frame(s)
    assert s.instance.order_count<24 and frame.shape==(len(s.raw_actions),37) and nodes>0 and work>=0
    assert np.isfinite(frame).all() and np.allclose(frame[:,28:36].max(0),0.)
    empty=s.fork([],[],[]).public_state()
    alternative=s.fork([1,0],[s.now+1.,s.now+2.],[s.now+35.,s.now+44.]).public_state()
    for variant in (empty,alternative):
        assert variant.raw_actions==s.raw_actions and np.array_equal(price_frame(variant)[0],frame)
    actor=ResourcePriceActor(SPEC).eval()
    with torch.no_grad():
        for idx,view in enumerate((*MODES,"six_only")):
            actor.view=view
            logits,_=actor(*pack([frame]))
            assert int(logits.argmax())==int(frame[:,28+idx].argmax())
        assert int(logits.argmax())==strong_return(s)[0]


def test_trainable_pricing_and_relative_returns_respect_padding_and_permutations():
    torch.manual_seed(67)
    rng=np.random.default_rng(55)
    actor=ResourcePriceActor(SPEC)
    corpus=PriceReturns()
    loss=corpus.loss(actor,rng,30)
    loss.backward()
    assert actor.prices[-1].weight.grad.norm()>0 and actor.advantage.weight.grad.norm()>0
    frame=next(f for f in corpus.frames if len(f)>=3)
    order=rng.permutation(len(frame))
    with torch.no_grad():
        a,v=actor(*pack([frame]))
        b,w=actor(*pack([frame[order],frame[:1]]))
        assert torch.allclose(a[0,order],b[0],atol=3e-6) and torch.allclose(v[0],w[0],atol=1e-6)
        assert torch.all(b[1,1:] < -1e8)


def test_paired_terminal_difference_has_a_signed_policy_gradient():
    from agent.dispatch_actor_critic import behavior
    torch.manual_seed(9)
    actor=ResourcePriceActor(SPEC)
    rng=np.random.default_rng(7)
    frame=rng.normal(size=(3,37)).astype(np.float32)
    x,mask=pack([frame])
    with torch.no_grad():
        logits,_=actor(x,mask)
        _,lp=behavior(logits,mask,1.,.05)
    trace=[(frame,0,float(lp[0,0]),0.,0.)]
    def derivative(gain):
        actor.zero_grad()
        loss=paired_loss(actor,[(trace,gain)],rng,1.,.05)
        loss.backward()
        return actor.prices[-1].weight.grad.detach().clone()
    positive,negative,tied=derivative(1.),derivative(-1.),derivative(0.)
    assert positive.norm()>0 and torch.allclose(positive,-negative,atol=1e-8) and tied.norm()==0
