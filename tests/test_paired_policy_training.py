"""Exercise learned paired returns, causal branch targets and the closed-loop deployment actor."""
from pathlib import Path
import json
import sys

import numpy as np
import torch

from agent.dispatch_actor_critic import action_batch
from agent.neural_continuation import pack_parameters
from agent.option_search import fixed_option_parameters
from agent.paired_policy import PairedImprovementActor
from test_paired_option_value import _state

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from paired_rollout_learning import fit_paired_advantage,paired_returns,sample_future


def _model():
    spec=json.loads((ROOT/'configs/drl_rounds/r08.json').read_text())
    spec.update(paired_replicates=2,paired_low_per_rep=2,paired_high_per_rep=1,label_draws=2)
    torch.manual_seed(11)
    return PairedImprovementActor(spec)


def test_paired_actor_initial_controller_hidden_suffix_and_action_padding():
    model=_model()
    np.testing.assert_array_equal(pack_parameters(model.target),fixed_option_parameters())
    state,other=_state(),_state(True)
    frame=model.frame(state)
    np.testing.assert_array_equal(frame,model.frame(other))
    x,mask=action_batch([frame,frame[:2]])
    logits,value,q,estimates=model.decision_values(x,mask)
    assert value.shape==(2,) and torch.all(logits[~mask]<-1e6)
    assert (q.diff(dim=2)>=0).all() and estimates.shape==(*mask.shape,3)
    reverse,rm=action_batch([frame[::-1]])
    torch.testing.assert_close(logits[0].flip(0),model(reverse,rm)[0][0],atol=2e-5,rtol=2e-5)


def test_reinforcement_return_target_is_antisymmetric_and_preserves_root():
    model=_model();state=_state();initial=state.now,tuple(state.status),tuple(state.raw_actions)
    a,b=0,1
    delta,rate,steps=paired_returns(state,a,b,model.spec,np.random.default_rng(31))
    rev,other_rate,other_steps=paired_returns(state,b,a,model.spec,np.random.default_rng(31))
    assert delta==-rev and rate==other_rate and steps==other_steps and steps>0
    assert initial==(state.now,tuple(state.status),tuple(state.raw_actions))
    for actual,hidden in zip(sample_future(state,np.random.default_rng(21),model.spec),
                             sample_future(_state(True),np.random.default_rng(21),model.spec),strict=True):
        np.testing.assert_array_equal(actual,hidden)


def test_paired_return_fit_changes_deployed_advantage():
    model=_model();frame=model.frame(_state());x,m=action_batch([frame])
    anchor=int(frame[:,28].argmax());opponent=next(i for i in range(len(frame)) if i!=anchor)
    optimizer=torch.optim.Adam(model.parameters(),lr=.002)
    with torch.no_grad():
        initial=model.decision_values(x,m)[3][0,opponent].mean().item()
    pair=(frame,opponent,anchor,initial+1.,1.)
    loss,updates=fit_paired_advantage(model,optimizer,[pair],model.spec,np.random.default_rng(7))
    assert updates==model.spec['paired_fit_passes'] and loss>0
    assert model.decision_values(x,m)[3][0,opponent].mean().item()>initial
