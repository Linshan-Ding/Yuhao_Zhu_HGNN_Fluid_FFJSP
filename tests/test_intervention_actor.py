"""Validate action alignment, intervention cost, independent return fitting and constrained proposals."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from agent.dispatch_actor_critic import action_batch
from agent.intervention_actor import InterventionActor
from agent.intervention_frame import DEFAULT_ASSET,corpus_frames

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from intervention_learning import by_shop,independent_update,propose,sample_corpus


def make_model():
    torch.manual_seed(3)
    return InterventionActor(json.loads((ROOT/'configs/drl_rounds/r09.json').read_text()))


def test_posterior_mask_action_permutation_and_intervention_price():
    model=make_model()
    frame=corpus_frames()[0][0]
    x,m=action_batch([frame,frame[::-1]])
    logits,value,q,mean,classes,noise,ref=model.decisions(x,m)
    torch.testing.assert_close(logits[0].flip(0),logits[1],rtol=2e-5,atol=2e-5)
    torch.testing.assert_close(mean[0].flip(0),mean[1],rtol=2e-5,atol=2e-5)
    assert ref.sum(1).tolist()==[1,1] and (noise>0).all() and (q.diff(dim=2)>=0).all()
    assert classes.shape[-1]==3 and value.shape==(2,)
    with torch.no_grad():
        model.price.add_(1.)
    raised=model(x,m)[0]
    torch.testing.assert_close(raised[ref],logits[ref])
    torch.testing.assert_close(raised[~ref],logits[~ref]-1.)


def test_real_auxiliary_groups_and_independent_target_fit():
    model=make_model()
    groups=by_shop(corpus_frames(swap=True))
    with np.load(DEFAULT_ASSET,allow_pickle=False) as archive:
        train=set(archive['group'][archive['split']==0].tolist())
        calibration=set(archive['group'][archive['split']==1].tolist())
    assert len(train)==96 and len(calibration)==24 and train.isdisjoint(calibration)
    # A shop with only anchor actions has no alternative-versus-anchor training pair.
    assert set(groups)<=train and set(by_shop(corpus_frames(split='calibration')))<=calibration
    assert sum(map(len,groups.values()))==746
    records=sample_corpus(groups,np.random.default_rng(342),24)
    old=model.posterior[-1].weight.detach().clone()
    loss,n=independent_update(model,torch.optim.Adam(model.parameters(),lr=.001),records,model.spec)
    assert np.isfinite(loss) and n==model.spec['posterior_updates'] and not torch.equal(old,model.posterior[-1].weight)


def test_proposed_real_return_update_preserves_incumbent_until_accepted():
    from copy import deepcopy
    model=make_model();candidate=deepcopy(model);before=deepcopy(model.state_dict())
    records=corpus_frames()[:5]
    elite=dict(frames=[r[0] for r in records],actions=[r[1] for r in records])
    role,steps=propose(candidate,model,model,1,2,elite,[r[0] for r in records],model.spec,np.random.default_rng(4))
    assert role=='return_constrained_proposal' and steps==model.spec['proposal_updates']
    assert all(torch.equal(value,before[name]) for name,value in model.state_dict().items())
    assert any(not torch.equal(value,before[name]) for name,value in candidate.state_dict().items())
