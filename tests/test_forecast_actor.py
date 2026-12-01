"""Check action equivariance, actual rollout contrasts, learned returns and the trust-region readout."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from agent.forecast_actor import ForecastActorCritic,forecast_batch
from agent.forecast_value import forecast_views
from configs.experiment import config,environment_config
from forecast_episodes import PublicFrames,paired
from forecast_learning import group_views,posterior_update,training_shop
from forecast_projection import fit_constraints


def setup():
    spec=json.loads((ROOT/'configs/drl_rounds/r10.json').read_text())
    torch.manual_seed(123);model=ForecastActorCritic(spec)
    return model,spec


def test_permutation_and_minimum_change_projection_selects_the_requested_public_action():
    model,spec=setup()
    views=list(forecast_views());frames=[v.frame for v in views[:55]]
    f=next(x for x in frames if len(x)>2 and len(np.unique(x,axis=0))==len(x))
    x,m=forecast_batch([f,f[::-1].copy()]);left=model(x,m)
    torch.testing.assert_close(left[0][0].flip(0),left[0][1],rtol=1e-5,atol=5e-5)
    torch.testing.assert_close(left[1][0],left[1][1],rtol=1e-5,atol=1e-5)
    candidate=deepcopy(model);rank=torch.argsort(left[0][0],descending=True)
    action=int(rank[1]);record=fit_constraints(candidate,[(f,action)],[],frames,spec)
    assert record['constraints']==len(f)-1 and record['objective']>0 and record['max_violation']<.001
    assert int(candidate(x,m)[0][0].argmax())==action and int(model(x,m)[0][0].argmax())==int(rank[0])
    assert torch.equal(model.ppo.weight,candidate.ppo.weight)
    assert not torch.equal(model.projection.weight,candidate.projection.weight)


def test_attainable_returns_update_and_paired_episodes_execute_the_common_prefix():
    model,spec=setup();rng=np.random.default_rng(198)
    groups=group_views(forecast_views());spec=dict(spec,posterior_steps=2)
    trained=deepcopy(model);params=[p for mod in (trained.embed,trained.posterior,trained.attention) for p in mod.parameters()]
    loss,updates=posterior_update(trained,torch.optim.AdamW(params,lr=.001),groups,rng,spec,0)
    assert updates==2 and np.isfinite(loss) and not torch.equal(trained.posterior[-1].weight,model.posterior[-1].weight)
    inst=training_shop(rng,0);rows,_,contrast=paired(trained,inst,environment_config(config()),PublicFrames(spec),rng)
    assert contrast is not None and len(rows)==2
    a,b=rows;k=a['paired_step']
    assert a['actions'][:k]==b['actions'][:k] and a['actions'][k]!=b['actions'][k]
    assert all(len(r['actions'])==r['steps'] and r['orders']==inst.order_count for r in rows)
    assert a['paired_delta']==contrast[3]==b['completed']-a['completed']
