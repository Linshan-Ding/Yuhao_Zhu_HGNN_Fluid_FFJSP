"""Public information, event clocks and train/target isolation for forecast search."""
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from agent.belief_beam import beam_outcomes, outcome_names
from agent.closed_return import fast_paired_counts
from agent.forecast_value import (DEFAULT_ASSET, FORECAST_NAMES, forecast_diagnostics, forecast_draws,
    forecast_frame, forecast_outcomes, forecast_priors, forecast_views, frame_from_outcomes, input_query_rows)
from agent.recourse_scenarios import _Scenarios
from agent.search_value import search_features
from configs.config import Config
from configs.experiment import config, environment_config
from data.generator import Instance
from environment.public import SchedulingEnv
from scripts.build_forecast_corpus import fitting_groups


def shop_config():
    return Config(dict(action_space=dict(exposure='hopeful_first',exposure_threshold=1.5,allow_noop=True),
                       episode=dict(max_decision_steps=1000)))


def root(changed=False):
    proc=np.array([[1.,5.,0.,0.],[0.,0.,3.,1.],[3.,1.,0.,0.],[0.,0.,1.,5.],
                   [1.,0.,0.,0.],[0.,0.,0.,7.]])
    products,releases,due=([0,1,2,0],[0.,0.,.5,2.],[4.,4.,12.,9.])
    if changed:
        products,releases,due=([2,0,2,1],[8.,0.,17.,0.],[19.,4.,31.,4.])
    inst=Instance('test','synthetic',3,2,(2,2),proc,np.array(products),np.array(releases),np.array(due),{'DDT':4.})
    return SchedulingEnv(inst,shop_config()).public_state()


def exact_legal_count(state, worlds, draw, first):
    """Small test-only omniscient enumeration on the formal finite environment."""
    n=worlds.count[draw]
    env=state.fork(worlds.product[draw,:n],state.now+worlds.arrival[draw,:n],state.now+worlds.due[draw,:n])
    env.step(env.candidate_actions()[first])
    def finish(branch):
        assert not branch.truncated
        if branch.done:
            return branch.n_completed-state.completed
        feasible=[]
        for action in branch.candidate_actions():
            child=deepcopy(branch)
            child.step(action)
            feasible.append(finish(child))
        return max(feasible)
    return finish(env)


def test_empty_baseline_is_the_frozen_known_beam_for_all_twenty_fields_and_legal_rows():
    st=root()
    worlds=forecast_draws(st)
    assert worlds.count.shape==(9,) and worlds.count[0]==0 and len(outcome_names)==20
    for width,depth in ((1,1),(4,3),(12,4)):
        out=forecast_outcomes(st,worlds,width=width,depth=depth)
        np.testing.assert_array_equal(out[0],beam_outcomes(st,width=width,depth=depth))
        assert np.all(out[:,:,4]<=out[:,:,5]) and np.all(out[:,:,2]<=out[:,:,3]+1e-10)
    perm=np.array([2,0,3,1])
    other=replace(st,raw_actions=tuple(st.raw_actions[i] for i in perm))
    np.testing.assert_array_equal(forecast_outcomes(other,worlds),forecast_outcomes(st,worlds)[:,perm])


def test_machine_can_be_idle_until_late_arrival_and_unfinished_final_operations_are_credited_once():
    # At the test epoch one of two known jobs is on the fast machine. The
    # formal exposure offers a slow dispatch and a legal wait for that machine.
    proc=np.array([[2.,6.],[2.,5.]])
    inst=Instance('clock','synthetic',2,1,(2,),proc,np.array([0,1]),np.zeros(2),np.array([2.,9.]),{'DDT':3.})
    env=SchedulingEnv(inst,shop_config());env.step(env.candidate_actions()[0])
    st=env.public_state()
    assert st.completed==0 and any(a[0]<0 for a in st.raw_actions)
    worlds=_Scenarios(np.array([0,1,1,1,2]),np.array([[0,0],[0,0],[0,0],[1,0],[1,0]]),
           np.array([[0.,0.],[20.,0.],[20.,0.],[1.,0.],[1.,18.]]),
           np.array([[0.,0.],[22.,0.],[21.,0.],[5.,0.],[5.,20.]]))
    out=forecast_outcomes(st,worlds,width=4,depth=3)
    np.testing.assert_array_equal(out[0,:,4],np.full(len(st.raw_actions),2))
    np.testing.assert_array_equal(out[1,:,4],out[0,:,4]+1)
    np.testing.assert_array_equal(out[2,:,4],out[0,:,4])
    for s in range(len(worlds.count)):
        for i in range(len(st.raw_actions)):
            optimum=exact_legal_count(st,worlds,s,i)
            assert out[s,i,4]<=optimum<=out[s,i,5]
            assert out[s,i,4]>=out[s,i,6]
    invalid=replace(worlds,product=np.full(worlds.product.shape,st.instance.product_count))
    with pytest.raises(ValueError):
        forecast_outcomes(st,invalid)


def test_public_hidden_suffix_and_three_primary_feature_columns():
    st=root();other=root(True)
    assert tuple(st.original_ids)!=tuple(other.original_ids)
    f,stats=forecast_diagnostics(st)
    y=forecast_frame(other)
    np.testing.assert_array_equal(f,y)
    assert f.shape==(len(st.raw_actions),52) and f.dtype==np.float32 and len(FORECAST_NAMES)==52
    draws=forecast_draws(st)
    d2=forecast_draws(other)
    for name in ('arrival','due','count','product'):
        np.testing.assert_array_equal(getattr(draws,name),getattr(d2,name))
    known,r5=forecast_priors(st)
    np.testing.assert_array_equal(r5,search_features(st,{'demand_weight':.6})[:,28])
    b=forecast_outcomes(st,draws)
    assert stats['expanded_children']==int(b[:,:,10].sum()) and stats['synthetic_worlds']==8
    anchor=int(r5.argmax())
    np.testing.assert_array_equal(np.flatnonzero(f[:,51]),[anchor])
    np.testing.assert_array_equal(f[:,35],(b[1:,:,4]-b[1:,anchor,None,4]).mean(0))
    means=f[:,31]
    shift=np.sign(means)*np.maximum(np.abs(means)-f[:,32],0)
    np.testing.assert_allclose(f[:,28],.55*f[:,29]+.45*(f[:,30]+.85*shift),atol=3e-7)
    np.testing.assert_array_equal(frame_from_outcomes(st,r5,known,b),f)
    one=replace(st,raw_actions=(st.raw_actions[0],))
    sx,diag=forecast_diagnostics(one)
    np.testing.assert_array_equal(sx[:,28:],[[0.]*23+[1.]])
    assert diag['expanded_children']==0
    assert forecast_frame(replace(st,raw_actions=())).shape==(0,52)
    with pytest.raises(TypeError):
        forecast_frame(st.fork([],[],[]))


def test_entire_training_asset_rows_have_opposite_half_targets_and_input_only_query_order():
    meta=json.loads(DEFAULT_ASSET.with_suffix('.json').read_text(encoding='utf-8'))
    assert hashlib.sha256(DEFAULT_ASSET.read_bytes()).hexdigest()==meta['asset_sha256']
    g=set(fitting_groups())
    seen=set()
    for current,original in zip(forecast_views(),forecast_views(selection='recorded'),strict=True):
        seen.add(current.group)
        np.testing.assert_array_equal(current.positions,input_query_rows(current.frame))
        assert current.positions[0]==original.positions[0]==current.frame[:,51].argmax()
        lookup={int(row):j for j,row in enumerate(original.positions)}
        take=[lookup[int(row)] for row in current.positions]
        np.testing.assert_array_equal(current.causal,original.causal[take])
        np.testing.assert_array_equal(current.hindsight,original.hindsight[take])
        assert current.causal.shape==(len(current.positions),8)
    assert seen==g and len(g)==288
    data=iter(forecast_views(selection='recorded'))
    for a,b in zip(data,data,strict=True):
        assert a.state_index==b.state_index and a.group==b.group and (a.input_half,b.input_half)==(0,1)
        np.testing.assert_array_equal(a.frame[a.positions,35],b.hindsight.mean(1))
        np.testing.assert_array_equal(b.frame[b.positions,35],a.hindsight.mean(1))


def test_regenerate_archived_fitting_shop_with_exact_public_encoder_and_independent_causal_targets(monkeypatch):
    # The study's shop sampler is shared with the official training portfolios.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    from intervention_learning import training_shop
    views=iter(forecast_views(selection='recorded'))
    left,right=next(views),next(views)
    tag=left.group
    rng=np.random.default_rng(np.random.SeedSequence([91843703,tag,378]))
    inst=training_shop(np.random.default_rng(np.random.SeedSequence([91843703,tag,654])),tag)
    cut=min(rng.choice(np.arange(2,inst.order_count),5,replace=False))
    env=SchedulingEnv(inst,environment_config(config()))
    while not env.done:
        st=env.public_state()
        if len(st.raw_actions)>1 and len(st.status)>=cut:
            break
        row=int(search_features(st,{'demand_weight':.6})[:,28].argmax()) if len(st.raw_actions)>1 else 0
        env.step(env.candidate_actions()[row])
    assert not env.done
    seed=int(rng.integers(1,2**28))
    for view in (left,right):
        x=forecast_frame(st,{'query_seed':seed+2*view.input_half})
        np.testing.assert_array_equal(x,view.frame)
        target=forecast_draws(st,seed+2*(1-view.input_half))
        out=fast_paired_counts(st,view.positions,target,rows=np.arange(1,9))
        np.testing.assert_array_equal(out.margins.T,view.causal)
        clair=forecast_outcomes(st,target)[1:,view.positions,4]
        np.testing.assert_array_equal((clair-clair[:,:1]).T,view.hindsight)
