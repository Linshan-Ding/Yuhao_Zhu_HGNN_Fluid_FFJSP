"""The dispatch network respects action symmetry and trains on real complete scheduling returns."""
from pathlib import Path
import json

import numpy as np
import pytest
import torch

from agent.dispatch_actor_critic import DispatchActorCritic,action_batch
from agent.recourse_actor_critic import RecourseActorCritic
from agent.frontier_actor import FrontierActorCritic
from agent.search_value import SearchValueActorCritic
from agent.neural_planning import NeuralPlanningActor
from agent.option_iteration import OptionIterationActor
from agent.recourse_features import FEATURE_DIM
from configs.experiment import config,environment_config
from data.generator import Instance
from environment.public import SchedulingEnv
from result.storage import atomic_json,digest,state_hash

ROOT=Path(__file__).resolve().parents[1]


def settings(n):
    return json.loads((ROOT/'configs/drl_rounds'/f'r{n:02}.json').read_text())


@pytest.mark.parametrize('round_num,cls',[(1,DispatchActorCritic),(2,DispatchActorCritic),(3,RecourseActorCritic),(4,FrontierActorCritic),(5,SearchValueActorCritic),(6,NeuralPlanningActor),(7,OptionIterationActor)])
def test_permutations_and_ragged_padding_preserve_policy(round_num,cls):
    torch.manual_seed(7);rng=np.random.default_rng(37)
    net=cls(settings(round_num)).eval()
    x=rng.normal(size=(3,FEATURE_DIM)).astype('float32')
    extra=rng.normal(size=(8,FEATURE_DIM)).astype('float32')
    perm=[2,0,1]
    with torch.no_grad():
        a,v=net(*action_batch([x]))
        b,w=net(*action_batch([x[perm],extra]))
    torch.testing.assert_close(a[0,perm],b[0,:3],rtol=0,atol=2e-5)
    torch.testing.assert_close(v[0],w[0],rtol=0,atol=2e-5)
    assert (b[0,3:] < -1e6).all()
    if issubclass(cls,RecourseActorCritic):
        _,_,q=net.outputs(*action_batch([x]))
        assert torch.all(q[:,:,1:]>=q[:,:,:-1])


def test_sampled_returns_and_ppo_change_parameters(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    from train_drl_epochs import TrainingFeatures,learning_batch,rollout,optimize
    proc=np.array([[3.,2.],[1.,4.]],dtype=np.float32)
    example=Instance('qa','test',2,1,(2,),proc,np.array([0,1,1,0,1,0]),
                     np.array([0.,0.,.1,.5,1.,1.1]),np.array([4.,2.,3.,6.,4.,7.]),{'DDT':4.})
    spec=settings(1);rng=np.random.default_rng(5)
    net=DispatchActorCritic(spec);opt=torch.optim.Adam(net.parameters(),lr=.001)
    env_cfg=environment_config(config(True))
    trajectories,rows=rollout(net,TrainingFeatures(1),example,env_cfg,6,1.,.1,rng)
    for row in rows:
        env=SchedulingEnv(example,env_cfg)
        for action in row['actions']:
            assert action in env.candidate_actions()
            env.step(action)
        assert env.done and not env.truncated and row['completed']==env.n_completed
    before=state_hash(net.state_dict())
    data=learning_batch(trajectories,[r['completed'] for r in rows],spec)
    out=optimize(net,opt,data,None,spec,rng,1.,.1,.2)
    assert out['gradient_norm']>0 and before!=state_hash(net.state_dict())


def test_paired_imaginations_use_common_visible_prefix_and_realized_rewards(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    from fit_recourse_epochs import Frames,paired_targets
    from agent.recourse_features import encode_public
    spec=settings(3);spec['encoder']='paired';net=RecourseActorCritic(spec).eval()
    proc=np.array([[3.,1.],[1.,4.]],dtype=np.float32)
    def state(suffix):
        products=np.array([0,1,*suffix])
        arrivals=np.r_[0.,0.,np.arange(len(suffix))+20.]
        inst=Instance('hidden','test',2,1,(2,),proc,products,arrivals,arrivals+6.,{'DDT':4.})
        return SchedulingEnv(inst,environment_config(config(True))).public_state()
    def simulate(s):
        f=Frames(spec)
        f.states['one']=(s,encode_public(s,1))
        targets,steps=paired_targets(net,f,np.random.default_rng(13),spec)
        return [tuple(r[1:]) for r in targets],steps
    first=simulate(state([0,1]));second=simulate(state([1,1,0,1]))
    assert first==second and first[1]>=6 and len(first[0])==1


def test_deployment_round_trip_and_tamper_detection(tmp_path):
    from agent.deployment import build_policy,load_deployed
    spec=settings(4)
    model=build_policy(spec)
    tensors=model.state_dict()
    path=tmp_path/'seed1.npz'
    np.savez_compressed(path,**{k:v.numpy() for k,v in tensors.items()})
    atomic_json(tmp_path/'manifest.json',dict(format=1,spec=spec,weights={'1':dict(
                sha256=digest(path),network_sha256=state_hash(tensors))}))
    recovered=load_deployed(1,tmp_path)
    assert not recovered.training and state_hash(recovered.state_dict())==state_hash(tensors)
    with path.open('ab') as f:
        f.write(b'changed')
    with pytest.raises(ValueError,match='Weights file changed'):
        load_deployed(1,tmp_path)


def test_bootstrap_members_learn_from_real_episode_and_paired_returns(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    from fit_search_epochs import bootstrap_fit
    rng=np.random.default_rng(814)
    spec=settings(5);net=SearchValueActorCritic(spec)
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    example=rng.normal(size=(3,FEATURE_DIM)).astype(np.float32)
    frames=[example for _ in range(9)]
    batch=(frames,torch.tensor([0,1,2]*3),None,None,torch.tensor([2.,1.,0.]*3))
    before=[state_hash(head.state_dict()) for head in net.estimators]
    info=bootstrap_fit(net,opt,batch,[[None]*3]*3,[(example,0,2,1.,1.)],spec,rng)
    after=[state_hash(head.state_dict()) for head in net.estimators]
    assert all(a!=b for a,b in zip(before,after))
    assert info['bootstrap_steps']==2 and info['bootstrap_loss']>0 and info['head_disagreement']>0


def test_predictive_demand_uses_only_visible_orders_and_preserves_candidate_alignment():
    from dataclasses import replace
    from agent.predictive_demand import demand_draws,marginal_demand_value
    from agent.recourse_features import public_catalog
    spec=environment_config(config(True))
    proc=np.array([[3.,2.],[1.,4.]])
    def initial(suffix):
        prods=np.r_[0,1,suffix].astype(int);arr=np.r_[0.,0.,20.+np.arange(len(suffix))]
        return SchedulingEnv(Instance('arbitrary','qa',2,1,(2,),proc,prods,arr,arr+7.,{'DDT':4.}),spec).public_state()
    first,second=initial([0]),initial([1,1,1])
    a,err=marginal_demand_value(first);b,err2=marginal_demand_value(second)
    np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(err,err2)
    rev=replace(first,raw_actions=first.raw_actions[::-1])
    x,y=marginal_demand_value(rev)
    np.testing.assert_allclose(a,x[::-1],atol=1e-10);np.testing.assert_allclose(err,y[::-1],atol=1e-10)
    draws=demand_draws(first,public_catalog(first))
    assert draws.count.shape==(33,) and draws.count[0]==0 and draws.count.max()<=6
    assert np.all(draws.arrival[1:,1:]>=draws.arrival[1:,:-1]) and np.all(draws.due>=draws.arrival)


def test_replayed_prefix_excluded_from_ppo_and_all_orders_resolved(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    from train_neural_planning import PlanningFrames,real_episodes
    proc=np.array([[3.,1.],[1.,4.]])
    products=np.array([0,1,1,0,1,0]);arrivals=np.array([0.,0.,.3,.5,1.,1.1])
    case=Instance('replay','qa',2,1,(2,),proc,products,arrivals,arrivals+5.,{'DDT':4.})
    cfg=environment_config(config(True));spec=settings(6)
    model=NeuralPlanningActor(spec);frames=PlanningFrames(model);rng=np.random.default_rng(9)
    _,rows,_=real_episodes(model,frames,case,cfg,3,1.,.1,rng,[],spec)
    tr,rows,_=real_episodes(model,frames,case,cfg,3,1.,.1,rng,[dict(raw=rows[0]['actions'])],spec)
    assert all(r['replayed_steps']>0 for r in rows)
    assert all(len(t)==r['sampled_decisions']<r['decisions'] for t,r in zip(tr,rows))
    for r in rows:
        env=SchedulingEnv(case,cfg)
        for a in r['actions']:
            assert a in env.candidate_actions()
            env.step(a)
        assert env.done and not env.truncated and env.n_completed==r['completed'] and np.all(env.order_outcome>=0)


def test_lower_greedy_return_cannot_replace_incumbent_or_spend_model_steps(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    from train_option_iteration import TrainingPortfolio
    p=TrainingPortfolio.__new__(TrainingPortfolio)
    p.cases=[None]*6;p.reference=[.6]*6;p.spec=settings(7)
    baseline=dict(anchor=19,model=[.65]*6,utility=.0575)
    ok,ret,steps,episodes,reason=p.compare(None,None,baseline,18,5,1,np.random.default_rng(42))
    assert (ok,ret,steps,episodes,reason)==(False,baseline,0,0,'fixed_decrease')
