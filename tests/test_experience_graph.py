import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from agent.experience_graph import ExperienceGraphActor, decision_features, pack
from configs.experiment import config, environment_config
from data.generator import load_instance_csv
from environment.public import SchedulingEnv
from experience_graph_learning import TrainingReturns, TrajectoryGraph, rollout, step
from train_drl_epochs import ANCHOR

SPEC=json.loads((ROOT/"configs/drl_rounds/r14.json").read_text(encoding="utf8"))


def test_action_permutation_and_padding():
    torch.manual_seed(23)
    model=ExperienceGraphActor(SPEC).eval()
    frames=np.random.default_rng(9).normal(size=(4,37)).astype(np.float32)
    order=np.array([2,0,3,1])
    with torch.no_grad():
        model.preferences.weight.normal_()
        model.advantage.weight.normal_()
        a,v=model(*pack([frames]))
        shuffled,u=model(*pack([frames[order],frames[:1]]))
    assert torch.allclose(a[0,order],shuffled[0],atol=3e-6)
    assert torch.allclose(v[0],u[0],atol=1e-6)
    assert torch.all(shuffled[1,1:] < -1e8)


def test_population_reward_fit_and_complete_witness():
    torch.manual_seed(302)
    torch.set_num_threads(1)
    rng=np.random.default_rng(337)
    model=ExperienceGraphActor(SPEC)
    corpus=TrainingReturns()
    before=model.advantage.weight.detach().clone()
    assert step(model,torch.optim.Adam(model.parameters(),lr=.001),corpus.loss(model,rng,30))>0
    assert not torch.equal(before,model.advantage.weight)
    shop=load_instance_csv(ANCHOR)
    cfg=environment_config(config())
    graph=TrajectoryGraph()
    cache={}
    counts=[]
    for _ in range(8):
        row,trace=rollout(model,shop,cfg,graph,cache,rng,1.,.06,"on_policy_ppo")
        assert trace and row["orders"]==24
        counts.append(row["completed"])
    goal,witness,_=graph.solve()
    actual,_=rollout(model,shop,cfg,graph,cache,rng,1.,.06,"witness_replay",witness)
    assert actual["completed"]==goal>=max(counts)
    env=SchedulingEnv(shop,cfg)
    for move in actual["actions"]:
        assert move in env.candidate_actions()
        env.step(move)
    assert env.done and not env.truncated and np.all(env.order_outcome>=0) and goal==env.n_completed


def test_public_features_match_population_before_any_unrevealed_arrival():
    from build_tree_corpus import population_shop
    meta=json.loads((ROOT/"configs/drl_rounds/assets/experience_returns.json").read_text(encoding="utf8"))
    public_shop=population_shop(90265147,0)
    cfg=environment_config(config())
    env=SchedulingEnv(public_shop,cfg)
    while len(env.candidate_actions())==1:
        env.step(env.candidate_actions()[0])
    public=env.public_state()
    frame,_=decision_features(public)
    corpus=TrainingReturns()
    assert meta["shops"][0]["shop"]==0
    assert np.array_equal(frame,corpus.frames[0])
    assert np.allclose(frame[:,28:].mean(0),0,atol=1e-6)
    assert public.instance.order_count<public_shop.order_count
