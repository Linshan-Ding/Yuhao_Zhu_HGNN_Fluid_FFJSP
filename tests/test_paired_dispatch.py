import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

from agent._causal_six_population import belief
from agent.experience_graph import pack
from agent.paired_dispatch import PairedDispatchActor, evidence_frame, posterior_worlds
from configs.experiment import config,environment_config
from data.generator import load_instance_csv
from environment.public import SchedulingEnv
from result.paired_methods import check_roster,seeds_for

ROOT = Path(__file__).resolve().parents[1]
PLAN = json.loads((ROOT/"configs/paired_search_comparison.json").read_text(encoding="utf-8"))
CASE = ROOT/"data/instances/fixed2/cases/CS24-R1.3-K1.5-r1.csv"


def decision():
    env = SchedulingEnv(load_instance_csv(CASE),environment_config(config()))
    while len(env.candidate_actions())<2:
        env.step(env.candidate_actions()[0])
    return env.public_state()


def test_public_posterior_depends_only_on_released_orders():
    st = decision()
    cfg = PLAN["actor"]
    worlds = posterior_worlds(st,belief(st),cfg)
    assert worlds.arrival.shape==(16,12)
    assert np.all(np.diff(worlds.arrival,axis=1)>0) and np.all(worlds.due>worlds.arrival)
    assert np.all((worlds.count>=0)&(worlds.count<=12))
    with pytest.raises(TypeError):
        posterior_worlds(load_instance_csv(CASE),belief(st),cfg)
    original = load_instance_csv(CASE)
    clone = deepcopy(original)
    clone.order_product[1:] = (clone.order_product[1:]+1)%original.product_count
    clone.due_dates[1:] += 50
    prefix = [SchedulingEnv(i,environment_config(config())).public_state() for i in (original,clone)]
    first,second = [posterior_worlds(s,belief(s),cfg) for s in prefix]
    for key in ("count","arrival","product","due"):
        np.testing.assert_array_equal(getattr(first,key),getattr(second,key))


def test_ablations_change_the_observation_before_learning():
    st = decision()
    frames = [evidence_frame(st,dict(PLAN["actor"],policy=kind))[0]
              for kind in ("paired_dispatch","mean_return","no_posterior")]
    full,mean,removed = frames
    assert np.isfinite(full).all() and full.shape==(len(st.raw_actions),37)
    assert full[:,36].sum()==1 and np.all(full[:,35]<=full[:,34])
    np.testing.assert_array_equal(full[:,:35],mean[:,:35])
    np.testing.assert_array_equal(mean[:,34],mean[:,35])
    np.testing.assert_array_equal(full[:,:34],removed[:,:34])
    assert not np.any(removed[:,34:36])


def test_clipped_actor_and_critic_receive_gradients_with_ragged_action_sets():
    torch.manual_seed(2)
    rng = np.random.default_rng(23)
    frames = [rng.normal(size=(n,37)).astype(np.float32) for n in (4,2)]
    for f in frames:
        f[:,36] = 0.
        f[0,36] = 1.
    x,mask = pack(frames)
    net = PairedDispatchActor(PLAN["actor"])
    logits,value,atoms = net.outputs(x,mask)
    assert logits.shape==mask.shape and torch.all(logits[~mask]<-1e8)
    loss = -logits.log_softmax(-1)[:,1].mean()+value.square().mean()+atoms[mask].square().mean()
    loss.backward()
    for part in (net.encoder[0],net.preferences,net.value[-1],net.precision[-1],net.advantage):
        assert part.weight.grad is not None and part.weight.grad.abs().sum()>0


def test_registered_roster_preserves_strong_planner_and_matched_training():
    arms = check_roster(PLAN)
    assert len(arms)==15 and sum(len(seeds_for(m,PLAN)) for m in arms)==35
    assert [m["id"] for m in arms if m["policy"]=="native_six"]==["six_arrival"]
    assert len({m["policy"] for m in arms if m["role"] in ("main","ablation")})==3
    assert PLAN["actor"]["epochs"]==PLAN["epochs_per_seed"]==1500
