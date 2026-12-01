"""A paired dispatch change recovers its exact terminal order contribution."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from attribute_drl_dispatch import attribute_case
from configs.experiment import config,environment_config
from data.generator import Instance
from environment.interfaces import Dispatch,Wait
from run_redesign_pilot import episode


class ByDuration:
    def __init__(self,short):
        self.short=short

    def act_public(self,state):
        actions=[a for a in state.raw_actions if a[0]>=0]
        if not actions:
            return Wait()
        choose=min if self.short else max
        _,machine,order=choose(actions,key=lambda a:state.instance.proc_times[a[0],a[1]])
        return Dispatch(int(state.original_ids[order]),int(machine))


def test_one_change_can_gain_one_order_and_identical_policies_change_nothing():
    inst=Instance('paired','test',2,1,(1,),np.array([[4.],[1.]]),np.array([0,1]),
                  np.array([0.,0.]),np.array([5.,1.]),{'DDT':2.5})
    cfg=environment_config(config());short=ByDuration(True);long=ByDuration(False)
    def record(policy):
        values,_=episode(policy,'design',inst,cfg)
        return dict(case='paired',cell=0,**values)
    good,bad=record(short),record(long)
    assert good['completed']==2 and bad['completed']==1
    up=attribute_case(inst,cfg,short,long,good,bad)
    assert [row['gain'] for row in up['changes']]==[1]
    assert up['gain']==1 and up['changes'][0]['visible_orders']==2
    assert [r['gain'] for r in attribute_case(inst,cfg,long,short,bad,good)['changes']]==[-1]
    assert attribute_case(inst,cfg,short,short,good,good)['changes']==[]
    with pytest.raises(ValueError,match='terminal difference'):
        attribute_case(inst,cfg,short,long,dict(good,trace_sha='changed'),bad)


def test_committed_trajectory_credit_balances_each_order_and_rejects_a_partial_epoch():
    from agent.query_dispatch import ADVISER
    from agent.tree_dispatch import TOTAL
    from dispatch_return_credit import ReferenceContinuation
    from environment.public import SchedulingEnv

    class LongFirstMenus:
        def get(self, state):
            action = ByDuration(False).act_public(state)
            index = next(i for i, (_, m, o) in enumerate(state.raw_actions)
                         if m == action.machine and int(state.original_ids[o]) == action.order)
            frame = np.zeros((len(state.raw_actions), TOTAL), np.float32)
            frame[index, ADVISER] = 1.
            return None, frame

    shop = Instance('credit','test',2,1,(1,),np.array([[4.],[1.]]),np.array([0,1]),
                    np.zeros(2),np.array([5.,1.]),{'DDT':2.5})
    cfg = environment_config(config())
    reference = ReferenceContinuation(shop, cfg, LongFirstMenus())

    def actions(short):
        env = SchedulingEnv(shop, cfg)
        trace = []
        while not env.done:
            action = ByDuration(short).act_public(env.public_state())
            selected = next(a for a in env.candidate_actions() if a[1:] == (action.machine, action.order))
            trace.append(selected)
            env.step(action)
        return trace

    improved = actions(True)
    for _ in range(2):
        receipt = reference.trace(improved)
        assert receipt.reference_completed == 1 and receipt.completed == 2
        assert sum(receipt.gains) == 1 and len(receipt.gains) == len(improved)
        assert [(r['arrived_gain'], r['future_gain'], r['gained_orders'], r['lost_orders'])
                for r in receipt.decisions] == [(1, 0, [1], [])]
    assert reference.trace(actions(False)).decisions == []
    with pytest.raises(ValueError):
        reference.trace(improved[:-1])
    with pytest.raises(ValueError):
        reference.trace([*improved,improved[-1]])
