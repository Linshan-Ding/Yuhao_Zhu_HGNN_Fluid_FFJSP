"""Round-nine public isolation, event replay, feature semantics and asset split."""
from dataclasses import replace

import numpy as np
import torch

from agent.belief_beam import beam_outcomes
from agent.closed_return import closed_futures,fast_paired_counts
from agent.intervention_frame import (DEFAULT_ASSET,coherent_reference,corpus_frames,frame_from_margins,
                                      intervention_diagnostics,intervention_frame,query_rows)
from agent.neural_continuation import native_logits
from agent.option_search import fixed_option_parameters
from agent.search_value import search_features
from configs.config import Config
from data.generator import Instance
from environment.interfaces import Dispatch,Wait
from environment.public import SchedulingEnv


def public(hidden=False):
    proc=np.array([[1.,5.,0.,0.],[0.,0.,3.,1.],[3.,1.,0.,0.],[0.,0.,1.,5.],
                   [1.,0.,0.,0.],[0.,0.,0.,7.]])
    p,a,d=([0,1,2,0],[0.,0.,.5,2.],[4.,4.,12.,9.])
    if hidden:
        p,a,d=([2,0,2,1],[8.,0.,17.,0.],[19.,4.,31.,4.])
    i=Instance('generated','test',3,2,(2,2),proc,np.array(p),np.array(a),np.array(d),{'DDT':4.})
    c=Config(dict(action_space=dict(exposure='hopeful_first',exposure_threshold=1.5,allow_noop=True),
                  episode=dict(max_decision_steps=1000)))
    return SchedulingEnv(i,c).public_state()


def official_trace(root,row,worlds,s):
    n=worlds.count[s]
    env=root.fork(worlds.product[s,:n],root.now+worlds.arrival[s,:n],root.now+worlds.due[s,:n])
    t,m,o=root.raw_actions[row]
    trace=[(root.now,o,m)]
    env.step(Wait() if t<0 else Dispatch(o,m))
    while not env.done:
        p=env.public_state()
        raw=p.raw_actions
        conflict=any(a[0]<0 for a in raw) or len({a[1] for a in raw})<len(raw) or len({a[2] for a in raw})<len(raw)
        selected=0
        if len(raw)>1 and conflict:
            values=beam_outcomes(p,width=4,depth=3)[:,0]
            selected=int(np.asarray(values-values.mean(),dtype=np.float32).argmax())
        t,m,o=raw[selected]
        orig=-1 if t<0 else int(p.original_ids[o])
        trace.append((p.now,orig,m))
        env.step(Wait() if t<0 else Dispatch(orig,m))
    assert not env.truncated
    return env.n_completed-root.completed,np.asarray(trace)


def test_independent_sampled_futures_are_public_and_terminal_replay_matches_formal_environment():
    st,other=public(),public(True)
    assert tuple(st.original_ids)!=tuple(other.original_ids)
    worlds=closed_futures(st,914381)
    same=closed_futures(other,914381)
    for name in ('count','product','arrival','due'):
        np.testing.assert_array_equal(getattr(worlds,name),getattr(same,name))
    assert len(worlds.count)==8 and not np.array_equal(worlds.arrival,closed_futures(st,914382).arrival)
    choices=np.arange(len(st.raw_actions))
    out=fast_paired_counts(st,choices,worlds)
    for s in range(8):
        for a in choices:
            count,trace=official_trace(st,a,worlds,s)
            assert count==out.counts[s,a]
            if s<2:
                audited=fast_paired_counts(st,choices,worlds,rows=[s],audit=(0,a))
                np.testing.assert_array_equal(audited.trace,trace)
    np.testing.assert_array_equal(out.margins,out.counts-out.counts[:,:1])
    np.testing.assert_array_equal(out.counts,fast_paired_counts(other,choices,same).counts)
    assert out.work['total_model_steps']==out.work['simulator_steps']+out.work['beam_model_steps']
    assert out.work['logical_steps']==out.work['simulator_steps']+out.work['saved_simulator_steps']
    assert out.work['beam_model_steps']==out.work['beam_model_dispatches']+out.work['beam_model_waits']>0


def test_live_and_offline_frames_reconstruct_all_columns_and_preserve_the_r5_base():
    st=public();base=search_features(st,{'demand_weight':.6});before=base.copy()
    spec=dict(closed_gap=None,closed_seed=871302)
    x,info=intervention_diagnostics(st,spec,base)
    np.testing.assert_array_equal(base,before)
    np.testing.assert_array_equal(x[:,:29],before[:,:29])
    np.testing.assert_array_equal(x,intervention_frame(public(True),spec))
    local=native_logits(st,fixed_option_parameters())
    rows=query_rows(st.raw_actions,base[:,28],local,None)
    out=fast_paired_counts(st,rows,closed_futures(st,871302))
    np.testing.assert_array_equal(x,frame_from_margins(base,local,rows,out.margins))
    anchor=rows[0]
    assert info['anchor']==anchor and info['queried_rows']==rows.tolist() and np.sum(x[:,30]==2)==1
    np.testing.assert_array_equal(x[:,29],base[:,28]-base[anchor,28])
    np.testing.assert_allclose(x[:,37],local-local[anchor])
    means=out.margins.reshape(2,4,-1).mean(axis=1)
    np.testing.assert_array_equal(x[rows,31:33],means.T)
    np.testing.assert_array_equal(x[rows,33],out.margins.mean(axis=0))
    np.testing.assert_allclose(x[rows,34],means.std(axis=0,ddof=1)/np.sqrt(2))
    np.testing.assert_array_equal(x[rows,35],(out.margins>0).mean(axis=0))
    np.testing.assert_array_equal(x[rows,36],(out.margins<0).mean(axis=0))
    np.testing.assert_array_equal(x[rows,38:40],np.column_stack((means.min(axis=0),means.max(axis=0))))
    singleton=replace(st,raw_actions=(st.raw_actions[0],))
    sole,d=intervention_diagnostics(singleton,{})
    assert sole.shape==(1,40) and sole[0,30]==2 and coherent_reference(sole)[0]==0
    assert d['work']['logical_steps']==0 and d['rollout_scenarios']==0


def test_gap_reference_masks_ties_and_permutation_for_torch_and_numpy():
    raw=((0,0,0),(0,1,0),(2,0,1),(2,2,1))
    scores=np.array([2.,.75,.3,.2]); local=np.array([0.,1.,2.,3.])
    assert query_rows(raw,scores,local,1.).tolist()==[0]
    x=np.zeros((4,40),dtype=np.float32)
    x[:,29]=[0.,0.,-.3,-.8];x[:,30]=[0.,2.,1.,1.]
    x[:,31]=[0.,0.,.25,0.];x[:,32]=[0.,0.,.5,.75];x[:,33]=[0.,0.,.375,.375]
    full=coherent_reference(x)
    assert full[0]<full[1]==0 and full[2]==.375 and full[3]==x[3,29]
    permutation=np.array([3,0,2,1]);m=np.array([True,False,True,True])
    np.testing.assert_array_equal(coherent_reference(x[permutation]),full[permutation])
    np.testing.assert_array_equal(coherent_reference(torch.from_numpy(x),torch.from_numpy(m)).numpy(),coherent_reference(x,m))
    x[2,31]=0.
    assert coherent_reference(x).argmax()==1 and permutation[coherent_reference(x[permutation]).argmax()]==1


def test_portable_asset_is_group_disjoint_and_targets_come_from_the_opposite_half():
    a=corpus_frames(split='train');b=corpus_frames(split='train',swap=True);c=corpus_frames(split='calibration')
    assert len(b)==2*len(a)>0 and len(c)>0 and {v[-1] for v in a}.isdisjoint({v[-1] for v in c})
    with np.load(DEFAULT_ASSET,allow_pickle=False) as data:
        f=data['x'];t=data['target_draws'];mask=data['target_mask']
        assert len(np.unique(data['group'][data['split']==0]))==96
        assert len(np.unique(data['group'][data['split']==1]))==24
        np.testing.assert_array_equal(f[0,:,:31],f[1,:,:31])
        np.testing.assert_array_equal(f[0,:,37],f[1,:,37])
        np.testing.assert_array_equal(f[0,:,30]!=0,mask)
        for orientation in range(2):
            opposite=t[1-orientation]
            np.testing.assert_array_equal(f[orientation,mask,31],opposite[mask,:4].mean(axis=1))
            np.testing.assert_array_equal(f[orientation,mask,32],opposite[mask,4:].mean(axis=1))
            np.testing.assert_array_equal(f[orientation,mask,35],(opposite[mask]>0).mean(axis=1))
    assert all(frame[alt,30]==1 and frame[anchor,30]==2 and 0<=p<=1 for frame,alt,anchor,_,p,_ in b+c)
