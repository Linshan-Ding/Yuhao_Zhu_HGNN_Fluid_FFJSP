from copy import deepcopy
import json
import pytest
import torch
from configs.experiment import config,matrix,identity
from data.benchmark import prepare
from agent.training import train,TrainingInterrupted
from result.storage import state_hash
from result.acceptance import seal_job,verify_job
from result.epoch_plotting import episode_curves,summarize_epochs,diagnostic_rows


def setup(tmp_path,method='ppo',epochs=5):
    c=config(True);data=tmp_path/'data';instance=prepare(c,data)['splits']['contested_small'][0]
    c['instance_study'].update(methods=[method],epochs=epochs)
    c['training']['environments']=8
    s=matrix(c,'instance',[instance])[0]
    return s,data,tmp_path/'study'


@pytest.mark.parametrize('method',['full','no_graph','no_scenario','no_demo','hgnn','ppo'])
def test_complete_epochs_across_more_envs_than_target(tmp_path,monkeypatch,method):
    import agent.training as training
    s,data,root=setup(tmp_path,method)
    monkeypatch.setattr(training,'evaluate',lambda *a,**k:pytest.fail('Periodic evaluation must not run'))
    run=root/'runs'/s.name
    result=train(s.config,run,s.seed,s.budget,data)
    assert result['epochs']==5 and result['status']=='complete'
    seal_job(run);verify_job(run,s)
    curves=episode_curves(root,[s]);assert [r['epoch'] for r in curves]==[1,2,3,4,5]
    assert len({r['episode_id'] for r in curves})==5
    assert all(0<=r['eta']<=1 for r in curves)
    assert not list(run.glob('monitor_*.json'))
    assert json.loads((run/'budget.json').read_text())['limit'] is None
    checkpoint=torch.load(run/'checkpoint_last.pt',weights_only=False)
    history=checkpoint['history'];assert history[-1]['epoch']==5 and checkpoint['evaluation_steps']==0
    assert diagnostic_rows(curves,{s.name:history},[s])
    assert len(summarize_epochs(curves,[s]))==5


def test_resume_preserves_episode_curve_and_final_model(tmp_path):
    s,data,root=setup(tmp_path,epochs=11)
    baseline=root/'runs'/s.name;train(s.config,baseline,s.seed,None,data)
    resumed=root/'resumed';calls=[]
    def stop():
        calls.append(1);return len(calls)==4
    with pytest.raises(TrainingInterrupted):train(s.config,resumed,s.seed,None,data,stop_requested=stop)
    partial=torch.load(resumed/'checkpoint_last.pt',weights_only=False)
    assert 0<partial['episodes']<11
    train(s.config,resumed,s.seed,None,data)
    a=torch.load(baseline/'checkpoint_last.pt',weights_only=False);b=torch.load(resumed/'checkpoint_last.pt',weights_only=False)
    assert state_hash(a['model'])==state_hash(b['model'])
    assert a['episode_history']==b['episode_history'] and a['steps']==b['steps']
    assert a['update']==b['update'] and a['epoch']==b['epoch']==11
    seal_job(resumed);verify_job(resumed,s)


def test_truncation_is_failure_and_never_counts_as_epoch(tmp_path,monkeypatch):
    from environment.public import SchedulingEnv
    s,data,root=setup(tmp_path)
    def force_limit(env):
        if not env.done:env.truncated=env.done=True
    monkeypatch.setattr(SchedulingEnv,'_check_limit',force_limit)
    with pytest.raises(RuntimeError,match='truncated'):train(s.config,root,s.seed,None,data)
    assert not (root/'checkpoint_final.pt').exists()
    assert json.loads((root/'epochs.json').read_text())['rows']==[]
    assert list(root.glob('failed_raw_*.json'))


def test_target_changes_identity_and_epoch_seed_alignment(tmp_path):
    s,_,_=setup(tmp_path);d=deepcopy(s.config);d['training']['episode_limit']=6
    assert identity(d)!=identity(s.config)
    from dataclasses import replace
    second=replace(s,name='second',seed=2)
    rows=[dict(run=s.name,epoch=i,eta=.2) for i in range(1,5)]+[dict(run=second.name,epoch=i,eta=.8) for i in range(1,3)]
    summary=summarize_epochs(rows,[s,second]);assert [r['x'] for r in summary]==[1,2]
    assert all(r['n_seeds']==2 and r['mean']==.5 for r in summary)
    with pytest.raises(ValueError,match='Duplicate'):summarize_epochs(rows+[rows[0]],[s,second])
    with pytest.raises(ValueError,match='Missing'):summarize_epochs(rows[1:],[s,second])
