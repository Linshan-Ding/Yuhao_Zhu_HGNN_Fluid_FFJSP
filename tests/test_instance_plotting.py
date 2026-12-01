"""Asynchronous evaluations must never create changing-seed mean curves."""
from copy import deepcopy
import json
from types import SimpleNamespace
import numpy as np
import pytest
from result.instance_plotting import aligned_curves, aligned_diagnostics


def example():
    specs = [SimpleNamespace(name=f'{m}_{s}',method=m,instance='case',seed=s,budget=200,epochs=None)
             for m in ('full','ppo') for s in (1,2)]
    rows = []
    for spec in specs:
        # Each seed has a different intermediate evaluation; both endpoints are shared.
        for epoch,(step,eta) in enumerate(((100,.2*spec.seed),(120+10*spec.seed,.99),(200,.4*spec.seed)),1):
            rows.append(dict(run=spec.name,method=spec.method,instance_id='case',seed=spec.seed,
                             steps=step,epoch=epoch,greedy_eta=eta,best_episode_eta=eta))
    return specs, rows


def test_asynchronous_seed_points_do_not_enter_means():
    specs,rows=example()
    result=aligned_curves(rows,specs)
    assert {r['x'] for r in result}=={100,200}
    assert {r['n_seeds'] for r in result}=={2}
    full=[r for r in result if r['method']=='full' and r['metric']=='greedy_eta']
    assert [r['mean'] for r in full]==pytest.approx([.3,.6])
    assert [r['seed_sd'] for r in full]==pytest.approx([np.sqrt(.02),np.sqrt(.08)])
    # A checkpoint seen by both full seeds but by no PPO seed is not a fair shared x-coordinate.
    for spec in specs[:2]:
        rows.append(dict(rows[0],run=spec.name,seed=spec.seed,steps=150,epoch=4))
    assert {r['x'] for r in aligned_curves(rows,specs)}=={100,200}


@pytest.mark.parametrize('problem',['duplicate','missing','nonfinite'])
def test_bad_seed_records_are_rejected(problem):
    specs,rows=example()
    if problem=='duplicate':rows.append(deepcopy(rows[0]))
    elif problem=='missing':rows=[r for r in rows if r['run']!=specs[0].name]
    else:rows[0]['greedy_eta']=float('nan')
    with pytest.raises(ValueError):aligned_curves(rows,specs)


def test_absent_best_episode_does_not_reduce_seed_count():
    specs,rows=example();rows[0]['best_episode_eta']=''
    result=aligned_curves(rows,specs)
    assert not any(r['method']=='full' and r['metric']=='best_episode_eta' and r['x']==100 for r in result)
    assert next(r for r in result if r['method']=='full' and r['metric']=='greedy_eta' and r['x']==100)['n_seeds']==2


def test_epoch_diagnostics_exclude_unmatched_tail_and_accumulate_updates():
    specs,_=example();specs=specs[:2]
    histories={specs[0].name:[dict(epoch=1,value_loss=2.,preference_steps=2),dict(epoch=2,value_loss=4.,preference_steps=3),dict(epoch=3,value_loss=100.,preference_steps=10)],
               specs[1].name:[dict(epoch=1,value_loss=4.,preference_steps=4),dict(epoch=2,value_loss=6.,preference_steps=1)]}
    rows=aligned_diagnostics(histories,specs)
    assert {r['x'] for r in rows}=={1,2}
    assert [r['mean'] for r in rows if r['metric']=='value_loss']==[3.,5.]
    assert [r['mean'] for r in rows if r['metric']=='accepted_preference_steps']==[3.,5.]
    assert {r['n_seeds'] for r in rows}=={2}
    assert not any(r['metric']=='entropy' for r in rows)


def test_export_reseals_assets_without_changing_inputs_or_training_identity(tmp_path,monkeypatch):
    from result.instance import export
    from result.storage import atomic_json,write_csv,digest
    from result.provenance import source_hash
    from result.acceptance import verify_assets
    specs,curves=example();root=tmp_path/'study';data=tmp_path/'data'
    from result import epoch_plotting
    episodes=[dict(run=s.name,method=s.method,instance_id='case',seed=s.seed,epoch=i,eta=.4,real_steps=i*10)
              for s in specs for i in range(1,4)]
    monkeypatch.setattr(epoch_plotting,'episode_curves',lambda *a:episodes)
    root.mkdir();atomic_json(data/'manifest.json',{})
    write_csv(root/'instance_curves.csv',curves)
    write_csv(root/'instance_final.csv',[dict(variant=s.method,run=s.name,instance_id='case',seed=s.seed,
        final_greedy_eta=.4*s.seed) for s in specs]+[dict(variant='FCFS',run='FCFS',instance_id='case',seed=0,final_greedy_eta=.2)])
    write_csv(root/'instance_per_instance.csv',[dict(variant=m,instance_id='case',eta=.6,seed_sd=.2) for m in ('full','ppo')])
    write_csv(root/'instance_summary.csv',[dict(variant=m,metric='final_greedy_eta',eta=.6,ci_low=.4,ci_high=.8) for m in ('full','ppo')])
    write_csv(root/'exact.csv',[dict(instance_id='case',status='OPTIMAL',eta=1.,upper=1.)])
    for spec in specs:
        run=root/'runs'/spec.name;run.mkdir(parents=True)
        history=[dict(epoch=i,real_steps=i*10,value_loss=.1/i,entropy=.5/i,kl=.001,preference_steps=1) for i in (1,2,3)]
        (run/'log.jsonl').write_text('\n'.join(json.dumps(r) for r in history),encoding='utf-8')
        atomic_json(run/'completion_manifest.json',dict(files={'log.jsonl':digest(run/'log.jsonl')}))
        atomic_json(run/'budget.json',dict(committed=200))
    inputs={p.name:digest(p) for p in root.glob('*.csv')}
    atomic_json(root/'statistics_manifest.json',dict(inputs=inputs,outputs={}))
    atomic_json(root/'paper_assets/manifest.json',dict(assets={}))
    original=dict(purpose='instance',study='instance',source=source_hash(),training=800,
                  assets=digest(root/'paper_assets/manifest.json'),completed_at='2026-01-01T00:00:00+00:00')
    atomic_json(root/'complete.json',original)
    atomic_json(root/'freeze.json',dict(training_source=source_hash()))
    c=dict(purpose='instance',instance_study=dict(methods=['full','ppo']))
    export(root,data,c,specs)
    verify_assets(root/'paper_assets')
    after=json.loads((root/'complete.json').read_text())
    assert after['assets']==digest(root/'paper_assets/manifest.json')!=original['assets']
    assert {k:after[k] for k in ('source','training','completed_at')}=={k:original[k] for k in ('source','training','completed_at')}
    assert {p:digest(root/p) for p in inputs}==inputs
    for name in ('instance_convergence_epoch','instance_epoch_diagnostics','instance_epoch_seeds'):
        assert all((root/'paper_assets'/f'{name}.{ext}').is_file() for ext in ('png','svg','pdf'))
    assert not (root/'paper_assets/instance_convergence.png').exists()
    # Do not replace a valid completed asset set if a training diagnostic log has been edited.
    previous=digest(root/'paper_assets/manifest.json')
    path=root/'runs'/specs[0].name/'log.jsonl';path.write_text(path.read_text()+'\n')
    with pytest.raises(ValueError,match='Training log changed'):export(root,data,c,specs)
    assert digest(root/'paper_assets/manifest.json')==previous
