"""Different case names or seed labels cannot silently count as a paired comparison."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from verify_drl_release import verified_panel_scores,verify_replay_totals


def test_completed_negative_panel_uses_its_archived_evaluator_and_checks_actual_cases(monkeypatch,tmp_path):
    from drl_evaluation_snapshot import save_snapshot
    import publish_drl_epochs as publication
    from result.storage import atomic_json, digest

    study=tmp_path/'runs'; docs=tmp_path/'report'; history=docs/'evidence/previous_confirmations/205'
    history.mkdir(parents=True); panel=study/'panels/205';panel.mkdir(parents=True)
    reports=study/'reports/205';reports.mkdir(parents=True)
    protocol=docs/'protocol.md'; protocol.write_text('Fixed formal epochs',encoding='utf8')
    mechanism=docs/'mechanism-check.md';mechanism.write_text('Compare the trained actor',encoding='utf8')
    evaluator=tmp_path/'scorer.py';evaluator.write_text('def score(): return 19\n',encoding='utf8')
    chosen=dict(round=12,panel=205,finals=['s1','s2','s3'],protocol=digest(protocol),mechanism_protocol=digest(mechanism),
                evaluation_sources={'scorer.py':digest(evaluator)})
    frozen=study/'selections/205.json';atomic_json(frozen,chosen);atomic_json(history/'selection.json',chosen)
    save_snapshot(tmp_path,history/'evaluation_source.zip',chosen['evaluation_sources'])
    evaluator.write_text('def score(): return 16\n',encoding='utf8')
    cases=[]
    for i in range(54):
        f=panel/f'case{i}.csv'; f.write_text(f'orders,{i+1}\n',encoding='utf8')
        cases.append(dict(case=str(i),file=f.name,sha=digest(f)))
    atomic_json(panel/'manifest.json',cases);atomic_json(history/'confirmation_cases.json',cases)
    files={}
    for name in ('confirmation_seed_effects.csv','panel_205_effects.csv','panel_205_scores.csv','panel_205_cells.csv'):
        path=history/name;path.write_text('result\n0\n',encoding='utf8');files[name]=digest(path)
    verdict=dict(panel=205,round=12,passed=False,selection=digest(frozen),files=files)
    atomic_json(history/'verdict.json',verdict);atomic_json(reports/'verdict.json',verdict)
    monkeypatch.setattr(publication,'STUDY',study);monkeypatch.setattr(publication,'PROTOCOL',protocol)
    monkeypatch.setattr(publication,'deep_entries',lambda n:chosen['finals']);monkeypatch.setattr(publication,'artifact',lambda e:e)
    assert publication.verified_negative_archive(205)==chosen
    (panel/'case53.csv').write_text('orders,0\n',encoding='utf8')
    with pytest.raises(ValueError,match='instances'):
        publication.verified_negative_archive(205)


def test_evaluator_archive_verifies_program_bytes_against_the_selection(tmp_path):
    import json
    from zipfile import ZipFile
    from drl_evaluation_snapshot import INDEX, save_snapshot, verify_snapshot
    from result.storage import digest

    code = tmp_path/'evaluate.py'
    code.write_bytes(b'def selected():\r\n    return 19\r\n')
    chosen = {code.name: digest(code)}
    snapshot = tmp_path/'checked.zip'
    save_snapshot(tmp_path, snapshot, chosen)
    code.write_text('def selected():\n    return 1\n', encoding='utf-8')
    verify_snapshot(snapshot, chosen)
    with pytest.raises(ValueError):
        save_snapshot(tmp_path, tmp_path/'changed.zip', chosen)
    assert not (tmp_path/'changed.zip').exists()
    with ZipFile(snapshot, 'w') as archive:
        archive.writestr(INDEX, json.dumps(chosen))
        archive.writestr(code.name, code.read_bytes())
    with pytest.raises(ValueError):
        verify_snapshot(snapshot, chosen)


def test_published_epoch_points_require_finite_returns_and_real_actions(monkeypatch,tmp_path):
    import verify_drl_release as release
    epochs=[dict(round=1,seed=s,epoch=i,completed=15,orders=24,eta=15/24,steps=67)
            for s in (1,2,3) for i in range(1,1501)]
    jobs=[dict(round=1,seed=s,real_steps=67*1500) for s in (1,2,3)]
    monkeypatch.setattr(release,'read_csv',lambda path:epochs if path.name=='epochs.csv' else jobs)
    assert release.verify_training_curves(tmp_path,[1])==4500
    epochs[0]['eta']=float('nan')
    with pytest.raises(ValueError,match='training return'):
        release.verify_training_curves(tmp_path,[1])
    epochs[0]['eta']=15/24
    epochs[0]['steps']=0;epochs[1]['steps']=134
    with pytest.raises(ValueError,match='training return'):
        release.verify_training_curves(tmp_path,[1])


def test_frozen_case_and_seed_identities_are_enforced_for_every_policy():
    groups={('deep','r09'),('prior_only','r09')}
    manifest=[dict(case='a',cell=0,orders=8),dict(case='fixed',cell=-1,orders=8)]
    rows=[dict(family=family,method='r09',seed=seed,completed=seed,eta=seed/8,**case)
          for family,_ in groups for seed in ((1,2,3) if family=='deep' else (1,)) for case in manifest]
    means,anchors=verified_panel_scores(rows,manifest,groups)
    assert means==anchors=={('deep','r09'):.25,('prior_only','r09'):.125}
    for replacement in (dict(case='other'),dict(cell=5),dict(seed=10),dict(eta=float('nan'))):
        with pytest.raises(ValueError):
            verified_panel_scores([*rows[:-1],{**rows[-1],**replacement}],manifest,groups)
    with pytest.raises(ValueError):
        verified_panel_scores([r for r in rows if r['family']=='deep'],manifest,groups)


def test_within_cell_interval_requires_replicate_cases(monkeypatch):
    import report_drl_epochs as report
    for repetitions in (1,3):
        cases=[({'cell':cell},None) for cell in range(18) for _ in range(repetitions)]
        monkeypatch.setattr(report,'cases',lambda panel:cases)
        baseline=np.full(len(cases),.5)
        proposed=baseline+np.tile(np.linspace(.02,.18,repetitions),18)
        result=report.stats(1 if repetitions==1 else 203,
                            {('deep','r09'):[proposed]*3,('rule','spt'):[baseline]},9)
        rule=next(r for r in result if r['family']=='rule')
        if repetitions==1:
            assert rule['lo'] is None and rule['hi'] is None
        else:
            assert rule['lo']<rule['lead']<rule['hi']


def test_physical_replay_ledger_detects_duplicate_seeds_wrong_hashes_and_totals():
    jobs=[dict(round=1,seed=s,manifest_sha=f'seal{s}',real_steps=100000+s) for s in (1,2,3)]
    rows=[dict(identity=dict(round=1,seed=j['seed'],case='cs24',completion=j['manifest_sha']),
               episodes=1500,orders_resolved=36000,steps=j['real_steps'],on_time_orders=25000) for j in jobs]
    totals=dict(episodes=4500,orders_resolved=108000,steps=300006,on_time_orders=75000)
    proof=dict(through_round=1,jobs=3,case_sha256='cs24',receipts=rows,totals=totals)
    assert verify_replay_totals(proof,jobs,'cs24')==totals
    for changed in (dict(receipts=[rows[0],rows[1],rows[1]]),dict(receipts=rows[:-1]),
                    dict(receipts=[*rows[:2],dict(rows[2],identity=dict(rows[2]['identity'],completion='other'))]),
                    dict(totals=dict(totals,on_time_orders=74000))):
        with pytest.raises(ValueError):verify_replay_totals(dict(proof,**changed),jobs,'cs24')
    for published in ([*jobs,dict(jobs[0],round=2)],[*jobs,jobs[0]]):
        with pytest.raises(ValueError):verify_replay_totals(proof,published,'cs24')
