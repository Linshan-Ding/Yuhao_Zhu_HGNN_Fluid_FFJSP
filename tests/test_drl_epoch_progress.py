"""A partially written or shorter seed must not add or misalign epoch points."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import plot_drl_epochs as charts


def test_curves_use_each_seeds_committed_episodes_without_padding(tmp_path,monkeypatch):
    runs=[SimpleNamespace(run=tmp_path/f'seed{s}',seed=s) for s in (1,2,3)]
    def write(path,value):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(value),encoding='utf8')
    for e,count in zip(runs,(0,2,4),strict=True):
        for epoch in (2,4):
            write(e.run/'batches'/f'{epoch//2:04}.json',
                  dict(rows=[dict(epoch=i,eta=i/24) for i in (epoch-1,epoch)],update=dict(epoch=epoch)))
        if count:
            write(e.run/'progress.json',dict(epoch=count))
    monkeypatch.setattr(charts,'deep_entries',lambda n:runs)
    observed=[]
    monkeypatch.setattr(charts,'individual_epochs',lambda values,*args,**kwargs:observed.extend(values))
    for name in ('incumbent_curve','final_optimization','intervention_training'):
        monkeypatch.setattr(charts,name,lambda *args:None)
    charts.live_curves(9,tmp_path/'out')
    assert [len(values) for values in observed]==[0,2,4]
    assert observed[1]==[1/24,2/24] and observed[2][-1]==4/24
    record=json.loads((tmp_path/'out/progress.json').read_text(encoding='utf8'))
    assert [list(s['committed_batches']) for s in record['seeds']]==[[],['0001.json'],['0001.json','0002.json']]
    write(runs[1].run/'batches'/'0001.json',dict(rows=[dict(epoch=1,eta=1.),dict(epoch=3,eta=0.)],update=dict(epoch=2)))
    with pytest.raises(ValueError,match='Unaligned committed epochs'):
        charts.live_curves(9,tmp_path/'out')
