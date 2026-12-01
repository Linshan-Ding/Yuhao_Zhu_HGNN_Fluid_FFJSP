"""Freeze a selected policy, dispatch paired evaluations, and verify the confirmation result."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
from pathlib import Path
import subprocess
import sys
import time

from _bootstrap import ROOT
from evaluate_drl_epochs import DETERMINISTIC_VIEWS,cases,mechanism_views
from report_drl_epochs import report,select
from result.storage import atomic_json
from train_drl_epochs import STUDY,read,round_path


def confirm(number,panel,jobs):
    selection=select(number,panel)
    cases(panel)
    architecture=read(round_path(number)/'freeze.json')['spec']['architecture']
    runs=[]
    # Each process works on a disjoint group of immutable weights.
    for seed in (1,2,3):
        for family in ('fixed','stream'):
            runs.append((f'controls_{family}_{seed}',['controls','--panel',panel,'--seed',seed,'--control-family',family]))
    runs.append(('rules_and_planners',['controls','--panel',panel,'--seed',0]))
    groups=['deep',*mechanism_views(architecture)]
    for group in groups:
        for p in (1,panel):
            seeds=(1,) if group in DETERMINISTIC_VIEWS else (1,2,3)
            for seed in seeds:
                runs.append((f'{group}_{p}_{seed}',[group,'--panel',p,'--round',number,'--seed',seed]))
    folder=STUDY/'confirmation_runs'/str(panel);folder.mkdir(parents=True,exist_ok=True)
    def evaluate(task):
        name,args=task
        cmd=[sys.executable,'-B','-u','-X','utf8',str(ROOT/'scripts/evaluate_drl_epochs.py'),*map(str,args)]
        begin=time.time()
        with (folder/f'{name}.log').open('w',encoding='utf-8') as log:
            result=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        atomic_json(folder/f'{name}.json',dict(argv=cmd,returncode=result.returncode,started=begin,ended=time.time()))
        if result.returncode:
            raise RuntimeError(f'Failed evaluation {name}; see {folder/f"{name}.log"}')
        return name
    print(f'Frozen round {number}, panel {panel}, {jobs} evaluation processes. Selection {selection["utc"]}',flush=True)
    with ThreadPoolExecutor(max_workers=jobs) as executor:
        pending=[executor.submit(evaluate,t) for t in runs]
        try:
            for f in as_completed(pending):print('Verified',f.result(),flush=True)
        except BaseException:
            for f in pending:f.cancel()
            raise
    return report(panel)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--round',type=int,required=True)
    p.add_argument('--panel',type=int,default=201);p.add_argument('--jobs',type=int,default=6);a=p.parse_args()
    if a.jobs<1:p.error('--jobs must be positive')
    verdict=confirm(a.round,a.panel,a.jobs)
    print(json.dumps(verdict,ensure_ascii=False),flush=True)
    raise SystemExit(0 if verdict['passed'] else 2)
