"""Complete the fixed-case, three-seed, 1500-episode control matrix."""
import argparse
import json

from _bootstrap import ROOT
from configs.experiment import METHODS, config, matrix
from result.storage import run_lock
from scripts.pipeline import execute, prepare_study

STUDY = ROOT/'result/drl_epoch_pilot'
CASE = 'CS24-R1.3-K1.5-r1'
ARCHIVE = ROOT/'result/instance_epochs'/CASE
DATA = ROOT/'data/instances/fixed2'
FAMILIES = {'q': ('dqn','ddqn'), 'pg': ('dual_attention','impact_only','a2c')}


def specs_for(family):
    cfg = config()
    cfg['purpose']='drl-epoch-pilot'
    cfg['teacher']=json.loads((DATA/'teacher.json').read_text(encoding='utf-8'))['rule']
    cfg['instance_study']['methods']=list(FAMILIES[family])
    cfg['instance_study']['seeds']=[1,2,3]
    if cfg['instance_study']['epochs'] != 1500:
        raise ValueError('Formal fixed-instance epoch count changed')
    archive_names = {s['method'] for s in json.loads((ARCHIVE/'matrix.json').read_text())['jobs']}
    if set(METHODS) != archive_names | set(FAMILIES['q']) | set(FAMILIES['pg']):
        raise ValueError('Method matrix changed')
    return cfg, sorted(matrix(cfg,'instance',[CASE]),key=lambda s:(s.seed,FAMILIES[family].index(s.method)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('family',choices=FAMILIES)
    parser.add_argument('--jobs',type=int,default=1)
    args=parser.parse_args()
    if args.jobs<1:
        parser.error('jobs must be positive')
    cfg,specs=specs_for(args.family)
    root=STUDY/'controls'/args.family
    with run_lock(root):
        prepare_study(cfg,root,DATA,specs)
        execute(specs,root,DATA,args.jobs,specs)


if __name__=='__main__':
    main()
