"""Regenerate single-instance figures from existing statistics/logs; never train or evaluate."""
import _bootstrap
import argparse
import json
from configs.experiment import ROOT,config,RunSpec,identity
from result.instance import export
from result.storage import run_lock


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('jobs',type=int,nargs='?',default=1,help='Compatibility argument; export is serial')
    parser.add_argument('--instance',required=True)
    parser.add_argument('--legacy',action='store_true',help='Replot the historical interaction-budget study in result/instance')
    args=parser.parse_args()
    base=ROOT/('result/instance' if args.legacy else config()['instance_study']['root'])
    root=(base/args.instance).resolve()
    if root.parent!=base.resolve():parser.error('Invalid instance ID')
    with run_lock(root):
        frozen=json.loads((root/'freeze.json').read_text())
        specs=[RunSpec(**s) for s in json.loads((root/'matrix.json').read_text())['jobs']]
        frozen_jobs={s['name']:s for s in frozen['jobs']}
        for s in specs:
            if s.instance!=args.instance or frozen_jobs[s.name]['config_identity']!=identity(s.config):raise ValueError('Frozen matrix changed')
            manifest=json.loads((root/'runs'/s.name/'manifest.json').read_text())
            if manifest['source_hash']!=frozen['training_source']:raise ValueError('Historical source mismatch')
        c=specs[0].config
        export(root,ROOT/c['experiment']['data'],c,specs)
    print(f'[OK] Export only (zero simulator calls): {root}')

if __name__ == '__main__':
    main()
