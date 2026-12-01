"""Replay one real twelve-epoch update from a live study checkpoint in an isolated directory."""
import argparse
import json
from pathlib import Path
import shutil
import time

from _bootstrap import ROOT
import torch

from result.storage import atomic_json, digest, object_hash, state_hash
from train_drl_epochs import STUDY,read,round_path


class ProbeFinished(Exception):
    pass


def audit(number,seed):
    if number==10:
        import train_forecast_policy as training
    elif number==9:
        import train_intervention_policy as training
    elif number==8:
        import train_paired_policy as training
    else:
        raise ValueError('Restart auditing supports the paired and closed-return learners')
    base=round_path(number)
    official=base/f'seed{seed}'
    dest=STUDY/'qa'/f'restart_r{number:02}_seed{seed}'
    run=dest/f'seed{seed}';run.mkdir(parents=True,exist_ok=True)
    result=dest/'audit.json'
    if result.exists():
        evidence=read(result)
        if digest(official/'batches'/evidence['batch_file'])!=evidence['observed_batch_sha256']:
            raise ValueError('Reference update differs from previously audited evidence')
        return evidence
    start=dest/'start.pt'
    if not start.is_file():
        shutil.copyfile(official/'checkpoint_last.pt',start)
    checkpoint=torch.load(start,map_location='cpu',weights_only=False)
    if checkpoint['seed']!=seed or checkpoint['identity']!=object_hash(read(base/'freeze.json')):
        raise ValueError('Wrong starting checkpoint')
    final_epoch=checkpoint['epoch']+12
    if final_epoch>=1500:
        raise ValueError('Select a checkpoint with at least one nonfinal update remaining')
    name=f'{checkpoint["batch_no"]+1:04}.json'
    if not (run/'batches'/name).is_file():
        shutil.copyfile(start,run/'checkpoint_last.pt')
        shutil.copyfile(base/'freeze.json',dest/'freeze.json')
        def stop_after_commit(path,value):
            atomic_json(path,value)
            if Path(path)==run/'progress.json' and value['epoch']==final_epoch:
                raise ProbeFinished
        previous_path,previous_write=training.round_path,training.atomic_json
        training.round_path=lambda n:dest
        training.atomic_json=stop_after_commit
        try:
            training.train(number,seed)
        except ProbeFinished:
            pass
        finally:
            training.round_path,training.atomic_json=previous_path,previous_write
    reference=official/'batches'/name
    deadline=time.monotonic()+300
    while not reference.exists() and time.monotonic()<deadline:
        time.sleep(2)
    actual,expected=read(run/'batches'/name),read(reference)
    for record in (actual,expected):
        record['update'].pop('seconds')
    if actual!=expected:
        raise ValueError('Replayed actions, rewards, decisions or optimizer statistics differ')
    restored=torch.load(run/'checkpoint_last.pt',map_location='cpu',weights_only=False)
    if (restored['epoch']!=final_epoch or state_hash(restored['model'])!=actual['proposals'][-1]['network_sha']
            or restored['model_sha']!=actual['proposals'][-1]['network_sha']):
        raise ValueError('Retained deployment network does not match the recorded policy')
    evidence=dict(round=number,seed=seed,start_epoch=checkpoint['epoch'],end_epoch=final_epoch,
                  complete_episodes=len(actual['rows']),real_steps=sum(r['steps'] for r in actual['rows']),
                  auxiliary_steps=actual['update']['branch_steps'],batch_file=name,
                  source_checkpoint_sha256=digest(start),observed_batch_sha256=digest(reference),
                  replay_batch_sha256=digest(run/'batches'/name),identical_without_elapsed_time=object_hash(actual),
                  retained_network_sha256=restored['model_sha'])
    atomic_json(result,evidence)
    return evidence


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--round',type=int,default=8)
    p.add_argument('--seed',type=int,choices=(1,2,3),default=1);a=p.parse_args()
    print(json.dumps(audit(a.round,a.seed),indent=2))
