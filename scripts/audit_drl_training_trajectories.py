"""Independently execute every recorded action of a completed fixed-instance DRL training job."""
import argparse
import time

from _bootstrap import ROOT
import numpy as np

from configs.experiment import config,environment_config
from data.generator import load_instance_csv
from environment.public import SchedulingEnv
from evaluate_drl_epochs import deep_entries
from report_drl_epochs import verified_history
from result.storage import atomic_json,digest,object_hash
from train_drl_epochs import ANCHOR,CASE,STUDY,read


def audit(number,seed):
    entry=deep_entries(number)[seed-1]
    path=entry.run
    seal=read(path/'complete.json')
    identity=dict(round=number,seed=seed,completion=digest(path/'complete.json'),case=digest(ANCHOR))
    output=STUDY/'qa'/f'full_training_replay_r{number:02}_s{seed}.json'
    # Check the raw evidence even when reusing a previous complete physical audit.
    verified_history(entry,physical=False)
    if output.exists():
        prior=read(output)
        if prior['identity']!=identity or prior['episodes']!=seal['epoch'] or prior['steps']!=seal['steps']:
            raise ValueError('Previous training replay belongs to different source evidence')
        return prior
    started=time.monotonic()
    inst=load_instance_csv(ANCHOR,tier='independent-training-replay',instance_id=CASE)
    cfg=environment_config(config());steps=0;fingerprints=[];fulfilled=0
    for file in sorted((path/'batches').glob('*.json')):
        for row in read(file)['rows']:
            env=SchedulingEnv(inst,cfg)
            for move in row['actions']:
                action=tuple(move)
                if env.done or action not in env.candidate_actions():
                    raise ValueError(f'Illegal action in epoch {row["epoch"]}')
                env.step(action)
            if (not env.done or env.truncated or np.any(env.order_outcome<0) or env.n_completed!=row['completed']
                    or row['epoch']!=len(fingerprints)+1 or env.step_count!=row['steps']
                    or row['orders']!=inst.order_count or abs(env.eta-row['eta'])>1e-12):
                raise ValueError(f'Terminal outcome differs in epoch {row["epoch"]}')
            fingerprints.append(object_hash(row['actions']))
            steps+=env.step_count;fulfilled+=env.n_completed
    if len(fingerprints)!=1500 or steps!=seal['steps']:
        raise ValueError('Trace totals differ from the training budget')
    proof=dict(identity=identity,episodes=len(fingerprints),steps=steps,orders_resolved=len(fingerprints)*inst.order_count,
        on_time_orders=fulfilled,distinct_action_sequences=len(set(fingerprints)),ordered_trace_hash=object_hash(fingerprints),
        elapsed_seconds=time.monotonic()-started,scope='All 1,500 complete action sequences physically executed in the original simulator. Replay steps are additional audit work.')
    atomic_json(output,proof)
    return proof


def audit_all(last_round):
    if last_round < 1:
        raise ValueError('A positive final training round is required')
    jobs = [audit(number, seed) for number in range(1, last_round + 1) for seed in (1, 2, 3)]
    totals = {key:sum(job[key] for job in jobs) for key in ('episodes', 'steps', 'orders_resolved', 'on_time_orders')}
    proof = dict(through_round=last_round, case=CASE, case_sha256=digest(ANCHOR), jobs=len(jobs), totals=totals,
                 method='Replay every recorded action in the original scheduling environment and require full terminal settlement.',
                 audit_source_sha256=digest(__file__), receipts=jobs)
    atomic_json(STUDY/'qa'/f'all_training_replays_r{last_round:02}.json', proof)
    return proof


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    target=p.add_mutually_exclusive_group(required=True)
    target.add_argument('--round',type=int)
    target.add_argument('--through-round',type=int,help='Verify and collect every three-seed candidate through this round')
    p.add_argument('--seed',type=int,choices=(1,2,3))
    a=p.parse_args()
    if a.round is not None:
        if a.round<1 or a.seed is None:p.error('A positive round and a training seed are required')
        print(audit(a.round,a.seed),flush=True)
    else:
        if a.through_round<1 or a.seed is not None:p.error('Use a positive final round without a seed')
        proof=audit_all(a.through_round)
        print(STUDY/'qa'/f'all_training_replays_r{a.through_round:02}.json',proof['totals'],flush=True)
