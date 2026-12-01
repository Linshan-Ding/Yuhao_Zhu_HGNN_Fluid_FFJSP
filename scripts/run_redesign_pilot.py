"""Evaluate versioned dispatch policies and all controls on identical online cases."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
from functools import lru_cache
from importlib import util
from itertools import product
from pathlib import Path
import inspect
import json
import sys
import time

from _bootstrap import ROOT
import numpy as np
import torch

from agent.observation import observe
from agent.rules import RulePolicy
from configs.experiment import ALL_RULES, RunSpec, config, environment_config
from data.generator import build_instance, load_instance_csv, route_minimum, save_instance_csv
from environment.public import SchedulingEnv
from result.evaluation import infer, load_policy
from result.provenance import evaluation_hash
from result.storage import atomic_json, digest, object_hash, run_lock
from train_redesign_controls import STUDY, control_specs

CASE = 'CS24-R1.3-K1.5-r1'
ARCHIVE = ROOT / 'result/instance_epochs' / CASE
DATA = ROOT / 'data/instances/fixed2'
PROTOCOL = ROOT / 'docs/redesign-pilot/protocol.md'
FROZEN = PROTOCOL.parent / 'frozen'
POLICY_SOURCE = ROOT / 'agent/dispatch_redesign.py'
CELLS = tuple(product((24, 48, 96), (1.0, 1.3, 1.6), (1.5, 2.0)))


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def round_root(number):
    if number < 1:
        raise ValueError('Round number must be positive')
    return STUDY / 'rounds' / f'r{number:02}'


def freeze_round(number, factory, parameters, source=POLICY_SOURCE):
    path = round_root(number)
    record = dict(number=number, factory=factory, parameters=parameters,
                  policy=digest(source), protocol=digest(PROTOCOL))
    with run_lock(path):
        marker = path / 'freeze.json'
        if marker.exists():
            if read(marker) != record or digest(path / 'source.py') != record['policy']:
                raise ValueError('Frozen round differs. Use the original source or a new round number.')
        else:
            (path / 'source.py').write_bytes(source.read_bytes())
            atomic_json(marker, record)
    return record


def restore_round(number):
    snapshot = FROZEN / f'r{number:02}.py'
    record = read(FROZEN / f'r{number:02}.json')
    if (record['number'] != number or digest(snapshot) != record['policy']
            or digest(PROTOCOL) != record['protocol']):
        raise ValueError('Published round identity changed')
    return freeze_round(number, record['factory'], record['parameters'], snapshot)


def candidate(number):
    path = round_root(number)
    record = read(path / 'freeze.json')
    if digest(path / 'source.py') != record['policy'] or record['protocol'] != digest(PROTOCOL):
        raise ValueError('Candidate or protocol identity changed')
    name = f'_redesign_round_{number}'
    spec = util.spec_from_file_location(name, path / 'source.py')
    module = util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return getattr(module, record['factory'])(**record['parameters']), object_hash(record)


def cell_case(panel, cell, replicate):
    orders, rho, due = CELLS[cell]
    rng = np.random.default_rng(np.random.SeedSequence([20261127, panel, cell, replicate]))
    key = f'p{panel}-c{cell:02}-r{replicate}'
    instance = build_instance(rng, instance_id=key, tier='redesign', product_count=3,
                              stage_count=3, machines_per_stage=(2, 2, 2), order_count=orders,
                              proc_time_range=(4, 30), ddt=1, mean_interarrival=1,
                              eligibility_prob=.8, ddt_spread=(.9, 1.1), target_rho=rho, due_factor=due)
    instance.meta['DDT'] = float(route_minimum(instance.proc_times, 3, 3).mean())
    return instance


@lru_cache(maxsize=3)
def panel_data(panel):
    if panel != 1:
        check_selection(panel)
    root = STUDY / 'panels' / str(panel)
    marker = root / 'manifest.json'
    with (nullcontext() if marker.is_file() else run_lock(root)):
        if not marker.exists():
            rows = []
            for cell in range(len(CELLS)):
                for replicate in range(1 if panel == 1 else 3):
                    inst = cell_case(panel, cell, replicate)
                    file = save_instance_csv(inst, root / f'{inst.instance_id}.csv')
                    rows.append(dict(case=inst.instance_id, file=file.name, sha=digest(file), cell=cell,
                                     orders=inst.order_count, rho=CELLS[cell][1], due=CELLS[cell][2]))
            if panel == 1:
                entry = next(r for r in read(DATA / 'manifest.json')['cases'] if r['instance_id'] == CASE)
                if digest(DATA / entry['file']) != entry['sha256']:
                    raise ValueError('Archived case identity changed')
                file = root / f'{CASE}.csv'
                file.write_bytes((DATA / entry['file']).read_bytes())
                rows.append(dict(case=CASE, file=file.name, sha=digest(file), cell=-1, orders=24, rho=1.3, due=1.5))
            atomic_json(marker, rows)
        rows = read(marker)
        if len(rows) != (19 if panel == 1 else 54) or len({r['sha'] for r in rows}) != len(rows):
            raise ValueError('Duplicate or incomplete panel')
        if panel != 1:
            earlier = {r['sha'] for other in root.parent.glob('*/manifest.json')
                       if int(other.parent.name) < panel for r in read(other)}
            if any(row['sha'] in earlier for row in rows):
                raise ValueError('A confirmation case is shared with an earlier panel')
        cases = []
        for row in rows:
            path = root / row['file']
            if digest(path) != row['sha']:
                raise ValueError(f'Case checksum mismatch: {path}')
            cases.append((row, load_instance_csv(path, tier='redesign', instance_id=row['case'])))
    return cases


def controls(group):
    if group in ('all', 'rule'):
        for name in ALL_RULES:
            yield ('rule', name, 0), None, None
    if group in ('all', 'archive'):
        for entry in read(ARCHIVE / 'matrix.json')['jobs']:
            spec = RunSpec(**entry)
            yield ('archive', spec.method, spec.seed), ARCHIVE / 'runs' / spec.name, spec
    if group in ('all', 'matched'):
        for spec in control_specs()[2]:
            yield ('matched', spec.method, spec.seed), STUDY / 'controls/runs' / spec.name, spec


def eval_dir(panel, group, method, seed):
    return STUDY / 'eval' / str(panel) / group / f'{method}_s{seed}'


def episode(policy, family, case, env_cfg):
    env = SchedulingEnv(case, env_cfg)
    trace, times = [], []
    while not env.done:
        start = time.perf_counter()
        public = env.public_state()
        if family == 'design':
            action = policy.act_public(public)
        else:
            obs = observe(public)
            action = obs.actions.actions[infer(policy, obs)[0]]
        times.append(time.perf_counter() - start)
        _, _, info = env.step(action)
        trace.append(dict(step=env.step_count, action=asdict(action), completed=int(info['d_completed'])))
    if env.truncated or np.any(env.order_outcome < 0) or env.n_completed != int(env.order_outcome.sum()):
        raise RuntimeError('Episode did not resolve all orders')
    return dict(completed=env.n_completed, orders=case.order_count, eta=env.eta, steps=env.step_count,
                waits=env.stats.noop_used, decision_seconds=sum(times), p95_ms=1000*float(np.quantile(times, .95)),
                trace_sha=object_hash(trace), fulfilled=np.flatnonzero(env.order_outcome == 1).tolist()), trace


EPISODE_HASH = object_hash(inspect.getsource(episode))


def evaluate(panel, key, policy, policy_id):
    family, method, seed = key
    inputs = panel_data(panel)
    identity = dict(policy=policy_id, environment=evaluation_hash(), episode=EPISODE_HASH,
                    cases=object_hash([row for row, _ in inputs]), protocol=digest(PROTOCOL))
    out = eval_dir(panel, *key)
    with run_lock(out):
        marker = out / 'complete.json'
        if marker.exists():
            record = read(marker)
            if record['identity'] != identity or any(digest(out / f) != h for f, h in record['files'].items()):
                raise ValueError(f'Cached evaluation changed: {out}')
            return read(out / 'scores.json')
        scores, traces = [], []
        cfg = environment_config(config())
        for row, case in inputs:
            metrics, trace = episode(policy, family, case, cfg)
            scores.append(dict(family=family, method=method, seed=seed, case=row['case'], cell=row['cell'], **metrics))
            traces.append(dict(case=row['case'], trace=trace))
        atomic_json(out / 'scores.json', scores)
        # Compact trajectory evidence; JSONL keeps one row per case.
        (out / 'actions.jsonl').write_text(''.join(json.dumps(t, separators=(',', ':'))+'\n' for t in traces), encoding='utf-8')
        atomic_json(marker, dict(identity=identity, files={f:digest(out/f) for f in ('scores.json','actions.jsonl')}))
    return scores


def view_scores(key, scores):
    sample = [r['eta'] for r in scores if r['cell'] >= 0]
    anchor = [r['completed'] for r in scores if r['cell'] < 0]
    print('/'.join(map(str, key)), f'{100*np.mean(sample):.3f}%', 'CS24', anchor, flush=True)


def check_selection(panel, number=None):
    if panel == 1:
        return
    if panel < 101:
        raise ValueError('Use panel 1 or a numbered confirmation from 101')
    selection = read(STUDY / 'selections' / f'{panel}.json')
    if selection['panel'] != panel or selection['protocol'] != digest(PROTOCOL):
        raise ValueError('Confirmation selection does not match the protocol')
    if number is not None and (selection['round'] != number or selection['candidate'] != object_hash(read(round_root(number)/'freeze.json'))):
        raise ValueError('Confirmation is restricted to the frozen selection')


def evaluate_controls(panel, group, seed=None, ready_only=False):
    check_selection(panel)
    for key, run, spec in controls(group):
        if seed is not None and key[2] != seed:
            continue
        if run is None:
            policy, policy_id = RulePolicy(key[1]), key[1]
        else:
            if ready_only and not (run / 'completion_manifest.json').is_file():
                continue
            cp = run / spec.final_checkpoint
            sealed = read(run / 'completion_manifest.json')['files']
            if digest(cp) != sealed[cp.name] or read(run/'status.json')['status'] != 'complete':
                raise ValueError(f'Unsealed final control model: {run}')
            policy, _ = load_policy(cp, spec)
            policy_id = sealed[cp.name]
        view_scores(key, evaluate(panel, key, policy, policy_id))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    fr = sub.add_parser('freeze')
    fr.add_argument('--round', type=int, required=True)
    fr.add_argument('--factory', default='ReservationPolicy')
    fr.add_argument('--parameters', default='{}')
    restore = sub.add_parser('restore', help='restore a published source snapshot for exact replay')
    restore.add_argument('--round', type=int, required=True)
    ev = sub.add_parser('candidate')
    ev.add_argument('--round', type=int, required=True)
    ev.add_argument('--panel', type=int, default=1)
    dispatch = sub.add_parser('dispatch', help='dispatch one local instance using the published policy')
    dispatch.add_argument('instance', type=Path)
    baselines = sub.add_parser('controls')
    baselines.add_argument('--group', choices=('all','archive','matched','rule'), required=True)
    baselines.add_argument('--panel', type=int, default=1)
    baselines.add_argument('--seed', type=int, choices=range(4))
    baselines.add_argument('--ready-only', action='store_true', help='evaluate only sealed checkpoints')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.command == 'freeze':
        print(freeze_round(args.round, args.factory, json.loads(args.parameters)))
    elif args.command == 'restore':
        print(restore_round(args.round))
    elif args.command == 'candidate':
        check_selection(args.panel, args.round)
        policy, policy_id = candidate(args.round)
        key = ('design', f'r{args.round:02}', 0)
        view_scores(key, evaluate(args.panel, key, policy, policy_id))
    elif args.command == 'dispatch':
        from agent.dispatch_redesign import LegalRolloutPolicy
        case = load_instance_csv(args.instance, tier='user', instance_id=args.instance.stem)
        metrics, _ = episode(LegalRolloutPolicy(), 'design', case, environment_config(config()))
        print(json.dumps(dict(instance=case.instance_id, **metrics), ensure_ascii=False))
    else:
        evaluate_controls(args.panel, args.group, args.seed, args.ready_only)


if __name__ == '__main__':
    main()
