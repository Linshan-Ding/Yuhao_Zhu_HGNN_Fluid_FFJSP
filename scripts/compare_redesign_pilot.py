"""Seal a development choice, audit paired evidence, and export case-level comparisons."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json

import _bootstrap  # initialize sibling script imports and worker thread count
import numpy as np

from result.provenance import evaluation_hash
from result.storage import atomic_json, digest, object_hash, read_csv, run_lock, write_csv
from run_redesign_pilot import (ARCHIVE, CASE, CELLS, EPISODE_HASH, PROTOCOL, STUDY, candidate, check_selection,
                                controls, eval_dir, panel_data, read, round_root)


def verified_scores(panel, key, policy_id, cases):
    root = eval_dir(panel, *key)
    seal = read(root / 'complete.json')
    expected = dict(policy=policy_id, environment=evaluation_hash(), episode=EPISODE_HASH,
                    cases=object_hash(cases), protocol=digest(PROTOCOL))
    if seal['identity'] != expected or set(seal['files']) != {'scores.json', 'actions.jsonl'}:
        raise ValueError(f'Incomplete or incompatible evaluation: {root}')
    if any(digest(root / name) != sha for name, sha in seal['files'].items()):
        raise ValueError(f'Changed evidence: {root}')
    rows = read(root / 'scores.json')
    raw = [json.loads(line) for line in (root/'actions.jsonl').read_text(encoding='utf-8').splitlines()]
    if len(raw) != len(rows) or len(rows) != len(cases):
        raise ValueError(f'Wrong number of cases or trajectories: {root}')
    for row, case, log in zip(rows, cases, raw):
        ids = (row['family'], row['method'], row['seed'])
        trace = log['trace']
        if (ids != key or row['case'] != case['case'] or row['cell'] != case['cell']
                or row['orders'] != case['orders'] or len(set(row['fulfilled'])) != row['completed']
                or any(i < 0 or i >= row['orders'] for i in row['fulfilled'])
                or not 0 <= row['completed'] <= row['orders']
                or abs(row['eta'] - row['completed']/row['orders']) > 1e-10):
            raise ValueError(f'Invalid or misaligned outcome: {root}, {case["case"]}')
        if (log['case'] != row['case'] or object_hash(trace) != row['trace_sha']
                or len(trace) != row['steps'] or sum(not e['action'] for e in trace) != row['waits']
                or any(e['step'] != n or e['completed'] < 0 for n, e in enumerate(trace, 1))
                or sum(e['completed'] for e in trace) != row['completed']):
            raise ValueError(f'Actions disagree with the reported result: {root}, {case["case"]}')
    return rows


def collect(panel, rounds):
    cases = [c for c, _ in panel_data(panel)]
    data = defaultdict(list)
    for key, root, spec in controls('all'):
        if spec is None:
            policy_id = key[1]
        else:
            status = read(root / 'status.json')
            cp = root / spec.final_checkpoint
            policy_id = read(root / 'completion_manifest.json')['files'][cp.name]
            if status['status'] != 'complete' or digest(cp) != policy_id:
                raise ValueError(f'Unverified checkpoint: {cp}')
        data[key[:2]].append(verified_scores(panel, key, policy_id, cases))
    if len(data) != 24:
        raise ValueError('Incomplete control roster')
    for number in rounds:
        _, policy_id = candidate(number)
        key = ('design', f'r{number:02}', 0)
        data[key[:2]].append(verified_scores(panel, key, policy_id, cases))
    return cases, data


def effects(cases, data, number):
    selected = ('design', f'r{number:02}')
    keep = np.array([c['cell'] >= 0 for c in cases])
    cells = np.asarray([c['cell'] for c in cases])[keep]
    strata = [np.flatnonzero(cells == c) for c in range(len(CELLS))]
    if len({len(s) for s in strata}) != 1 or not len(strata[0]):
        raise ValueError('Unbalanced evaluation panel')
    # Matched case indices across every method preserve the paired experiment.
    rng = np.random.default_rng(20261127)
    indices = np.concatenate([s[rng.integers(0, len(s), (5000, len(s)))] for s in strata], axis=1)
    values = {k: np.array([[r['eta'] for r in rows] for rows in seeds]).mean(axis=0)
              for k, seeds in data.items()}
    chosen = values[selected][keep]
    rows = []
    for (fam, method), scores in values.items():
        arr = scores[keep]
        delta = chosen - arr
        lo, hi = np.quantile(delta[indices].mean(axis=1), [.025, .975])
        w, l = int(np.sum(delta > 1e-10)), int(np.sum(delta < -1e-10))
        records = [r for run in data[fam, method] for r in run if r['cell'] >= 0]
        rows.append(dict(family=fam, method=method, seeds=len(data[fam, method]), eta=float(arr.mean()),
                         lead=float(delta.mean()), ci_lo=float(lo), ci_hi=float(hi),
                         wins=w, ties=len(delta)-w-l, losses=l,
                         cells_won=sum(delta[s].mean() > 1e-10 for s in strata),
                         decision_ms=1000 * sum(r['decision_seconds'] for r in records)/sum(r['steps'] for r in records),
                         anchor=float(scores[~keep][0]) if np.any(~keep) else None))
    return sorted(rows, key=lambda r: -r['eta'])


def audit_anchor(data, cases):
    anchor = next(i for i, r in enumerate(cases) if r['case'] == CASE)
    original = {(r['variant'], int(r['seed'])): float(r['final_greedy_eta'])
                for r in read_csv(ARCHIVE/'instance_final.csv')}
    measured = {(name, run[anchor]['seed']): run[anchor]['eta']
                for (fam, name), seeds in data.items() if fam in ('archive','rule') for run in seeds}
    if measured.keys() != original.keys() or any(abs(v - original[k]) > 1e-10 for k, v in measured.items()):
        raise ValueError('Archived checkpoint replay disagrees with the historical CS24 table')


def selection_record(panel, number):
    if panel < 101:
        raise ValueError('Use confirmation panel 101 or the next unopened panel')
    folder = STUDY/'selections'
    dest = folder/f'{panel}.json'
    with run_lock(folder):
        if dest.exists():
            check_selection(panel, number)
            return read(dest)
        if panel > 101:
            previous = read(STUDY/'reports'/str(panel-1)/'summary.json')
            if previous['passed']:
                raise ValueError('A preceding confirmation has already met the stopping criterion')
        if (STUDY/'panels'/str(panel)).exists() or (STUDY/'eval'/str(panel)).exists():
            raise ValueError('This panel was already opened')
        rounds = sorted(int(p.parent.name[1:]) for p in (STUDY/'rounds').glob('r*/freeze.json'))
        if len(rounds) < 2 or number not in rounds:
            raise ValueError('At least two completed design rounds are required')
        cases, data = collect(1, rounds)
        audit_anchor(data, cases)
        comparison = effects(cases, data, number)
        ref = [r for r in comparison if r['family'] != 'design']
        chosen = next(r for r in comparison if r['family'] == 'design' and r['method'] == f'r{number:02}')
        if min(r['lead'] for r in ref) <= 1e-10 or chosen['anchor'] <= max(r['anchor'] for r in ref if r['family'] == 'archive') + 1e-10:
            raise ValueError('Selection does not meet the frozen development conditions')
        record = dict(panel=panel, round=number, candidate=object_hash(read(round_root(number)/'freeze.json')),
                      protocol=digest(PROTOCOL), opened_utc=datetime.now(timezone.utc).isoformat(),
                      completed_rounds=rounds, comparison=comparison)
        atomic_json(dest, record)
        return record


def export_report(panel):
    seal = read(STUDY/'selections'/f'{panel}.json')
    number = seal['round']
    check_selection(panel, number)
    dest = STUDY/'reports'/str(panel)
    artifacts = []
    for p, rounds in [(1, seal['completed_rounds']), (panel, [number])]:
        cases, data = collect(p, rounds)
        if p == 1:
            audit_anchor(data, cases)
        results = effects(cases, data, number)
        basename = f'panel_{p}'
        for suffix, records in [('effects', results),
                                ('scores', (dict(panel=p, **{k:v for k,v in r.items() if k != 'fulfilled'})
                                            for seeds in data.values() for sample in seeds for r in sample))]:
            f = dest/f'{basename}_{suffix}.csv'
            write_csv(f, records)
            artifacts.append(f)
        if p == panel:
            ref = [r for r in results if r['family'] != 'design']
            design = next(r for r in results if r['family'] == 'design')
            best = max(ref, key=lambda r:r['eta'])
            case_means = {k: np.mean([[r['eta'] for r in run] for run in seeds],axis=0)
                          for k, seeds in data.items()}
            against_all = case_means['design',f'r{number:02}'] - np.maximum.reduce(
                [v for (family,_),v in case_means.items() if family != 'design'])
            ranks = dict(wins=int((against_all > 1e-10).sum()), ties=int((abs(against_all) <= 1e-10).sum()),
                         losses=int((against_all < -1e-10).sum()))
            single = max((dict(family=f,method=m,seed=run[0]['seed'],eta=np.mean([r['eta'] for r in run]))
                          for (f,m),seeds in data.items() if f != 'design' for run in seeds), key=lambda r:r['eta'])
    summary = dict(round=number, panel=panel, passed=all(r['lead'] > 1e-10 for r in ref),
                   design=design, strongest=best, strongest_single=single, cases_vs_all=ranks,
                   selection_sha=digest(STUDY/'selections'/f'{panel}.json'),
                   files={f.name:digest(f) for f in artifacts})
    atomic_json(dest/'summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    select = sub.add_parser('select')
    select.add_argument('--round', type=int, required=True)
    select.add_argument('--panel', type=int, default=101)
    report = sub.add_parser('report')
    report.add_argument('--panel', type=int, default=101)
    args = parser.parse_args()
    if args.action == 'select':
        result = selection_record(args.panel, args.round)
        panel_data(args.panel)
        print('Selected', result['round'], 'for confirmation', result['panel'], result['opened_utc'])
    else:
        print(export_report(args.panel))


if __name__ == '__main__':
    main()
