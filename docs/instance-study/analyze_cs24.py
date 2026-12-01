"""Read-only audit and descriptive plots of the completed single-case pilot.

Run from the repository root. Writes only beside this script, never to study inputs.
"""
from pathlib import Path
import collections
import csv
from datetime import datetime, timezone
import json
import math
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
from configs.experiment import RunSpec
from result.acceptance import verify_job, verify_files, verify_assets
from result.provenance import source_hash, evaluation_hash
from result.recording import verify
from result.statistics import audit as audit_evaluation_traces
from result.storage import digest, object_hash, _pid_alive

CASE = 'CS24-R1.3-K1.5-r1'
STUDY = ROOT / 'result' / 'instance' / CASE
OUT = Path(__file__).resolve().parent
METHODS = ['full', 'no_graph', 'no_scenario', 'no_demo', 'hgnn', 'ppo']


def read_json(p):
    return json.loads(p.read_text(encoding='utf-8'))


def read_csv(name):
    with (STUDY / name).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def finite_tree(value):
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(finite_tree(v) for v in value.values())
    if isinstance(value, list):
        return all(finite_tree(v) for v in value)
    return True


def main():
    started = time.perf_counter()
    torch.set_num_threads(1)
    specs = [RunSpec(**r) for r in read_json(STUDY / 'matrix.json')['jobs']]
    assert len(specs) == 18 and sum(s.budget for s in specs) == 1800000
    assert {s.instance for s in specs} == {CASE}
    complete = read_json(STUDY / 'complete.json')
    assert complete['source'] == source_hash()
    ledger = read_json(STUDY / 'budget_ledger.json')
    assert ledger['planned'] == ledger['charged'] == complete['training'] == 1800000
    sm = read_json(STUDY / 'statistics_manifest.json')
    verify_files(STUDY, {**sm['inputs'], **sm['outputs']})
    verify_assets(STUDY / 'paper_assets')
    assert digest(STUDY / 'paper_assets' / 'manifest.json') == complete['assets']
    assert read_json(STUDY / 'paper_assets' / 'manifest.json')['statistics'] == digest(STUDY / 'statistics_manifest.json')
    em = read_json(STUDY / 'exact_manifest.json')
    verify_files(STUDY, em['outputs'])
    verify_files(STUDY / 'exact', em['cases'])
    evaluation_manifest = read_json(STUDY / 'evaluation_manifest.json')
    assert evaluation_manifest['outputs']['instance']['sha256'] == digest(STUDY / 'instance.csv')
    data = ROOT / 'data' / 'instances' / 'fixed2'
    dataset = read_json(data / 'manifest.json')
    case = next(r for r in dataset['cases'] if r['instance_id'] == CASE)
    assert digest(data / case['file']) == case['sha256']
    assert digest(data / 'manifest.json') == evaluation_manifest['data']
    assert evaluation_manifest['evaluation'] == evaluation_hash()
    assert read_json(STUDY / 'exact' / f'{CASE}.json')['replay']['match']

    curves = read_csv('instance_curves.csv')
    final = read_csv('instance_final.csv')
    table = read_csv('instance.csv')
    summary = read_csv('instance_summary.csv')
    costs = read_json(STUDY / 'evaluation_costs.json')
    evaluations = {}
    for marker in sorted((STUDY / 'evaluations').glob('*/complete.json')):
        entry = read_json(marker)
        assert object_hash(entry['identity'])[:24] == marker.parent.name
        assert entry['identity']['instance'] == case['sha256']
        assert entry['identity']['evaluation'] == evaluation_hash()
        assert digest(marker.parent / entry['raw_manifest']) == entry['raw_sha256']
        raw = verify(marker.parent / entry['raw_directory'])
        assert raw['steps'] == entry['row']['steps']
        assert math.isclose(entry['row']['eta'], entry['row']['completed'] / 24)
        evaluations[marker.parent.name] = entry
    assert len(evaluations) == costs['unique_complete_evaluations'] == len(table) == 79
    assert not costs['failed_attempts']
    trace_rows, trace_steps, _, failed_traces = audit_evaluation_traces(STUDY)
    assert len(trace_rows) == 79 and all(r['passed'] for r in trace_rows)
    assert trace_steps == costs['steps'] and not failed_traces
    for row in table:
        entry = evaluations[row['evaluation_key']]
        assert math.isclose(float(row['eta']), entry['row']['eta'])
        assert row['policy_sha256'] == entry['identity']['model']
        if int(row['seed']):
            manifest = read_json(STUDY / 'runs' / row['run'] / 'completion_manifest.json')
            assert manifest['files'][f"checkpoint_{row['budget']}.pt"] == row['checkpoint_sha256']

    run_data, histories, statuses = [], {}, []
    raw_chunks = 0
    for spec in specs:
        run = STUDY / 'runs' / spec.name
        verify_job(run, spec)
        print('verified', spec.name, flush=True)
        status = read_json(run / 'status.json')
        statuses.append(status)
        assert status['status'] == 'complete' and status['steps'] == spec.budget and status['lost'] == 0
        assert not list(run.glob('failed_raw_*.json'))
        history = [json.loads(line) for line in (run / 'log.jsonl').read_text().splitlines()]
        assert finite_tree(history)
        assert history[-1]['total_steps'] == spec.budget
        assert all(a['total_steps'] < b['total_steps'] for a, b in zip(history, history[1:]))
        for row in history:
            assert row['total_steps'] == sum(row[k] for k in ('real_steps', 'scenario_steps', 'demonstration_steps', 'lost_upper_bound'))
        monitor = [r for r in history if r['eta_validation'] is not None]
        exported = [r for r in curves if r['run'] == spec.name]
        assert [(int(r['steps']), float(r['greedy_eta'])) for r in exported] == [(r['total_steps'], r['eta_validation']) for r in monitor]
        last = history[-1]
        final_row = next(r for r in final if r['run'] == spec.name)
        assert math.isclose(float(final_row['final_greedy_eta']), last['eta_validation'])
        best = torch.load(run / 'checkpoint_best.pt', weights_only=False, map_location='cpu')
        last_cp = torch.load(run / 'checkpoint_100000.pt', weights_only=False, map_location='cpu')
        assert all(torch.isfinite(v).all() for v in last_cp['model'].values())
        assert math.isclose(best['eta_validation'], max(r['eta_validation'] for r in monitor))
        labels = []
        if (run / 'scenario_labels.jsonl').exists():
            labels = [json.loads(line) for line in (run / 'scenario_labels.jsonl').read_text().splitlines()]
            assert sum(int(r['complete']) for r in labels) == last['labels']
            assert sum(int(not r['complete']) for r in labels) == last['failed_labels']
            assert sum(r['steps'] for r in labels) == last['scenario_steps']
            assert sum(int(r['complete'] and r['winner'] == 'challenger' and r['reliability'] >= spec.config['scenario']['reliability_threshold']) for r in labels) == last['usable_labels']
        final_eta = last['eta_validation']
        last_different = max((i for i, r in enumerate(monitor) if r['eta_validation'] != final_eta), default=-1)
        after50 = [r['eta_validation'] for r in monitor if r['total_steps'] >= 50000]
        stats = dict(run=spec.name, method=spec.method, seed=spec.seed,
                     epochs=len(history), monitor_points=len(monitor),
                     first_eta=monitor[0]['eta_validation'], final_eta=final_eta,
                     peak_greedy=max(r['eta_validation'] for r in monitor),
                     stable_from=monitor[last_different + 1]['total_steps'],
                     post50k_min=min(after50), post50k_max=max(after50),
                     last_change_at=monitor[last_different + 1]['total_steps'],
                     best_episode=last['best_episode_eta'], episodes=last['episodes'],
                     best_checkpoint_steps=best['steps'],
                     real=last['real_steps'], scenario=last['scenario_steps'], demonstration=last['demonstration_steps'],
                     labels=last['labels'], incomplete_labels=last['failed_labels'], usable_labels=last['usable_labels'],
                     accepted_preference_steps=sum(r.get('preference_steps', 0) for r in history),
                     rejected_preference_steps=sum(r.get('preference_rejected', 0) for r in history),
                     optimizer_steps=sum(r.get('effective_optimizer_steps', 0) for r in history),
                     rejected_ppo_updates=sum(r.get('rejected_updates', 0) for r in history),
                     rollback=sum(r.get('rollout_rollback', 0) for r in history),
                     last_entropy=last['entropy'], seconds=status['seconds'])
        run_data.append(stats)
        histories[spec.name] = history
        raw_chunks += len(read_json(run / 'raw' / 'manifest.json')['chunks'])

    methods = []
    for method in METHODS:
        rows = [r for r in run_data if r['method'] == method]
        counts = collections.Counter(int(r['steps']) for r in curves if r['method'] == method)
        value = statistics.mean(r['final_eta'] for r in rows)
        archived = next(r for r in summary if r['variant'] == method and r['metric'] == 'final_greedy_eta')
        assert math.isclose(value, float(archived['eta']))
        milestones = {str(p): statistics.mean(float(r['eta']) for r in table if r['variant'] == method and int(r['budget']) == p) for p in (10000, 30000, 50000, 100000)}
        methods.append(dict(method=method, mean=value, sd=statistics.stdev(r['final_eta'] for r in rows),
                            seed_orders=[round(r['final_eta'] * 24) for r in rows],
                            best_episode_mean=statistics.mean(r['best_episode'] for r in rows),
                            minutes=statistics.mean(r['seconds'] for r in rows) / 60,
                            union_points=len(counts), single_seed_points=sum(n == 1 for n in counts.values()),
                            all_seed_points=sum(n == 3 for n in counts.values()), milestones=milestones,
                            usable_labels=sum(r['usable_labels'] for r in rows),
                            complete_labels=sum(r['labels'] for r in rows),
                            incomplete_labels=sum(r['incomplete_labels'] for r in rows),
                            scenario_steps=sum(r['scenario'] for r in rows)))

    launch = read_json(STUDY / 'launcher.json')
    assert Path(launch['stderr']).stat().st_size == 0
    assert '[OK] all:' in Path(launch['stdout']).read_text(encoding='utf-8')
    exact = read_csv('exact.csv')[0]
    source_files = [STUDY / p for p in ('complete.json', 'budget_ledger.json', 'matrix.json', 'instance.csv', 'instance_curves.csv', 'instance_final.csv', 'instance_summary.csv', 'exact.csv', 'statistics_manifest.json', 'evaluation_costs.json')]
    source_files += [STUDY / 'runs' / s.name / p for s in specs for p in ('log.jsonl', 'status.json', 'completion_manifest.json')]
    audit = dict(case=CASE, reviewed_at_utc=datetime.now(timezone.utc).isoformat(),
                 source=source_hash(), pid=launch['pid'], pid_alive=_pid_alive(launch['pid']),
                 verification='passed', verified_jobs=len(specs), verified_evaluations=len(evaluations),
                 verified_evaluation_traces=len(trace_rows), case_sha256=case['sha256'],
                 stdout_completion=True, stderr_bytes=0,
                 verified_training_raw_chunks=raw_chunks,
                 charged=ledger['charged'], lost=0,
                 real_steps=sum(r['real'] for r in run_data), scenario_steps=sum(r['scenario'] for r in run_data),
                 demonstration_steps=sum(r['demonstration'] for r in run_data),
                 evaluation_costs=costs, exact=exact,
                 job_seconds=sum(r['seconds'] for r in run_data),
                 first_job_utc=datetime.fromtimestamp(min(r['started'] for r in statuses), timezone.utc).isoformat(),
                 last_job_utc=datetime.fromtimestamp(max(r['ended'] for r in statuses), timezone.utc).isoformat(),
                 completed_at_utc=complete.get('completed_at',datetime.fromtimestamp((STUDY / 'complete.json').stat().st_mtime, timezone.utc).isoformat()),
                 all_final_equal_best_monitored=all(r['final_eta'] == r['peak_greedy'] for r in run_data),
                 no_change_after80k=sum(r['stable_from'] <= 80000 for r in run_data),
                 methods=methods, runs=run_data,
                 sources_sha256={p.relative_to(ROOT).as_posix():digest(p) for p in source_files})
    audit['verification_seconds'] = time.perf_counter() - started
    (OUT / 'audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    plot(histories, run_data, float(exact['eta']))
    print(json.dumps({k:v for k,v in audit.items() if k not in ('sources_sha256', 'runs')}, ensure_ascii=False, indent=2))


def plot(histories, rows, optimum):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':11,
                         'axes.spines.right':False, 'axes.spines.top':False,
                         'pdf.fonttype':42, 'svg.fonttype':'none'})
    colors = ['#1976a3', '#d47721', '#3a8a56']
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.5), sharex=True, sharey=True)
    for ax, method in zip(axes.flat, METHODS):
        selected = [r for r in rows if r['method'] == method]
        # Separate seed paths retain their real evaluation locations, with no cross-seed joining.
        for r, color, marker in zip(selected, colors, ('o','s','^')):
            h = [p for p in histories[r['run']] if p['eta_validation'] is not None]
            ax.plot([p['total_steps'] / 1000 for p in h], [p['eta_validation'] * 24 for p in h],
                    color=color, marker=marker, ms=3.5, lw=1.6, alpha=.9,
                    linestyle=('-', '--', '-.')[r['seed'] - 1])
        ax.axhline(optimum * 24, color='#30343b', ls=':', lw=1.4)
        ax.axhline(15, color='#888888', ls='--', lw=1)
        ax.set_title(method + '  |  final: ' + ', '.join(str(round(r['final_eta'] * 24)) for r in selected) + ' / 24', fontsize=12)
        ax.set_xlim(0, 102)
        ax.set_ylim(8.5, 19.5)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.set_yticks([9, 12, 15, 16, 17, 18, 19])
        ax.grid(alpha=.15)
    fig.suptitle(CASE + ': greedy evaluation on the fixed training case', fontsize=17, y=.98)
    handles = [Line2D([0],[0], color=c, marker=m, ls=l, label=f'Seed {s}') for s,c,m,l in zip((1,2,3), colors, ('o','s','^'), ('-','--','-.'))]
    handles += [Line2D([0],[0], color='#30343b', ls=':', label='Offline optimum: 19 / 24'), Line2D([0],[0], color='#888888', ls='--', label='Best rule: 15 / 24')]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5,.945), ncol=5, frameon=False, fontsize=10)
    fig.supxlabel('Charged training interactions (thousands)', y=.05)
    fig.supylabel('Orders fulfilled by deadline (out of 24)', x=.012)
    fig.text(.5,.012, 'Each line follows one seed at its recorded evaluation steps. Overlapping paths are retained. One order = 4.17 percentage points.', ha='center', fontsize=10, color='#555555')
    fig.tight_layout(rect=(.02,.075,1,.89))
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(OUT / f'CS24_seed_curves.{ext}', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
