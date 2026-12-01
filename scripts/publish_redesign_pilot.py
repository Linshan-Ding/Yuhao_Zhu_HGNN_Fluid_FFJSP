"""Package the audited pilot and time policies on the same public decision states."""
import argparse
from collections import defaultdict
import inspect
import json
from pathlib import Path
import time

from _bootstrap import ROOT
import numpy as np
import torch

from agent.observation import observe
from agent.rules import RulePolicy
from configs.experiment import config, environment_config
from environment.interfaces import Dispatch, Wait
from environment.public import SchedulingEnv
from result.evaluation import infer, load_policy
from result.provenance import runtime_info
from result.storage import atomic_json, digest, object_hash, read_csv, write_csv
from compare_redesign_pilot import export_report
from run_redesign_pilot import (PROTOCOL, STUDY, candidate, controls, eval_dir, panel_data,
                                read, round_root)


def reference_states(panel):
    path = eval_dir(panel, 'rule', 'SPT-mixed', 0)/'actions.jsonl'
    traces = {r['case']: r['trace'] for r in map(json.loads, path.read_text(encoding='utf-8').splitlines())}
    for row, case in panel_data(panel):
        env = SchedulingEnv(case, environment_config(config()))
        states = []
        for record in traces[row['case']]:
            if len(env.candidate_actions()) >= 2:
                states.append(env.public_state())
            action = record['action']
            env.step(Dispatch(**action) if action else Wait())
        if not env.done or env.truncated or not states:
            raise ValueError(f'Incomplete contested-state panel: {row["case"]}')
        indices = sorted({int(q*(len(states)-1)) for q in (.2, .5, .8)})
        yield row['case'], [states[i] for i in indices]


def time_shared(summary, results):
    panel, number = summary['panel'], summary['round']
    selected, _ = candidate(number)
    policy_set = [(f'design/r{number:02}', selected, True)]
    roster = {k:(p,s) for k,p,s in controls('all')}
    for family in ('matched','archive','rule'):
        strongest = max((r for r in results if r['family'] == family), key=lambda r:float(r['eta']))
        name, seed = strongest['method'], 0 if family=='rule' else 1
        run, spec = roster[family, name, seed]
        policy = RulePolicy(name) if spec is None else load_policy(run/spec.final_checkpoint, spec)[0]
        policy_set.append((f'{family}/{name}', policy, False))
    samples = defaultdict(list)
    first_per_case = defaultdict(list)
    for ci, (_, states) in enumerate(reference_states(panel)):
        for ri in range(6):
            # First pass primes both the public catalog LP and learned kernels per case.
            for si, state in enumerate(states):
                for k in range(len(policy_set)):
                    name, policy, design = policy_set[(ci+si+ri+k) % len(policy_set)]
                    start = time.perf_counter_ns()
                    if design:
                        policy.act_public(state)
                    else:
                        infer(policy, observe(state))
                    ms = (time.perf_counter_ns()-start)*1e-6
                    if ri:
                        samples[name].append(ms)
                    elif si == 0:
                        first_per_case[name].append(ms)
    return [dict(policy=name, samples=len(values), mean_ms=np.mean(values), p50_ms=np.median(values),
                 p95_ms=np.quantile(values,.95), first_cases=len(first_per_case[name]),
                 first_state_mean_ms=np.mean(first_per_case[name]),
                 first_state_p95_ms=np.quantile(first_per_case[name],.95)) for name,values in samples.items()]


def make_figure(dest, effects, cases, picked, strongest):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    colors = dict(matched='#246393', archive='#877136', rule='#4B8869')
    labels = dict(matched='Short-trained', archive='CS24-trained', rule='Rule')
    ref = sorted((r for r in effects if r['family'] != 'design'), key=lambda r:float(r['lead']))
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.4, 7.8), gridspec_kw={'width_ratios':[1.35, 1]})
    for y, r in enumerate(ref):
        mean, lo, hi = [100*float(r[k]) for k in ('lead','ci_lo','ci_hi')]
        color = colors[r['family']]
        left.hlines(y, lo, hi, color=color, linewidth=1.4)
        left.plot(mean,y,'o',color=color,ms=4.7)
    left.axvline(0, color='#747B80', lw=.8)
    left.set(yticks=range(len(ref)), yticklabels=[f'{labels[r["family"]]} · {r["method"]}' for r in ref],
             xlabel='Fulfillment-rate advantage (percentage points)', title='A    Paired differences on 54 cases')
    left.invert_yaxis()
    rates = defaultdict(list)
    for r in cases:
        rates[(r['family'],r['method'],r['case'])].append(float(r['eta']))
    groups = set()
    for r in cases:
        if (r['family'],r['method']) != ('design',picked):
            continue
        case, n = r['case'], int(r['orders'])
        x = 100*np.mean(rates[(*strongest,case)])
        y = 100*float(r['eta'])
        color, marker = {24:('#4F80AC','o'),48:('#AB6E37','s'),96:('#359082','^')}[n]
        right.scatter(x,y,s=38,alpha=.72,marker=marker,color=color,edgecolor='white',linewidth=.45,
                      label=f'{n} orders' if n not in groups else None)
        groups.add(n)
    right.plot([0,100],[0,100],ls='--',lw=1,color='#6A7176')
    right.set(xlim=(0,101),ylim=(0,101),aspect='equal',xlabel=f'{labels[strongest[0]]} {strongest[1]} (%)',
              ylabel='Selected dispatch policy (%)',title='B    Each point is one case')
    right.legend(frameon=False,fontsize=9,loc='lower right')
    for ax in (left,right):
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='x',alpha=.2)
        ax.set_axisbelow(True)
        ax.title.set_fontsize(12)
    fig.tight_layout(pad=1.3)
    fig.savefig(dest, dpi=160, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel',type=int,default=101)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    summary = export_report(args.panel)
    src = STUDY/'reports'/str(args.panel)
    dest = PROTOCOL.parent/'evidence'/str(args.panel)
    dest.mkdir(parents=True,exist_ok=True)
    for name in (*summary['files'],'summary.json'):
        (dest/name).write_bytes((src/name).read_bytes())
    (dest/'selection.json').write_bytes((STUDY/'selections'/f'{args.panel}.json').read_bytes())
    for panel in (1,args.panel):
        (dest/f'panel_{panel}_cases.json').write_bytes((STUDY/'panels'/str(panel)/'manifest.json').read_bytes())
    times = src/'shared_latency.csv'
    seal = src/'shared_latency.json'
    results = read_csv(src/f'panel_{args.panel}_effects.csv')
    identity = dict(selection=summary['selection_sha'], scores=summary['files'][f'panel_{args.panel}_scores.csv'],
                    reference=digest(eval_dir(args.panel,'rule','SPT-mixed',0)/'actions.jsonl'),
                    timer=object_hash([inspect.getsource(reference_states),inspect.getsource(time_shared)]))
    if seal.is_file():
        previous = read(seal)
        if previous['identity'] != identity or digest(times) != previous['csv']:
            raise ValueError('Shared-state timing identity or output changed')
    else:
        write_csv(times, time_shared(summary,results))
        atomic_json(seal,dict(identity=identity,csv=digest(times)))
    (dest/times.name).write_bytes(times.read_bytes())
    (dest/seal.name).write_bytes(seal.read_bytes())
    chosen = f'r{summary["round"]:02}'
    make_figure(dest/'comparison.png',results,read_csv(src/f'panel_{args.panel}_scores.csv'),chosen,
                tuple(summary['strongest'][k] for k in ('family','method')))
    training = []
    for key, path, spec in controls('matched'):
        row = read(path/'status.json')
        if row['steps'] != spec.budget or row['real']+row['scenario']+row['demonstration']+row['lost'] != row['steps']:
            raise ValueError(f'Unbalanced training account: {spec.name}')
        training.append(dict(**row, final_sha=digest(path/spec.final_checkpoint)))
    write_csv(dest/'training.csv',training)
    atomic_json(dest/'runtime.json',runtime_info())
    sources = [Path(__file__),ROOT/'scripts/compare_redesign_pilot.py',ROOT/'scripts/run_redesign_pilot.py',
               ROOT/'scripts/train_redesign_controls.py',PROTOCOL]
    manifest = dict(round=summary['round'],confirmation_panel=args.panel,
                    selected_source=read(round_root(summary['round'])/'freeze.json')['policy'],
                    files={p.name:digest(p) for p in sorted(dest.iterdir()) if p.is_file() and p.name != 'manifest.json'},
                    sources={p.name:digest(p) for p in sources})
    atomic_json(dest/'manifest.json',manifest)
    print(dest, summary['passed'], summary['strongest']['method'], flush=True)


if __name__ == '__main__':
    main()
