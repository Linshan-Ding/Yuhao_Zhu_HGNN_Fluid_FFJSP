"""Factorial development-only diagnostic of the frozen second-round policy."""
from itertools import product
import sys

from _bootstrap import ROOT
import numpy as np

from configs.experiment import config, environment_config
from result.storage import atomic_json, digest, write_csv
from run_redesign_pilot import candidate, episode, eval_dir, panel_data, read


class DiagnosticPolicy:
    def __init__(self, module, experts, cost):
        self.module = module
        self.experts = ('urgency', 'work', 'capacity') if experts else ('urgency',)
        self.cost = cost

    def act_public(self, state):
        module = self.module
        if len(state.raw_actions) == 1:
            return module.ReservationPolicy._action(state, state.raw_actions[0])
        times = np.asarray(state.instance.proc_times, dtype=np.float64)
        key = times.shape, state.instance.stage_count, times.tobytes()
        rollout = module._KnownRollout(state, module._catalog(*key), module._fluid_prices(*key))
        if not self.cost:
            rollout.pressure = 0.

        def score(raw):
            task, machine, index = raw
            first = (-1, -1) if task < 0 else (rollout.local[index], machine)
            values = sorted(rollout.evaluate(first, expert) for expert in self.experts)
            return .75*values[-1][0] + .25*values[len(values)//2][0], values[-1][1], int(task >= 0)
        return module.ReservationPolicy._action(state, max(state.raw_actions, key=score))


def main():
    parent, policy_id = candidate(2)
    module = sys.modules[type(parent).__module__]
    known = read(eval_dir(1, 'design', 'r02', 0)/'scores.json')
    cfg = environment_config(config())
    dest = ROOT/'docs/redesign-pilot/evidence/mechanisms'
    rows, summary = [], []
    for experts, cost in product((True, False), repeat=2):
        policy = DiagnosticPolicy(module, experts, cost)
        scored = []
        for (case, instance), original in zip(panel_data(1), known, strict=True):
            row, _ = episode(policy, 'design', instance, cfg)
            if case['case'] != original['case'] or (experts and cost and row['trace_sha'] != original['trace_sha']):
                raise ValueError('Diagnostic reproduction differs from the frozen policy')
            scored.append(row)
            rows.append(dict(experts=len(policy.experts), root_cost=cost, case=case['case'], cell=case['cell'],
                             completed=row['completed'], orders=row['orders'], eta=row['eta'], trace_sha=row['trace_sha']))
        matched = [(a, b) for a, b in zip(known, scored) if a['cell'] >= 0]
        delta = np.array([a['eta']-b['eta'] for a, b in matched])
        summary.append(dict(experts=len(policy.experts),root_cost=cost, eta=np.mean([b['eta'] for _,b in matched]),
                            full_lead=delta.mean(),wins=int((delta>1e-10).sum()),ties=int((abs(delta)<1e-10).sum()),
                            losses=int((delta < -1e-10).sum()),anchor=next(b['completed'] for a,b in zip(known,scored) if a['cell']<0)))
    write_csv(dest/'scores.csv', rows)
    write_csv(dest/'effects.csv', summary)
    atomic_json(dest/'manifest.json', dict(source=policy_id, protocol=digest(ROOT/'docs/redesign-pilot/mechanism-probe.md'),
                                          files={n:digest(dest/n) for n in ('scores.csv','effects.csv')}))
    print(summary)


if __name__ == '__main__':
    main()
