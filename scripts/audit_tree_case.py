"""Replay the first retained 19-order policy of each seed and locate the changed customer orders."""
import argparse

from _bootstrap import ROOT
import numpy as np

from agent.tree_baseline import conservative_choice
from attribute_drl_dispatch import terminal_count
from configs.experiment import config, environment_config
from data.generator import load_instance_csv
from environment.public import SchedulingEnv
from result.storage import atomic_json, digest, object_hash
from train_drl_epochs import ANCHOR, CASE, read, round_path
from tree_policy_learning import PublicMenus


def replay(shop, cfg, row):
    env = SchedulingEnv(shop, cfg)
    for move in row['actions']:
        action = tuple(move)
        if env.done or action not in env.candidate_actions():
            raise ValueError(f"Illegal dispatch in epoch {row['epoch']}")
        env.step(action)
    if (not env.done or env.truncated or np.any(env.order_outcome < 0) or env.step_count != row['steps']
            or env.n_completed != int(env.order_outcome.sum()) or env.n_completed != row['completed']):
        raise ValueError(f"Final order outcomes disagree with epoch {row['epoch']}")
    return env.order_outcome.astype(int)


def describe(action, shop):
    task, machine, order = action
    if task < 0:
        return dict(kind='wait')
    return dict(kind='dispatch', order=order+1, product=int(shop.order_product[order])+1,
                stage=task % shop.stage_count + 1, machine=machine+1)


def single_dispatch(branch, first, menus):
    env = SchedulingEnv.from_state_dict(branch.state_dict())
    actions = [tuple(first)]
    env.step(actions[0])
    while not env.done:
        legal = env.candidate_actions()
        pick = 0 if len(legal) == 1 else conservative_choice(menus.get(env.public_state())[1])
        actions.append(legal[pick])
        env.step(legal[pick])
    return dict(completed=terminal_count(env), fulfilled=(np.flatnonzero(env.order_outcome == 1)+1).tolist(),
                trace_sha256=object_hash(actions), suffix_steps=len(actions))


def first_transition(root, seed, shop, cfg, spec):
    files = sorted((root / f'seed{seed}' / 'batches').glob('*.json'))
    for path in files:
        batch = read(path)
        reference = next(r for r in batch['rows'] if r['role'] == 'greedy_reference')
        changed = next((p for p in batch['proposals'] if p['accepted'] and p['observed'] == 19
                        and p['previous'] < 19), None)
        if changed is None:
            continue
        new = next(r for r in batch['rows'] if r['role'] == changed['role'])
        old_out, new_out = replay(shop, cfg, reference), replay(shop, cfg, new)
        divergence = next(i for i,(a,b) in enumerate(zip(reference['actions'],new['actions'])) if a != b)
        branch = SchedulingEnv(shop, cfg)
        for a in reference['actions'][:divergence]:
            branch.step(tuple(a))
        state = branch.public_state()
        seen = set(state.original_ids.tolist())
        def choices(row):
            if tuple(row['actions'][divergence]) not in branch.candidate_actions():
                raise ValueError('Both policies must act legally at the first shared decision')
            return describe(row['actions'][divergence],shop)
        changes = [dict(order=i+1, product=int(shop.order_product[i])+1, arrival=float(shop.arrival_times[i]),
                        due=float(shop.due_dates[i]), visible_at_first_difference=i in seen,
                        previous=int(old_out[i]), trained=int(new_out[i]))
                   for i in range(shop.order_count) if old_out[i] != new_out[i]]
        delta = sum(r['trained']-r['previous'] for r in changes)
        if delta != new['completed']-reference['completed']:
            raise ValueError('The order-by-order gain fails to reconcile with the training curve')
        menus = PublicMenus(spec)
        first_old = single_dispatch(branch, reference['actions'][divergence], menus)
        first_new = single_dispatch(branch, new['actions'][divergence], menus)
        isolated = dict(continuation='same conservative 16-scenario public policy for both arms',
                        previous=first_old, trained=first_new, native_steps=menus.native_work,
                        net_orders=first_new['completed']-first_old['completed'])
        return dict(seed=seed, input=path.relative_to(ROOT).as_posix(), input_sha256=digest(path),
                    reference_epoch=reference['epoch'], candidate_epoch=new['epoch'],
                    proposal_role=changed['role'], retained_sha256=changed['retained_sha'],
                    previous_completed=reference['completed'], trained_completed=new['completed'],
                    previous_steps=reference['steps'], trained_steps=new['steps'],
                    previous_trace=object_hash(reference['actions']), trained_trace=object_hash(new['actions']),
                    source_witness=changed['witness'], reproduces_witness=(object_hash(new['actions']) == changed['witness']),
                    shared_prefix_decisions=divergence, time_at_first_difference=state.now,
                    orders_visible=len(seen), legal_actions=len(state.raw_actions),
                    previous_first_choice=choices(reference), trained_first_choice=choices(new),
                    net_orders=delta, changed_orders=changes, isolated_first_dispatch=isolated)
    return None


def run(number):
    root = round_path(number)
    frozen = read(root / 'freeze.json')
    if frozen['spec']['architecture'] != 'population_tree' or frozen['training_case'] != digest(ANCHOR):
        raise ValueError('The fixed case or policy architecture differs from the experiment')
    shop = load_instance_csv(ANCHOR, tier='audit', instance_id=CASE)
    cfg = environment_config(config())
    transitions = [first_transition(root,s,shop,cfg,frozen['spec']) for s in frozen['seeds']]
    found = [r for r in transitions if r is not None]
    record = dict(round=number, case=CASE, case_sha256=digest(ANCHOR), source_sha256=digest(__file__),
                  criterion='first accepted candidate reaching 19 on-time orders within each training seed',
                  indexing='Printed orders, products, stages, and machines are one-based.',
                  transitions=found, scope='Matched complete realized training schedules on one fixed shop. '
                  'Changes reflect the entire sequence of decisions after the first disagreement.')
    destination = ROOT / 'docs/drl-epoch-pilot/evidence/engineering' / f'r{number:02}_fixed_training_transitions.json'
    atomic_json(destination, record)
    print([(r['seed'],r['candidate_epoch'],r['net_orders'],
            [(a['order'],a['trained']-a['previous']) for a in r['changed_orders']]) for r in found],flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--round',type=int,default=12)
    run(p.parse_args().round)
