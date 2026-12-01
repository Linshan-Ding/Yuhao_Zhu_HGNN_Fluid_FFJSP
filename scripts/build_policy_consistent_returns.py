"""Measure action advantages under a single frozen deployment continuation on generated training shops."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

from _bootstrap import ROOT
import numpy as np
import torch

from agent.query_dispatch import ADVISER, CHEAP, exchange_kind
from agent.tree_baseline import conservative_choice
from agent.tree_dispatch import ALTERNATIVE, ERROR, MEAN, TOTAL
from attribute_drl_dispatch import dynamic_key, terminal_count
from build_tree_corpus import population_shop
from configs.experiment import config, environment_config
from environment.env import NOT_ARRIVED
from environment.public import SchedulingEnv
from result.storage import atomic_json, digest, object_hash, replace_file, run_lock
from train_drl_epochs import STUDY, read, round_path
from tree_policy_learning import PublicMenus


DOMAIN = 90265147
DEFAULT_DIR = STUDY / 'qa/policy_consistent_returns'


def alternatives(frame, reference):
    short = int(frame[:, CHEAP].argmax())
    six = int(frame[:, ADVISER].argmax())
    sampled = int(frame[:, ALTERNATIVE].argmax())
    proposed = [short, six]
    if frame[sampled, MEAN] > 0:
        proposed.append(sampled)
    disagreements = list(dict.fromkeys(j for j in proposed if j != reference))
    by_prior = np.argsort(-frame[:, 106], kind='stable')
    near = next((int(i) for i in by_prior if i != reference
                 and frame[by_prior[0], 106] - frame[i, 106] <= .7), None)
    rivals = disagreements.copy()
    if near is not None and near not in rivals:
        rivals.append(near)
    # Also expose the strongest competing paired-mean lower estimate, even when
    # the conservative reference rejects it because one group disagrees.
    if sampled != reference and sampled not in rivals and frame[sampled, MEAN] - frame[sampled, ERROR] >= -.05:
        rivals.append(sampled)
    return rivals[:3], bool(disagreements)


def choose_roots(candidates, rng):
    counts = [i for i, c in enumerate(candidates) if c['dispute']]
    ordinary = [i for i, c in enumerate(candidates) if not c['dispute']]
    target = min(18, len(candidates))
    first = min(len(counts), max(target - len(ordinary), min(target, 14)))
    selected = list(rng.choice(counts, first, replace=False))
    selected.extend(rng.choice(ordinary, target - first, replace=False))
    return sorted(selected)


def outcomes(env):
    terminal_count(env)
    return env.order_outcome.astype(np.int8).tobytes(), env.step_count


def settle(state, action, menus, memo, *, full=False):
    branch = SchedulingEnv.from_state_dict(state)
    start = branch.step_count
    branch.step(branch.candidate_actions()[action])
    history = []
    while not branch.done:
        key = dynamic_key(branch)
        if not full and key in memo:
            outcome = memo[key]
            break
        history.append(key)
        legal = branch.candidate_actions()
        choice = 0 if len(legal) == 1 else conservative_choice(menus.get(branch.public_state())[1])
        branch.step(legal[choice])
    else:
        outcome = outcomes(branch)
    for key in history:
        if key in memo and memo[key] != outcome:
            raise ValueError('Identical physical suffixes have different order outcomes')
        memo[key] = outcome
    return np.frombuffer(outcome[0], np.int8), branch.step_count - start, outcome[1] - start


def collect(job):
    i, destination, identity = job
    folder = destination / 'shops' / f'{i:04}'
    mark = folder / 'manifest.json'
    archive = folder / 'returns.npz'
    with run_lock(folder):
        if mark.is_file():
            previous = read(mark)
            if previous['identity'] != identity or previous['sha256'] != digest(archive):
                raise ValueError(f'Existing paired outcomes differ for shop {i}')
            return previous
        torch.set_num_threads(1)
        started = time.monotonic()
        shop = population_shop(DOMAIN, i)
        cfg = environment_config(config())
        env = SchedulingEnv(shop, cfg)
        menus = PublicMenus(read(ROOT / 'configs/drl_rounds/r12.json'))
        candidates, prefix = [], []
        while not env.done:
            legal = env.candidate_actions()
            choice = 0
            prefix.append(dynamic_key(env))
            if len(legal) > 1:
                public = env.public_state()
                frame = menus.get(public)[1]
                choice = conservative_choice(frame)
                rivals, dispute = alternatives(frame, choice)
                if rivals:
                    candidates.append(dict(state=env.state_dict(), frame=frame, reference=choice, rivals=rivals,
                        relation=[exchange_kind(public.raw_actions, choice, b) for b in range(len(legal))],
                        arrived=(env.status != NOT_ARRIVED).copy(), dispute=dispute))
            env.step(legal[choice])
        baseline = outcomes(env)
        memo = dict.fromkeys(prefix, baseline)
        reference_outcomes = np.frombuffer(baseline[0], np.int8)
        picked = choose_roots(candidates, np.random.default_rng(np.random.SeedSequence([21308459, i])))
        frames, relations, bases, pairs, gains, positions, observations = [], [], [], [], [], [], []
        offsets = [0]
        realized = uncached = logical = 0
        for j in picked:
            example = candidates[j]
            frames.append(example['frame'])
            relations.extend(example['relation'])
            offsets.append(offsets[-1] + len(frames[-1]))
            bases.append(example['reference'])
            positions.append(example['state']['dynamic']['step_count'])
            arrived = example['arrived']
            for alt in example['rivals']:
                observation, used, whole = settle(example['state'], alt, menus, memo)
                realized += used
                logical += whole
                if not pairs and i % 6 == 0:
                    checked, steps, _ = settle(example['state'], alt, menus, memo, full=True)
                    if steps != whole or not np.array_equal(checked, observation):
                        raise ValueError('Independent full decision replay failed')
                    uncached += steps
                delta = observation - reference_outcomes
                pairs.append((len(frames) - 1, alt))
                gains.append((int(delta[arrived].sum()), int(delta[~arrived].sum())))
                observations.append(int(observation.sum()))
        y = np.asarray(gains, np.int16).reshape(-1, 2)
        if not np.array_equal(y.sum(1), np.asarray(observations, int) - env.n_completed):
            raise ValueError('Known and future order credits do not reconcile with the actual shop return')
        pending = folder / 'returns.partial'
        with pending.open('wb') as out:
            np.savez_compressed(out, menus=np.concatenate(frames) if frames else np.empty((0, TOTAL), np.float32),
                offset=np.asarray(offsets, np.int32), relation=np.asarray(relations, np.int8),
                base=np.asarray(bases, np.int16), pairs=np.asarray(pairs, np.int32).reshape(-1, 2), gains=y,
                positions=np.asarray(positions, np.int32), completed=np.asarray(observations, np.int16))
        replace_file(pending, archive)
        total = y.sum(1)
        meta = dict(identity=identity, shop=i, orders=shop.order_count, catalog=object_hash(shop.proc_times),
                    stream=object_hash([shop.order_product, shop.arrival_times, shop.due_dates]),
                    baseline_completed=env.n_completed, main_steps=env.step_count, eligible_roots=len(candidates),
                    observed_roots=len(frames), pairs=len(pairs), positive=int((total > 0).sum()),
                    negative=int((total < 0).sum()), metered_native_steps=menus.native_work,
                    realized_branch_steps=realized, logical_branch_steps=logical, independent_uncached_steps=uncached,
                    seconds=time.monotonic()-started, sha256=digest(archive))
        atomic_json(mark, meta)
        return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--count', type=int, default=36)
    p.add_argument('--jobs', type=int, default=3)
    p.add_argument('--out', type=Path, default=DEFAULT_DIR)
    args = p.parse_args()
    if not 1 <= args.count <= 216 or args.jobs < 1:
        p.error('Choose 1–216 generated shops and a positive process count')
    identity = dict(source=digest(__file__), reference_freeze=digest(round_path(12) / 'freeze.json'),
                    reference_selector=digest(ROOT / 'agent/tree_baseline.py'), domain=DOMAIN)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        shops = list(pool.map(collect, [(i, args.out, identity) for i in range(args.count)]))
    if len({r['stream'] for r in shops}) != len(shops):
        raise ValueError('Duplicate generated training trajectory')
    totals = {k:sum(r[k] for r in shops) for k in ('orders', 'baseline_completed', 'main_steps', 'observed_roots',
            'pairs', 'positive', 'negative', 'realized_branch_steps', 'logical_branch_steps',
            'independent_uncached_steps', 'metered_native_steps')}
    atomic_json(args.out / f'summary_{args.count}.json', dict(identity=identity, shops=shops, totals=totals))
    print(totals, flush=True)


if __name__ == '__main__':
    main()
