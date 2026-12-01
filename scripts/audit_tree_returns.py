"""Check the R12 training archive and physically settle paired dispatches without suffix-return caching."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from _bootstrap import ROOT
import numpy as np
import torch

from agent.query_dispatch import ADVISER
from agent.tree_dispatch import ALTERNATIVE, MEAN, backup_inputs, encode_tree, pack_tree
from attribute_drl_dispatch import terminal_count
from build_tree_corpus import population_shop
from configs.experiment import config, environment_config
from environment.public import SchedulingEnv
from forecast_episodes import PublicFrames
from result.storage import atomic_json, digest, object_hash
from train_drl_epochs import STUDY, read


ASSET = ROOT / 'configs/drl_rounds/assets/r12_tree_returns.npz'
# One shop per fit/tune × grid/continuous × nominal size cell, chosen by index.
RECHECK = (1, 9, 16, 20, 26, 32, 145, 151, 160, 164, 171, 177)
FIELDS = ('a', 'b', 'context', 'backup')


def settle(snapshot, first, continuation):
    env = SchedulingEnv.from_state_dict(snapshot)
    prefix_steps = env.step_count
    env.step(env.candidate_actions()[first])
    while not env.done:
        actions = env.candidate_actions()
        chosen = 0 if len(actions) == 1 else int(continuation(env.public_state())[:, 28].argmax())
        env.step(actions[chosen])
    return terminal_count(env), env.step_count - prefix_steps


def replay(job):
    shop_id, raw, folder, identity = job
    out = folder / f'{shop_id:04}.json'
    if out.is_file() and read(out)['identity'] == identity:
        return read(out)
    torch.set_num_threads(1)
    spec = read(ROOT / 'configs/drl_rounds/r12.json')
    shop = population_shop(83147293, shop_id)
    main = SchedulingEnv(shop, environment_config(config()))
    rng = np.random.default_rng(np.random.SeedSequence([31998331, shop_id]))
    continuation = PublicFrames(spec)
    mark = read(raw / f'{shop_id:04}.json')
    if (mark['catalog'] != object_hash(shop.proc_times)
            or mark['stream'] != object_hash([shop.order_product, shop.arrival_times, shop.due_dates])):
        raise ValueError(f'Generated a different shop at index {shop_id}')
    with np.load(raw / f'{shop_id:04}.npz', allow_pickle=False) as z:
        expected = {k: z[k] for k in (*FIELDS, 'y')}
    verified = []
    while not main.done:
        available = main.candidate_actions()
        chosen = 0
        if len(available) > 1:
            state = main.public_state()
            frame, _ = encode_tree(state, spec)
            base = int(frame[:, ADVISER].argmax())
            rival = int(frame[:, ALTERNATIVE].argmax())
            supported = frame[rival, MEAN] > 0
            if rival != base and (supported or rng.random() < .12):
                idx = len(verified)
                features = backup_inputs(*pack_tree([frame]))
                if any(not np.array_equal(x[0].numpy(), expected[k][idx])
                       for k, x in zip(FIELDS, features, strict=True)):
                    raise ValueError(f'Action pair or context differs at {shop_id}/{idx}')
                snapshot = main.state_dict()
                left, left_steps = settle(snapshot, base, continuation)
                right, right_steps = settle(snapshot, rival, continuation)
                if right - left != expected['y'][idx]:
                    raise ValueError(f'Terminal reward differs at {shop_id}/{idx}')
                verified.append((main.step_count, base, rival, left, right, left_steps + right_steps))
            chosen = rival if supported and shop_id % 3 != 0 and rng.random() < .4 else base
        main.step(available[chosen])
    if ((terminal_count(main), main.step_count, len(verified)) != (mark['completed'], mark['steps'], mark['rows'])
            or len(verified) != len(expected['y'])):
        raise ValueError(f'Incomplete independent settlement on shop {shop_id}')
    result = dict(identity=identity, shop=shop_id, orders=shop.order_count, main_steps=main.step_count,
                  paired_actions=len(verified), branch_steps=sum(r[-1] for r in verified),
                  full_settlements=2 * len(verified), paired_outcomes_sha256=object_hash(verified))
    atomic_json(out, result)
    return result


def audit(raw, jobs):
    meta = read(ASSET.with_suffix('.json'))
    if meta['sha256'] != digest(ASSET):
        raise ValueError('Training asset digest differs')
    with np.load(ASSET, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    streams = set()
    offset = 0
    for i, mark in enumerate(meta['shops']):
        name = raw / f'{i:04}.npz'
        if (read(name.with_suffix('.json')) != mark or digest(name) != mark['sha256'] or mark['shop'] != i
                or mark['stream'] in streams or arrays['sizes'][i] != mark['orders']):
            raise ValueError(f'Changed or duplicated raw training shop {i}')
        streams.add(mark['stream'])
        end = offset + mark['rows']
        with np.load(name, allow_pickle=False) as local:
            if (not np.all(arrays['shop'][offset:end] == i)
                    or any(not np.array_equal(arrays[k][offset:end], local[k]) for k in (*FIELDS, 'y'))):
                raise ValueError(f'Packed data differ from raw data in shop {i}')
        offset = end
    if len(streams) != 180 or offset != len(arrays['y']) or offset != meta['rows']:
        raise ValueError('Incomplete training archive')
    folder = STUDY / 'qa/tree_corpus_audit'
    folder.mkdir(parents=True, exist_ok=True)
    identity = dict(asset=digest(ASSET), audit=digest(__file__), generator=digest(ROOT / 'scripts/build_tree_corpus.py'))
    with ProcessPoolExecutor(max_workers=jobs) as workers:
        receipts = list(workers.map(replay, [(i, raw, folder, identity) for i in RECHECK]))
    y = arrays['y']
    split = {}
    for label, mask in (('fit', arrays['shop'] < 144), ('tune', arrays['shop'] >= 144)):
        sample = y[mask]
        split[label] = dict(positive=int((sample > 0).sum()), tied=int((sample == 0).sum()),
                            negative=int((sample < 0).sum()), order_gain=int(sample.sum()))
    out = dict(identity=identity, packed_shops=len(streams), packed_pairs=offset, fit_and_tune=split,
               observed_collection_main_steps=meta['real_main_steps'], observed_collection_branch_steps=meta['real_branch_steps'],
               metered_native_backup_steps=sum(s['native_backup_steps'] for s in meta['shops']),
               audit_shops=len(receipts), uncached_paired_actions=sum(r['paired_actions'] for r in receipts),
               uncached_full_settlements=sum(r['full_settlements'] for r in receipts),
               uncached_branch_steps=sum(r['branch_steps'] for r in receipts), receipts=receipts)
    atomic_json(folder / 'audit.json', out)
    print({k: v for k, v in out.items() if k not in ('identity', 'receipts')}, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw', type=Path, default=STUDY / 'qa/tree_corpus/raw')
    p.add_argument('--jobs', type=int, default=3)
    args = p.parse_args()
    if args.jobs < 1:
        p.error('Select a positive process count')
    audit(args.raw, args.jobs)
