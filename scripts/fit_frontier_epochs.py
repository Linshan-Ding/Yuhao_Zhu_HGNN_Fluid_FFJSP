"""Train the frontier actor on complete shop episodes and paired public-model counterfactuals."""
import argparse
from collections import OrderedDict
from pathlib import Path
import time

from _bootstrap import ROOT
import numpy as np
import torch

from agent.dispatch_actor_critic import action_batch
from agent.frontier_actor import FrontierActorCritic
from agent.recourse_features import encode_public, public_catalog
from agent.recourse_scenarios import paired_futures
from configs.experiment import config, environment_config
from data.generator import load_instance_csv
from fit_recourse_epochs import paired_targets, update
from result.provenance import source_hash
from result.storage import atomic_json, atomic_torch_save, digest, object_hash, run_lock, write_csv
from train_drl_epochs import ANCHOR, CASE, PROTOCOL, learning_batch, light, read, rollout, round_path


def freeze(number):
    config_file = ROOT / f'configs/drl_rounds/r{number:02}.json'
    spec = read(config_file)
    if number != spec['round'] or spec['epochs'] != config()['instance_study']['epochs']:
        raise ValueError('Incorrect fixed-case episode budget')
    sources = {Path(__file__), config_file, PROTOCOL}
    for pattern in ('agent/recourse*', 'agent/event_frontier*', 'agent/frontier_actor.py',
                    'agent/dispatch_actor_critic.py', 'agent/dispatch_redesign.py',
                    'scripts/train_drl_epochs.py', 'scripts/fit_recourse_epochs.py'):
        sources.update(p for p in ROOT.glob(pattern) if p.suffix in ('.py', '.cpp', '.h'))
    if ROOT/'agent/event_frontier.py' not in sources:
        raise ValueError('Missing public event encoder')
    ident = dict(spec=spec, files={p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(sources)},
                 environment=source_hash(), training_case=digest(ANCHOR), seeds=[1, 2, 3])
    root = round_path(number)
    with run_lock(root):
        marker = root/'freeze.json'
        if marker.exists() and read(marker) != ident:
            raise ValueError('Use another round for changed training inputs')
        for p in sources:
            archived = root/'source'/p.relative_to(ROOT)
            archived.parent.mkdir(parents=True, exist_ok=True)
            if archived.exists() and digest(archived) != digest(p):
                raise ValueError(f'Corrupt archived source: {archived}')
            if not archived.exists():
                archived.write_bytes(p.read_bytes())
        atomic_json(marker, ident)
    return ident


class FrontierFrames:
    def __init__(self):
        from agent.event_frontier import encode_frontier
        self.encode = encode_frontier
        self.cache = OrderedDict()
        self.states = {}

    def __call__(self, state):
        key = (state.now, state.raw_actions, state.original_ids.tobytes(), state.status.tobytes(),
               state.stage.tobytes(), state.machine_free.tobytes(), state.machine_busy.tobytes(),
               state.machine_busy_time.tobytes(), state.outcomes.tobytes())
        if key not in self.cache:
            features = self.encode(state)
            if not np.isfinite(features).all():
                raise ValueError('Nonfinite public frontier')
            self.cache[key] = features
            if len(self.cache) > 18000:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        self.states.setdefault(key, (state, self.cache[key]))
        return self.cache[key]


@torch.no_grad()
def augment_queries(frames, model, rng, spec):
    """Find additional contested decisions after a hypothetical order has actually appeared."""
    actual = list(frames.states.values())
    frames.states.clear()
    n = min(spec['imagined_roots'], len(actual))
    synthetic, steps = [], 0
    for i in rng.choice(len(actual), n, replace=False):
        state, _ = actual[int(i)]
        draws = paired_futures(state, public_catalog(state))
        enabled = np.flatnonzero(draws.count)
        if not len(enabled):
            continue
        k = int(rng.choice(enabled)); count = int(draws.count[k])
        branch = state.fork(draws.product[k, :count], state.now + draws.arrival[k, :count],
                            state.now + draws.due[k, :count])
        index = int(rng.integers(len(state.raw_actions)))
        branch.step(state.raw_actions[index]); steps += 1
        for _ in range(18):
            if branch.done:
                break
            child = branch.public_state()
            if len(child.raw_actions) > 1 and len(child.status) > len(state.status):
                # These states have different observed arrivals from the fixed case. They
                # must never use the cache keyed to the single real training order stream.
                synthetic.append((child, frames.encode(child)))
                break
            choice = 0
            if len(child.raw_actions) > 1:
                x, mask = action_batch([encode_public(child, 1)])
                choice = int(model.local_logits(x, mask)[0].argmax())
            branch.step(child.raw_actions[choice]); steps += 1
    count = min(len(actual), spec['query_states'] - len(synthetic))
    real = [actual[int(i)] for i in rng.choice(len(actual), count, replace=False)]
    frames.states.update(enumerate(real + synthetic))
    return len(synthetic), steps


def train(number, seed):
    root = round_path(number); identity = read(root/'freeze.json'); spec = identity['spec']
    if (any(digest(ROOT/p) != h for p, h in identity['files'].items()) or seed not in identity['seeds']
            or source_hash() != identity['environment'] or digest(ANCHOR) != identity['training_case']):
        raise ValueError('Frozen training identity changed')
    run = root/f'seed{seed}'
    with run_lock(run):
        marker = run/'complete.json'
        if marker.exists():
            seal = read(marker)
            if seal['identity'] != object_hash(identity) or any(digest(run/p) != h for p, h in seal['files'].items()):
                raise ValueError('Training evidence changed')
            return
        torch.set_num_threads(1); torch.use_deterministic_algorithms(True); torch.manual_seed(seed)
        rng = np.random.default_rng(np.random.SeedSequence([seed, 20261127]))
        brng = np.random.default_rng(np.random.SeedSequence([seed, 20261127, number]))
        inst = load_instance_csv(ANCHOR, tier='train', instance_id=CASE); cfg = environment_config(config())
        model = FrontierActorCritic(spec); opt = torch.optim.Adam(model.parameters(), lr=spec['learning_rate'])
        frames = FrontierFrames(); epoch = batch_num = steps = imagined = 0; elapsed = 0.; elite = None; memory = []
        last = run/'checkpoint_last.pt'
        if last.exists():
            saved = torch.load(last, weights_only=False, map_location='cpu')
            if saved['identity'] != object_hash(identity) or saved['seed'] != seed:
                raise ValueError('Incompatible recovery checkpoint')
            model.load_state_dict(saved['model']); opt.load_state_dict(saved['optimizer'])
            epoch, batch_num, steps, imagined, elite, memory, elapsed = (
                saved[k] for k in ('epoch', 'batch_no', 'steps', 'imagined', 'elite', 'memory', 'seconds'))
            rng.bit_generator.state = saved['rng']; brng.bit_generator.state = saved['branch_rng']
            torch.set_rng_state(saved['torch_rng'])
        else:
            atomic_torch_save(light(model, seed, 0, identity), run/'checkpoint_initial.pt')
        start = time.monotonic()
        while epoch < spec['epochs']:
            n = min(spec['episodes_per_batch'], spec['epochs'] - epoch)
            frac = epoch / (spec['epochs'] - n)
            temp = (1-frac)*spec['temperature_start'] + frac*spec['temperature_end']
            eps = (1-frac)*spec['epsilon_start'] + frac*spec['epsilon_end']
            traces, rows = rollout(model, frames, inst, cfg, n, temp, eps, rng)
            for i, (trace, row) in enumerate(zip(traces, rows)):
                row.update(epoch=epoch+i+1, decisions=len(trace))
                if trace and (elite is None or row['completed'] > elite['completed']):
                    elite = dict(completed=row['completed'], frames=[r[0] for r in trace],
                                 actions=[r[1] for r in trace], found_epoch=row['epoch'])
            augmented, walk_steps = augment_queries(frames, model, brng, spec)
            pairs, paired_steps = paired_targets(model, frames, brng, spec)
            replay = [memory[int(i)] for i in brng.choice(len(memory), min(len(memory), spec['query_replay']), replace=False)]
            memory = (memory + pairs)[-256:]
            batch = learning_batch(traces, [r['completed'] for r in rows], spec)
            diag = update(model, opt, batch, elite, pairs + replay, spec, rng, temp, eps, frac)
            batch_num += 1; epoch += n; steps += sum(r['steps'] for r in rows); imagined += walk_steps + paired_steps
            seconds = elapsed + time.monotonic()-start
            diag.update(epoch=epoch, batch=batch_num, steps=steps, imagined_steps=imagined, branch_steps=walk_steps+paired_steps,
                        walk_steps=walk_steps, imagined_queries=augmented, queries=len(pairs), replayed_pairs=len(replay),
                        nonzero_pairs=sum(abs(r[3])>1e-6 for r in pairs), temperature=temp, epsilon=eps,
                        elite_completed=elite['completed'], elite_found=elite['found_epoch'],
                        episode_eta=np.mean([r['eta'] for r in rows]), seconds=seconds)
            atomic_json(run/'batches'/f'{batch_num:04}.json', dict(rows=rows, update=diag))
            saved = light(model, seed, epoch, identity)
            saved.update(optimizer=opt.state_dict(), rng=rng.bit_generator.state, branch_rng=brng.bit_generator.state,
                         torch_rng=torch.get_rng_state(), batch_no=batch_num, steps=steps, imagined=imagined,
                         elite=elite, memory=memory, seconds=seconds)
            atomic_torch_save(saved, last)
            atomic_json(run/'progress.json', dict(epoch=epoch, batch=batch_num, steps=steps, imagined=imagined,
                        elite=elite['completed'], episode_eta=diag['episode_eta'], seconds=seconds))
            if batch_num % 10 == 0 or epoch == spec['epochs']:
                print(f'round={number} seed={seed} epoch={epoch} eta={diag["episode_eta"]:.3f} best={elite["completed"]}', flush=True)
        rows, updates, files = [], [], []
        for b in range(1, batch_num+1):
            name = f'batches/{b:04}.json'; part = read(run/name); files.append(name)
            rows.extend({k:v for k,v in r.items() if k!='actions'} for r in part['rows'])
            updates.append(part['update'])
        if [r['epoch'] for r in rows] != list(range(1, spec['epochs']+1)):
            raise ValueError('Incomplete episode histories')
        write_csv(run/'epochs.csv', rows); write_csv(run/'updates.csv', updates)
        atomic_torch_save(light(model, seed, epoch, identity), run/'checkpoint_final.pt')
        files.extend(('checkpoint_initial.pt', 'checkpoint_final.pt', 'epochs.csv', 'updates.csv'))
        atomic_json(marker, dict(identity=object_hash(identity), seed=seed, epoch=epoch, steps=steps,
                    imagined_steps=imagined, optimizer_steps=sum(r['optimizer_steps'] for r in updates),
                    seconds=updates[-1]['seconds'], files={p:digest(run/p) for p in files}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('freeze', 'train'))
    parser.add_argument('--round', type=int, required=True)
    parser.add_argument('--seed', type=int, choices=(1, 2, 3))
    args = parser.parse_args()
    if args.action == 'freeze':
        print('Round identity:', object_hash(freeze(args.round)))
    elif args.seed is None:
        parser.error('training requires a seed')
    else:
        train(args.round, args.seed)
