"""Compare actual, fully settled training episodes on CS24 at a common epoch budget."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from _bootstrap import ROOT
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from data.generator import load_instance_csv
from evaluate_drl_epochs import artifact, deep_entries, roster
from result.epoch_plotting import reconstruct
from result.recording import records
from result.storage import atomic_json, digest, read_csv, replace_file, write_csv
from train_drl_epoch_controls import CASE, STUDY
from train_drl_epochs import ANCHOR, PROTOCOL, read, round_path


CONTROL_FILE = PROTOCOL.parent/'evidence/engineering/fixed_control_training_curves.zip'
GROUPS = {
    'Value and policy learning': {'dqn': 'DQN', 'ddqn': 'Double DQN', 'a2c': 'A2C', 'ppo': 'PPO'},
    'Graph and attention models': {'full': 'Previous full model', 'hgnn': 'HGNN', 'dual_attention': 'Dual attention'},
    'Component ablations': {'no_graph': 'Without graph', 'no_scenario': 'Without scenarios',
                            'no_demo': 'Without demonstrations', 'impact_only': 'Impact only'},
}
METHODS = {k for group in GROUPS.values() for k in group}
SEEDS = (1, 2, 3)
EPOCHS = 1500
ORDERS = 24
WINDOW = 50


def order_count(eta):
    value = float(eta) * ORDERS
    if not np.isfinite(value) or not 0 <= value <= ORDERS or abs(value - round(value)) > 1e-10:
        raise ValueError('Training return is inconsistent with 24 settled binary outcomes')
    return int(round(value))


def check_physical_files(raw, actual_manifest, anchor):
    episodes = set()
    instances = set()
    for event in records(raw, 'episodes'):
        if event['kind'] != 'real':
            continue
        key = event['episode_id']
        if key in episodes or len(event['initial']['status']) != ORDERS:
            raise ValueError('Duplicate or incompatible physical training episode')
        episodes.add(key)
        instances.add(event['instance'])
    verified = {}
    for key in sorted(instances):
        asset = actual_manifest['instances'][key]
        file = raw/asset['file']
        if digest(file) != asset['sha256']:
            raise ValueError(f'Corrupt recorded input shop at {file}')
        shop = load_instance_csv(file)
        physical = ('product_count', 'stage_count', 'machines_per_stage', 'proc_times',
                    'order_product', 'arrival_times', 'due_dates')
        if any(not np.array_equal(getattr(shop, k), getattr(anchor, k)) for k in physical):
            raise ValueError(f'Physical training instance differs from {CASE}')
        verified[key] = asset['sha256']
    return episodes, verified


def extract_control(entry, anchor):
    run = entry.run
    manifest = read(run/'completion_manifest.json')['files']
    checkpoint = artifact(entry)
    names = ('epochs.json', 'raw/manifest.json')
    if any(digest(run/name) != manifest[name] for name in names):
        raise ValueError(f'Control epoch inputs differ from the completion receipt at {run}')
    logged = read(run/'epochs.json')
    status = read(run/'status.json')
    raw = run/'raw'
    physical_ids, shops = check_physical_files(raw, read(raw/'manifest.json'), anchor)
    rebuilt = reconstruct(raw)
    if (logged['target'] != EPOCHS or len(logged['rows']) != EPOCHS or len(rebuilt) != EPOCHS
            or rebuilt[-1]['real_steps'] != status['real']):
        raise ValueError(f'Complete physical epoch or final step count disagrees at {run}')
    output = []
    for index, (row, original) in enumerate(zip(rebuilt, logged['rows'], strict=True), 1):
        if (row['epoch'] != index or row['episode_id'] not in physical_ids
                or any(row[k] != original[k] for k in ('epoch', 'episode_id', 'real_steps', 'eta'))):
            raise ValueError(f'Logged training epoch {index} differs from the raw order and decision streams at {run}')
        output.append((entry.method, entry.seed, index, row['episode_id'], order_count(row['eta']), row['real_steps']))
    source = dict(method=entry.method, seed=entry.seed, job=run.relative_to(ROOT).as_posix(),
                  completion_receipt=digest(run/'completion_manifest.json'), final_checkpoint=checkpoint,
                  epoch_log=manifest['epochs.json'], raw_manifest=manifest['raw/manifest.json'],
                  physical_inputs=shops, settled_epochs=EPOCHS, real_steps=status['real'])
    return output, source


def pack_controls(destination=CONTROL_FILE):
    rows = StringIO(newline='')
    writer = csv.writer(rows, lineterminator='\n')
    writer.writerow(('method', 'seed', 'epoch', 'episode_id', 'on_time', 'real_step'))
    jobs = []
    anchor = load_instance_csv(ANCHOR)
    entries = sorted((e for e in roster() if e.family == 'fixed'), key=lambda e: (e.method, e.seed))
    for entry in entries:
        data, evidence = extract_control(entry, anchor)
        writer.writerows(data)
        jobs.append(evidence)
        print(f'{len(jobs)}/{len(entries)} verified {entry.method}, seed {entry.seed}', flush=True)
    payload = rows.getvalue().encode()
    manifest = dict(format=1, case=CASE, training_case_sha256=digest(ANCHOR), orders=ORDERS, epochs=EPOCHS,
                    source_streams=['episodes', 'orders', 'decisions'], jobs=jobs,
                    csv_sha256=sha256(payload).hexdigest())
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as temp:
        working = Path(temp.name)
    try:
        with ZipFile(working, 'w') as archive:
            for name, data in (('epochs.csv', payload), ('manifest.json', json.dumps(manifest, indent=2).encode())):
                archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED, compresslevel=9)
        read_controls(working)
        replace_file(working, destination)
    finally:
        working.unlink(missing_ok=True)
    return manifest


def read_controls(source):
    with ZipFile(source) as archive:
        if sorted(archive.namelist()) != ['epochs.csv', 'manifest.json']:
            raise ValueError('Unexpected control curve archive members')
        manifest = json.loads(archive.read('manifest.json'))
        data = archive.read('epochs.csv')
    if (manifest['format'] != 1 or manifest['training_case_sha256'] != digest(ANCHOR)
            or (manifest['case'], manifest['orders'], manifest['epochs']) != (CASE, ORDERS, EPOCHS)
            or manifest['csv_sha256'] != sha256(data).hexdigest()):
        raise ValueError('Control curve evidence does not match the fixed case or logged CSV')
    expected = {(m, s) for m in METHODS for s in SEEDS}
    jobs = {(row['method'], row['seed']): row for row in manifest['jobs']}
    if jobs.keys() != expected or len(manifest['jobs']) != len(expected):
        raise ValueError('Missing or duplicate control method and seed')
    series = {k: [] for k in expected}
    previous = dict.fromkeys(expected, 0)
    ids = {k: set() for k in expected}
    for row in csv.DictReader(StringIO(data.decode())):
        key = row['method'], int(row['seed'])
        count, step, epoch = map(int, (row['on_time'], row['real_step'], row['epoch']))
        if (key not in series or epoch != len(series[key])+1 or step <= previous[key] or not 0 <= count <= ORDERS
                or not row['episode_id'].startswith('real_') or row['episode_id'] in ids[key]):
            raise ValueError('Invalid physical episode in control evidence')
        ids[key].add(row['episode_id'])
        series[key].append(count)
        previous[key] = step
    if any(len(seq) != EPOCHS or jobs[k]['settled_epochs'] != EPOCHS or previous[k] != jobs[k]['real_steps']
           for k, seq in series.items()):
        raise ValueError('Unfinished control epoch or mismatch in final physical step count')
    return series, jobs


def candidate_series(number, progress):
    rows = {}
    evidence = []
    for entry in deep_entries(number):
        run = entry.run
        seal_path = run/'complete.json'
        if seal_path.is_file():
            seal = read(seal_path)
            epoch_sha = digest(run/'epochs.csv')
            if epoch_sha != seal['files']['epochs.csv'] or seal['epoch'] != EPOCHS or seal['seed'] != entry.seed:
                raise ValueError('Sealed candidate training history changed')
            episodes = read_csv(run/'epochs.csv')
            source = dict(final_checkpoint=artifact(entry), epoch_log=epoch_sha)
            expected = EPOCHS
        elif progress:
            expected = read(run/'progress.json')['epoch']
            episodes = []
            chunks = {}
            for path in sorted((run/'batches').glob('*.json')):
                if len(episodes) >= expected:
                    break
                episodes.extend(read(path)['rows'])
                chunks[path.name] = digest(path)
            source = dict(committed_batches=chunks)
        else:
            raise ValueError(f'Unsealed candidate training job at {run}')
        scores = []
        for index, row in enumerate(episodes, 1):
            on_time = order_count(row['eta'])
            if (int(row['epoch']) != index or int(row['orders']) != ORDERS or int(row['completed']) != on_time):
                raise ValueError('Inconsistent settled candidate episode')
            scores.append(on_time)
        if len(scores) != expected or not 0 < expected <= EPOCHS:
            raise ValueError('Unaligned candidate epoch series')
        rows[entry.seed] = scores
        evidence.append(dict(seed=entry.seed, epochs=len(scores), **source))
    return rows, evidence


def aligned_means(seeds, window=WINDOW):
    if set(seeds) != set(SEEDS) or window < 1:
        raise ValueError('All three training seeds and a positive trailing window are required')
    end = min(len(series) for series in seeds.values())
    for values in seeds.values():
        v = np.asarray(values, dtype=float)
        if v.ndim != 1 or not np.isfinite(v).all() or np.any((v < 0) | (v > ORDERS) | (v != np.rint(v))):
            raise ValueError('Expected integer terminal order outcomes')
    if end < window:
        raise ValueError('Insufficient common completed epochs for the chosen rolling window')
    values = np.asarray([seeds[s][:end] for s in SEEDS], dtype=float) * (100. / ORDERS)
    means = np.mean(values, axis=0)
    smoothed = np.convolve(means, np.full(window, 1./window), mode='valid')
    return means, smoothed


def verify_comparison(root, number, checkpoints):
    """Recompute the released 12-method plot from individual complete episodes without a training directory."""
    directory = root/'curves'
    metadata = read(directory/'fixed_epoch_comparison.json')
    archive = root/'evidence/engineering/fixed_control_training_curves.zip'
    rows, jobs = read_controls(archive)
    registered = read_csv(root/'evidence/fixed_control_jobs.csv')
    from_release = {(r['method'], int(r['seed'])): r['checkpoint_sha'] for r in registered}
    expected = {k: r['final_checkpoint'] for k, r in jobs.items()}
    if (len(registered) != len(expected) or from_release != expected or metadata['controls_sha256'] != digest(archive)
            or (metadata['round'], metadata['case'], metadata['window'], metadata['equal_seed_common_prefix'])
            != (number, CASE, WINDOW, EPOCHS) or metadata['training_case_sha256'] != digest(ANCHOR)):
        raise ValueError('The curve inputs differ from the selected fixed-epoch studies')
    if [(r['seed'],r['epochs'],r['final_checkpoint']) for r in metadata['candidate_jobs']] != [
            (s, EPOCHS, checkpoints[s-1]) for s in SEEDS]:
        raise ValueError('The candidate curve does not belong to the selected final policies')
    method = f'r{number:02}'
    for s in SEEDS:
        rows[method, s] = []
    for r in read_csv(directory/'epochs.csv'):
        if int(r['round']) == number:
            series = rows[method, int(r['seed'])]
            if int(r['epoch']) != len(series)+1:
                raise ValueError('Candidate episodes are missing or reordered')
            series.append(int(r['completed']))
    summary = {m: aligned_means({s: rows[m,s] for s in SEEDS}) for m in {*METHODS,method}}
    positions = dict.fromkeys(summary, 0)
    for r in read_csv(directory/'fixed_epoch_comparison.csv'):
        m = r['method']
        if m not in summary:
            raise ValueError('Unknown training method in the exported comparison')
        means, smooth = summary[m]
        epoch = int(r['epoch'])
        if epoch != positions[m]+1 or epoch > len(means) or int(r['seeds']) != 3:
            raise ValueError('A comparison point is missing a common training epoch or seed')
        trailing = r['trailing_50_pct']
        valid_trailing = trailing == '' if epoch < WINDOW else np.isclose(float(trailing),smooth[epoch-WINDOW],rtol=0,atol=1e-10)
        if not valid_trailing or not np.isclose(float(r['episode_mean_pct']), means[epoch-1], rtol=0, atol=1e-10):
            raise ValueError('An exported comparison point disagrees with the three physical training outcomes')
        positions[m] = epoch
    if set(positions.values()) != {EPOCHS} or set(metadata['figures']) != {'csv','png','svg'} or any(
            digest(directory/f'fixed_epoch_comparison.{ext}') != h for ext,h in metadata['figures'].items()):
        raise ValueError('Incomplete or altered fixed-epoch comparison')
    return dict(methods=len(positions), points=sum(positions.values()), physical_control_epochs=len(jobs)*EPOCHS)


def comparison(number, destination, progress=False, verified_controls=None):
    controls, jobs = read_controls(CONTROL_FILE)
    if verified_controls is not None:
        weights = {(m, s): job['final_checkpoint'] for (m, s), job in jobs.items()}
        if weights != verified_controls:
            raise ValueError('Comparison curves and evaluated control policies have different final weights')
    candidate, source = candidate_series(number, progress)
    winner = f'r{number:02}'
    series = {m: {s: controls[m, s] for s in SEEDS} for m in METHODS}
    series[winner] = candidate
    traces = {m: aligned_means(sequences) for m, sequences in series.items()}
    destination.mkdir(parents=True, exist_ok=True)
    numerical = []
    for method, (means, smooth) in sorted(traces.items()):
        for i, mean in enumerate(means, 1):
            numerical.append(dict(method=method, epoch=i, seeds=3, episode_mean_pct=float(mean),
                                  trailing_50_pct='' if i < WINDOW else float(smooth[i-WINDOW])))
    name = 'fixed_epoch_comparison'
    write_csv(destination/f'{name}.csv', numerical)
    fig, axes = plt.subplots(3, 1, figsize=(9.2, 8.1), sharex=True, sharey=True)
    palette = ('#2875a0', '#c25617', '#347c53', '#876493')
    styles = ('-', '--', '-.', ':')
    for ax, (title, group) in zip(axes, GROUPS.items(), strict=True):
        for i, (method, label) in enumerate(group.items()):
            means, smooth = traces[method]
            ax.plot(np.arange(WINDOW, len(means)+1), smooth, label=label, lw=1.3, color=palette[i], ls=styles[i])
        means, smooth = traces[winner]
        ax.plot(np.arange(WINDOW, len(means)+1), smooth, label=f'Round {number} DRL', color='#1d2130', lw=2.3)
        ax.set_title(title, loc='left', fontsize=11)
        ax.set_ylabel('On-time orders (%)')
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.16)
        ax.legend(loc='upper left', bbox_to_anchor=(1.015, 1.0), fontsize=9,
                  frameon=False, borderaxespad=0, handlelength=2)
    axes[-1].set_xlabel('Completed fixed-shop training episodes (epoch)', labelpad=6)
    axes[-1].set_xlim(0, EPOCHS+10)
    axes[-1].set_xticks((0, 250, 500, 750, 1000, 1250, 1500))
    fig.suptitle(f'{CASE}  |  Training returns across methods', x=.095, y=.975, ha='left', fontsize=15)
    common = len(traces[winner][0])
    fig.text(.095, .938, f'Trailing {WINDOW} observed episodes, equal weight for each of three seeds.  '
             f'Round {number} shares epochs 1–{common:,} across all seeds.', fontsize=9, color='#424954')
    fig.subplots_adjust(top=.87, bottom=.08, left=.095, right=.74, hspace=.37)
    for ext in ('png', 'svg'):
        fig.savefig(destination/f'{name}.{ext}', dpi=175, facecolor='white')
    plt.close(fig)
    atomic_json(destination/f'{name}.json', dict(round=number, case=CASE, window=WINDOW,
                equal_seed_common_prefix=common, candidate_jobs=source, controls_sha256=digest(CONTROL_FILE),
                training_case_sha256=read(round_path(number)/'freeze.json')['training_case'],
                figures={ext: digest(destination/f'{name}.{ext}') for ext in ('png', 'svg', 'csv')}))
    return destination/f'{name}.png'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('controls', help='Reconstruct all 33 baseline training logs from terminal records')
    plot = sub.add_parser('plot', help='Draw curves at matched actual training epochs')
    plot.add_argument('--round', type=int, required=True)
    plot.add_argument('--progress', action='store_true')
    options = parser.parse_args()
    if options.action == 'controls':
        pack_controls()
        print(CONTROL_FILE, flush=True)
    else:
        folder = STUDY/('progress' if options.progress else 'comparisons')/f'r{options.round:02}'
        print(comparison(options.round, folder, options.progress), flush=True)
