"""Legacy alignment helpers for historical monitoring tables; epoch figures use epoch_plotting."""
from collections import defaultdict
import numpy as np


def aligned_curves(curves, specs):
    """Use only steps observed by every method/seed on an instance; never interpolate."""
    by_run = {s.name: {} for s in specs}
    expected = {s.name: s for s in specs}
    for row in curves:
        spec = expected.get(row['run'])
        if spec is None or (row['method'], row['instance_id'], int(row['seed'])) != (spec.method, spec.instance, spec.seed):
            raise ValueError('Unexpected curve run/seed/instance')
        step = int(row['steps'])
        if step in by_run[spec.name]:
            raise ValueError('Duplicate curve point')
        by_run[spec.name][step] = row
    if any(not rows for rows in by_run.values()):
        raise ValueError('Missing curve seed/run')
    grouped = defaultdict(list)
    for spec in specs:
        grouped[spec.instance].append(spec)
    result = []
    for instance, runs in grouped.items():
        points = sorted(set.intersection(*(set(by_run[s.name]) for s in runs)))
        if not points:
            raise ValueError('No common recorded interaction checkpoints')
        for method in dict.fromkeys(s.method for s in runs):
            selected = [s for s in runs if s.method == method]
            if len({s.seed for s in selected}) != len(selected):
                raise ValueError('Duplicate method/seed specification')
            for metric in ('greedy_eta', 'best_episode_eta'):
                for point in points:
                    values = [by_run[s.name][point][metric] for s in selected]
                    if any(v in (None, '') for v in values):
                        if metric == 'greedy_eta':
                            raise ValueError('Missing greedy evaluation')
                        continue  # A best episode may not yet exist; never shrink the seed set.
                    result.append(_summary(instance, method, metric, 'steps', point, values))
    return result


def _summary(instance, method, metric, axis, point, values):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite plot metric')
    return dict(instance_id=instance, method=method, metric=metric, axis=axis, x=point,
                mean=float(values.mean()), seed_sd=float(values.std(ddof=1)) if len(values)>1 else 0.,
                n_seeds=len(values))


def aligned_diagnostics(histories, specs):
    """Mean at actual common epochs within each method; omit unsupported end tails."""
    indexed = {}
    for spec in specs:
        rows = {}; previous = 0; accepted = 0
        for row in histories[spec.name]:
            epoch = int(row['epoch'])
            if epoch <= previous:
                raise ValueError('Duplicate or unordered training epoch')
            previous = epoch
            values = {k: row.get(k) for k in ('value_loss', 'entropy', 'kl')}
            if 'preference_steps' in row:
                accepted += row['preference_steps']
                values['accepted_preference_steps'] = accepted
            rows[epoch] = values
        if not rows:
            raise ValueError('Missing diagnostic history')
        indexed[spec.name] = rows
    grouped = defaultdict(list)
    for spec in specs:
        grouped[spec.instance, spec.method].append(spec)
    result = []
    for (instance, method), runs in grouped.items():
        points = sorted(set.intersection(*(set(indexed[s.name]) for s in runs)))
        for metric in ('value_loss', 'entropy', 'kl', 'accepted_preference_steps'):
            for point in points:
                values = [indexed[s.name][point].get(metric) for s in runs]
                if all(v is not None for v in values):
                    result.append(_summary(instance, method, metric, 'epoch', point, values))
    return result

