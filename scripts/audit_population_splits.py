"""Check the numerical shop inputs for overlap across R12 learning, development and completed confirmations."""
import argparse
from collections import defaultdict

from _bootstrap import ROOT
import numpy as np

from build_tree_corpus import population_shop
from data.generator import load_instance_csv
from intervention_learning import training_shop
from result.storage import atomic_json, digest, object_hash
import run_redesign_pilot as original
from train_drl_epochs import ANCHOR, STUDY, read, round_path


def fingerprints(shop):
    # A different shop name, absolute time origin or CSV metadata leaves all
    # three keys unchanged. The time resolution is 10^-8 simulator units.
    start = float(shop.arrival_times[0])
    arrival = np.rint((shop.arrival_times - start) * 1e8).astype(np.int64)
    due = np.rint((shop.due_dates - start) * 1e8).astype(np.int64)
    catalog = object_hash([shop.product_count, shop.stage_count, shop.machines_per_stage, shop.proc_times])
    stream = object_hash([shop.order_product, arrival, due])
    return catalog, stream, object_hash([catalog, stream])


def validate_shop(shop, reference):
    stream = object_hash([shop.order_product, shop.arrival_times, shop.due_dates])
    if (shop.order_count != reference['orders'] or object_hash(shop.proc_times) != reference['catalog']
            or ('stream' in reference and stream != reference['stream'])
            or ('arrivals' in reference and object_hash(shop.arrival_times) != reference['arrivals'])):
        raise ValueError('Generated data differ from the saved training identity')


def order_return_splits(buckets, number):
    freeze = read(round_path(number)/'freeze.json')
    spec = freeze['spec']
    if spec['architecture'] != 'reference_advantage':
        raise ValueError('Expected a registered policy with reference-continuation training')
    verified = {}
    for seed in freeze['seeds']:
        job = round_path(number)/f'seed{seed}'
        initial = job/'training_population.json'
        bank = read(initial)['shops'] if initial.is_file() else None
        batches = spec['epochs']//spec['episodes_per_batch']
        committed = read(job/'progress.json')['epoch']//12 if (job/'progress.json').is_file() else 0
        if (bank is not None and len(bank) != spec['portfolio_worlds']) or not 0 <= committed <= batches:
            raise ValueError('Incomplete or inconsistent order-return training design')
        for i in range(spec['portfolio_worlds']):
            shop = population_shop(70811903+9353*(seed+spec['population_seed_offset']),i)
            if bank is not None:
                validate_shop(shop,bank[i])
            buckets[f'r{number}_static_seed_{seed}'].append(fingerprints(shop))
        observed_pairs = 0
        for i in range(batches):
            record = read(job/'batches'/f'{i+1:04}.json') if i < committed else None
            for field,domain in (('generated',spec['generated_ppo_domain']+7919*seed),
                                 ('prospective',spec['prospective_domain']+7499*seed)):
                shop = population_shop(domain,i)
                if record is not None:
                    actual=record[field]
                    if (actual['domain'],actual['index']) != (domain,i):
                        raise ValueError('The credited trajectory uses a different training domain')
                    validate_shop(shop,actual)
                    if field=='prospective' and actual['observed_paths']:
                        observed_pairs+=1
                buckets[f'r{number}_{field}_seed_{seed}'].append(fingerprints(shop))
        verified[seed] = dict(registered_repeated_worlds=spec['portfolio_worlds'],static_ledger_available=bank is not None,
                              registered_ppo_and_prospective_worlds_each=batches,committed_ppo_worlds=committed,
                              prospective_worlds_physically_used=observed_pairs)
    return verified


def audit(through, number=12):
    assets = ROOT / 'configs/drl_rounds/assets'
    buckets = defaultdict(list)
    fixed = fingerprints(load_instance_csv(ANCHOR))
    buckets['fixed_training'].append(fixed)
    prior = read(assets / 'causal_six_population.json')
    orders = []
    for i in range(prior['training_shops']):
        rng = np.random.default_rng(np.random.SeedSequence([prior['independent_shop_seed'], i, 2741]))
        shop = training_shop(rng, i)
        buckets['demand_prior_fit'].append(fingerprints(shop))
        orders.append(shop.order_count)
    if not np.isclose(np.mean(orders), prior['mean_observed_size'], rtol=0, atol=1e-12):
        raise ValueError('Reconstructed demand prior population does not match the recorded mean size')
    first = read(assets / 'r11_paired_returns.json')
    for i, reference in enumerate(first['shops']):
        shop = training_shop(np.random.default_rng(np.random.SeedSequence([285094367, i])), i)
        validate_shop(shop, reference)
        buckets['first_return_' + reference['split']].append(fingerprints(shop))
    second = read(assets / 'r12_tree_returns.json')
    for i, reference in enumerate(second['shops']):
        shop = population_shop(83147293, i)
        validate_shop(shop, reference)
        split = 'fit' if i < second['fit_shops'] else 'tune'
        buckets['second_return_' + split].append(fingerprints(shop))
    for seed in (1, 2, 3):
        registered = read(round_path(12) / f'seed{seed}/training_population.json')['shops']
        if len(registered) != 36:
            raise ValueError('Incomplete population for a proposed scheduling policy')
        for i, reference in enumerate(registered):
            shop = population_shop(70811903 + 9353 * seed, i)
            validate_shop(shop, reference)
            buckets[f'policy_iteration_seed_{seed}'].append(fingerprints(shop))
    registered=order_return_splits(buckets,number) if number!=12 else None
    included = [1, *range(201, through + 1)]
    fixed_copies = 0
    for panel in included:
        if panel == 1:
            folder = original.STUDY / 'panels/1'
        else:
            verdict = read(STUDY / 'reports' / str(panel) / 'verdict.json')
            if verdict['selection'] != digest(STUDY / 'selections' / f'{panel}.json'):
                raise ValueError('Only previously concluded confirmation panels are eligible')
            folder = STUDY / 'panels' / str(panel)
        records = read(folder / 'manifest.json')
        if len(records) != (19 if panel == 1 else 54):
            raise ValueError('Incomplete evaluation panel')
        for item in records:
            path = folder / item['file']
            if digest(path) != item['sha']:
                raise ValueError('The evaluated scheduling data changed')
            keys = fingerprints(load_instance_csv(path))
            if panel == 1 and item['cell'] == -1:
                if keys != fixed:
                    raise ValueError('Fixed training and fixed-case evaluation differ')
                fixed_copies += 1
            else:
                buckets['development' if panel == 1 else f'confirmation_{panel}'].append(keys)
    if fixed_copies != 1:
        raise ValueError('Expected exactly one repeated fixed-case evaluation')
    hashes, totals = {}, {}
    for col, field in enumerate(('catalog', 'arrival_and_deadline_stream', 'physical_shop')):
        all_keys = [keys[col] for rows in buckets.values() for keys in rows]
        totals[field] = dict(shops=len(all_keys), distinct=len(set(all_keys)), repeats=len(all_keys) - len(set(all_keys)))
        hashes[field] = {group:object_hash(sorted(r[col] for r in rows)) for group, rows in buckets.items()}
    if totals['physical_shop']['repeats'] or totals['arrival_and_deadline_stream']['repeats']:
        raise ValueError('Study splits unexpectedly share physical scheduling data')
    result = dict(through_panel=through, fixed_training_and_evaluation_match=True,
        counts={group:len(rows) for group, rows in buckets.items()}, totals=totals, group_sha256=hashes,
        time_resolution=1e-8, audit_source=digest(__file__), demand_prior_seed=prior['independent_shop_seed'],
        scope='R12 demand prior, both return estimators, all three training portfolios, CS24, 18 development shops '
              'and only completed independent panels. Catalogs and order streams ignore IDs and absolute time origins.')
    if registered is not None:
        result['scope'] += ' Includes every registered repeated, PPO and prospective order stream in the later order-return candidate, even when no trial was admitted on a prospective shop.'
        result['verified_training_logs']=registered
    atomic_json(STUDY / 'qa' / f'r{number:02}_splits_through_{through}.json', result)
    print(result['counts'], totals, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--through-panel', type=int, required=True)
    p.add_argument('--round',type=int,default=12)
    args = p.parse_args()
    if args.through_panel < 201:
        p.error('Choose the number of a completed confirmation panel')
    audit(args.through_panel,args.round)
