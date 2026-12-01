"""Pack only the original 288 fitting shops for forecast-return supervision."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from agent.forecast_value import DEFAULT_ASSET, FORECAST_NAMES, input_query_rows


SOURCE = ROOT/'result/drl_epoch_pilot/qa/information_relaxation_lab'
SOURCE_HASH = (
    'fa4c63fffc7c76cc6154c479057895dbd2c9a5f097a9655c67b6f9ef8976b2ac',
    'cf9f0987da1665e43ae7330ccecf627136adad569d848fcec0f4c8b079e59beb',
    '72924d87a0d79d18093cac33df5751c2f39fbfad1a2bddef87e36cff655b804c',
    '165ffaa29a384c9db15d6b1adef62b8cd81f77b63cd5fe7a5ab32d11acb674fc',
)


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fitting_groups():
    """The original within-cell partition, independent of frames and outcomes."""
    rng = np.random.default_rng(380415)
    return sorted(int(g) for cell in range(18) for g in rng.permutation(np.arange(cell,432,18))[:16])


def build(source=SOURCE, target=DEFAULT_ASSET):
    source,target = Path(source),Path(target)
    fit = set(fitting_groups())
    records = []
    source_steps = Counter()
    fit_steps = 0
    file_hashes = {}
    for shard,expected in enumerate(SOURCE_HASH):
        name = f'gap_{shard}_4'
        archive = source/(name+'.npz')
        meta_file = source/(name+'.json')
        meta = json.loads(meta_file.read_text(encoding='utf-8'))
        digest = checksum(archive)
        if digest!=expected or meta['sha256']!=expected:
            raise ValueError(f'Source hash mismatch for {name}')
        file_hashes[archive.name] = digest
        file_hashes[meta_file.name] = checksum(meta_file)
        source_steps.update(meta['work'])
        fit_steps += sum(row['real_probe_steps'] for row in meta['shops'] if row['group'] in fit)
        with np.load(archive,allow_pickle=False) as data:
            groups,offsets,qo = data['group'],data['offsets'],data['counts']
            frames,positions = data['frames'],data['positions']
            causal,hind = data['causal'],data['hindsight']
            for i in np.flatnonzero(np.isin(groups,list(fit))):
                lo,hi = offsets[i:i+2]
                q,r = qo[i:i+2]
                x = frames[:,lo:hi]
                ids = positions[q:r]
                c,h = causal[q:r],hind[q:r]
                if (x.shape!=(2,hi-lo,len(FORECAST_NAMES)) or len(np.unique(ids))!=len(ids)
                        or np.any(ids<0) or np.any(ids>=hi-lo) or c.shape!=(len(ids),16)
                        or h.shape!=c.shape or not np.all(np.isfinite(x))
                        or not np.all(x[:,:,51].sum(axis=1)==1)
                        or not np.all(x[:,ids[0],51]==1) or np.any(c[0]) or np.any(h[0])):
                    raise ValueError('Invalid training root, proposal or terminal counts')
                for half in range(2):
                    if not set(input_query_rows(x[half])).issubset(ids):
                        raise ValueError('Missing a proposal guaranteed by the input-only sampling rule')
                    # This compares the same hypothetical schedules that made
                    # the input. Loader labels always use the OTHER half.
                    np.testing.assert_array_equal(x[half,ids,35],h[:,8*half:8*(half+1)].mean(1))
                records.append((int(groups[i]),int(i),x,ids,c,h))
    records.sort(key=lambda row:(row[0],row[1]))
    groups = np.asarray([r[0] for r in records],dtype=np.int32)
    if set(groups)!=fit or len(fit)!=288:
        raise ValueError('Every original fitting shop must contribute training states')
    def halves(index):
        a = np.concatenate([r[index] for r in records])
        if np.max(np.abs(a))>np.iinfo(np.int16).max:
            raise ValueError('A terminal-count margin exceeds the portable integer range')
        return a.reshape(-1,2,8).transpose(1,0,2).astype(np.int16)
    arr = dict(frames=np.concatenate([r[2] for r in records],axis=1),
               offsets=np.cumsum([0,*[r[2].shape[1] for r in records]],dtype=np.int32),
               query_offsets=np.cumsum([0,*[len(r[3]) for r in records]],dtype=np.int32),
               positions=np.concatenate([r[3] for r in records]).astype(np.int32),
               causal=halves(4),hindsight=halves(5),group=groups,
               source_record=np.asarray([r[1] for r in records],dtype=np.int32))
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent,suffix='.npz',delete=False) as f:
        temporary = Path(f.name)
    try:
        np.savez_compressed(temporary,**arr)
        os.replace(temporary,target)
    finally:
        temporary.unlink(missing_ok=True)
    state_count=len(records)
    recorded=2*(len(arr['positions'])-state_count)
    neutral=sum(len(input_query_rows(x))-1 for rec in records for x in rec[2])
    excluded=432-len(fit)
    code=[Path(__file__).resolve(),ROOT/'agent/forecast_value.py',ROOT/'agent/forecast_value_kernel.cpp',
          ROOT/'agent/belief_beam.py',ROOT/'agent/belief_beam_kernel.cpp',ROOT/'agent/recourse_kernel.cpp',
          ROOT/'agent/paired_option_value.py',ROOT/'agent/closed_return.py',ROOT/'agent/closed_return_kernel.cpp']
    source_code=('probe.py','lookahead.cpp','collect.py','learn.py')
    manifest=dict(schema='forecast-return-corpus-1',asset_sha256=checksum(target),
        source_sha256=file_hashes,source_code_sha256={n:checksum(source/n) for n in source_code},
        code_sha256={p.relative_to(ROOT).as_posix():checksum(p) for p in code},
        partition=dict(seed=380415,original_shops=432,original_fit=len(fit),excluded_original_shops=excluded,
                       excluded_calibration=72,excluded_engineering_validation=72,fit_groups=sorted(fit)),
        counts=dict(states=state_count,views=2*state_count,distinct_legal_rows=int(arr['offsets'][-1]),
                    originally_queried_rows=len(arr['positions']),fitting_shop_real_environment_steps=fit_steps,
                    actual_paired_causal_terminal_branches=16*len(arr['positions']),
                    recorded_alternative_views=recorded,input_only_alternative_views=neutral,
                    input_only_alternative_retention=neutral/recorded),
        inputs='Input half has two scrambled groups of four public hypothetical releases. Positions use the published action order, with a marked R5 anchor.',
        targets='Signed candidate-minus-anchor completions on the opposite eight shared hypothetical draws. causal uses sequential revelation and a W4D3 replanning controller. hindsight uses an attained schedule on the known hypothetical calendar. Both target arrays preserve all eight outcomes.',
        proposal_selection='All originally measured margins are in the archive. The default iterator exposes only proposals guaranteed by the given input, in input-only order. The joint original proposal sometimes depended on the hidden target-half scoring winner.',
        source_all_432_work=dict(source_steps),
        work_scope='Root branches and source-shop real steps above apply exactly to the 288 fitting shops. The original shard manifests aggregate executed inner and outer decisions across all 432 shops; these aggregate counters are reported separately.',
        feature_names=list(FORECAST_NAMES),default_query_seed=312581,default_scrambles=2,
        draws_per_scramble=4,hypothetical_width=4,hypothetical_depth=3)
    target.with_suffix('.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    return manifest


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=SOURCE)
    parser.add_argument('--output',type=Path,default=DEFAULT_ASSET)
    options=parser.parse_args()
    print(json.dumps(build(options.source,options.output)['counts']),flush=True)
