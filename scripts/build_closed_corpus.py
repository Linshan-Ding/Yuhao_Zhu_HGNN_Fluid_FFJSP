"""Build the round-nine training-only asset with independent feature/target future halves."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from agent.intervention_frame import DEFAULT_ASSET,DEFAULT_GAP,INTERVENTION_NAMES,frame_from_margins,query_rows

SOURCE=ROOT/'result'/'drl_epoch_pilot'/'qa'/'closed_loop_lab'/'synthetic_teacher_v1.npz'
SOURCE_HASH='edb5dfc905bcd2a43bba4e6299b92c1f98c94e2b659c7e632510c7b72973dc5e'
COMPONENTS=(ROOT/'agent'/'closed_return.py',ROOT/'agent'/'closed_return_kernel.cpp',
            ROOT/'agent'/'intervention_frame.py',Path(__file__).resolve())


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def partitions(original):
    train=np.flatnonzero(original==0)
    if len(train)!=120:
        raise ValueError('The fixed source must contain its original 120 training shops')
    def rank(g):
        return hashlib.sha256(f'r09-public-corpus-calibration-v1/{int(g)}'.encode()).digest()
    internal=set(sorted(train,key=rank)[:24])
    return {int(g):int(g in internal) for g in train}


def export_arrays(source):
    selected=partitions(source['shop_split'])
    groups=source['shop_group']
    raw=source['raw_actions']; base=source['r5_frame']; local=source['fixed_local_score']
    choices=source['query_row']; delta=source['paired_delta']
    legal_offsets=source['legal_offsets']; query_offsets=source['query_offsets']; original_work=source['model_work']
    xx=[[],[]]; yy=[[],[]]; kept=[]; masks=[]; lengths=[]; anchors=[]; shops=[]; folds=[]; costs=[]
    for i,g in enumerate(groups):
        if int(g) not in selected:
            continue
        lo,hi=legal_offsets[i:i+2]
        q,r=query_offsets[i:i+2]
        candidates=query_rows(raw[lo:hi],base[lo:hi,28],local[lo:hi],DEFAULT_GAP)
        recorded={int(row):q+j for j,row in enumerate(choices[q:r])}
        if any(int(a) not in recorded for a in candidates):
            raise ValueError('An online query has no matching engineering terminal label')
        pick=[recorded[int(a)] for a in candidates]
        observed=delta[pick].T
        if observed.shape!=(16,len(candidates)) or np.any(observed[:,0]!=0):
            raise ValueError('The two independent eight-draw blocks must share a zero incumbent margin')
        mask=np.zeros(hi-lo,dtype=np.bool_)
        mask[candidates]=True
        for orientation in range(2):
            inputs=observed[orientation*8:orientation*8+8]
            other=1-orientation
            targets=observed[other*8:other*8+8]
            x=frame_from_margins(base[lo:hi],local[lo:hi],candidates,inputs)
            target=np.zeros((hi-lo,8),dtype=np.int16)
            target[candidates]=targets.T
            xx[orientation].append(x)
            yy[orientation].append(target)
        kept.append(i); masks.append(mask); lengths.append(hi-lo); anchors.append(candidates[0])
        shops.append(g); folds.append(selected[int(g)]); costs.append(original_work[i,-1])
    return dict(x=np.stack([np.concatenate(v) for v in xx]),
                target_draws=np.stack([np.concatenate(v) for v in yy]),target_mask=np.concatenate(masks),
                offsets=np.cumsum([0,*lengths],dtype=np.int32),anchor=np.asarray(anchors,dtype=np.int32),
                group=np.asarray(shops,dtype=np.int32),split=np.asarray(folds,dtype=np.int8),
                source_state=np.asarray(kept,dtype=np.int32),original_sixteen_draw_model_steps=np.asarray(costs,dtype=np.int64))


def build(source=SOURCE,target=DEFAULT_ASSET):
    source,target=Path(source),Path(target)
    if checksum(source)!=SOURCE_HASH:
        raise ValueError('The engineering source does not match the registered immutable archive')
    with np.load(source,allow_pickle=False) as data:
        arrays=export_arrays(data)
    target.parent.mkdir(parents=True,exist_ok=True)
    fd,temp=tempfile.mkstemp(dir=target.parent,suffix='.npz')
    os.close(fd)
    try:
        np.savez_compressed(temp,**arrays)
        os.replace(temp,target)
    finally:
        Path(temp).unlink(missing_ok=True)
    strata={}
    for split,name in enumerate(('train','calibration')):
        ids=np.flatnonzero(arrays['split']==split)
        alt=sum(int((arrays['x'][0,arrays['offsets'][i]:arrays['offsets'][i+1],30]==1).sum()) for i in ids)
        strata[name]=dict(shops=len(np.unique(arrays['group'][ids])),states=len(ids),queried_alternatives=alt)
    meta=dict(schema='closed-terminal-corpus-1',source_sha256=SOURCE_HASH,asset_sha256=checksum(target),
              code_sha256={p.relative_to(ROOT).as_posix():checksum(p) for p in COMPONENTS},
              selection='Original engineering training partition only. SHA-256 sorting of anonymous training-shop groups reserves 24 of 120 for internal calibration; both orientations of each state stay with its group.',
              orientations='x[0] uses draws 0..7; target_draws[0] uses 8..15. x[1] uses the reverse. The public corpus_frames loader allows the swapped orientation only for training.',
              labels='Signed extra on-time completions relative to the unique R5 root, under the same causal W4D3 closed continuation. target_mask is true for the anchor and queried alternatives only.',
              shaping='No shaped reward, no private order records, no online trajectory or decision label from any evaluation panel.',
              counts=strata,feature_names=INTERVENTION_NAMES,closed_gap=DEFAULT_GAP,
              work_scope='Original model-step evidence covers all 16 draws and all originally recorded proposals per retained source state; online calls meter their own actual work.')
    target.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
    return meta


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=SOURCE)
    parser.add_argument('--output',type=Path,default=DEFAULT_ASSET)
    args=parser.parse_args()
    print(json.dumps(build(args.source,args.output)['counts']),flush=True)
