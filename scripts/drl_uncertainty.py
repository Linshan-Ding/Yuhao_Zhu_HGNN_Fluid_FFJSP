"""Descriptive two-level resampling of entire policies and paired scheduling instances."""
from collections import defaultdict

import numpy as np

from result.storage import atomic_json, read_csv, write_csv


def paired_seed_intervals(rows, candidate, draws=5000, seed=20112026):
    """Retain the 18 simulated conditions, the case pairing, and within-policy seed dependence."""
    outcomes=defaultdict(dict);case_cells={}
    for row in rows:
        cell=int(row['cell'])
        if cell<0:
            continue
        case=row['case'];policy=(row['family'],row['method']);unit=(int(row['seed']),case)
        if unit in outcomes[policy] or cell!=case_cells.setdefault(case,cell):
            raise ValueError('Duplicate outcome or inconsistent case stratum')
        outcomes[policy][unit]=float(row['eta'])
    cases=sorted(case_cells)
    strata=[np.array([i for i,c in enumerate(cases) if case_cells[c]==k],dtype=int) for k in sorted(set(case_cells.values()))]
    if not cases or len(set(map(len,strata)))!=1:
        raise ValueError('Each design cell requires the same positive number of cases')
    matrices={}
    for key,rows_by_unit in outcomes.items():
        seeds=sorted({s for s,_ in rows_by_unit})
        if len(seeds) not in (1,3) or any((s,c) not in rows_by_unit for s in seeds for c in cases):
            raise ValueError(f'Incomplete seed-by-instance matrix for {key}')
        matrices[key]=np.array([[rows_by_unit[s,c] for c in cases] for s in seeds])
    current=matrices['deep',candidate]
    if current.shape[0]!=3:
        raise ValueError('The proposed model requires all three training seeds')
    rng=np.random.default_rng(seed)
    cc=np.concatenate([rng.choice(indices,(draws,len(indices)),replace=True) for indices in strata],axis=1)
    selected=rng.integers(3,size=(draws,3))
    def means(values,seeds):
        return values[seeds[:,:,None],cc[:,None,:]].mean(axis=(1,2))
    main=means(current,selected)
    groups=defaultdict(list);effects=[]
    for (family,method),values in sorted(matrices.items()):
        if family=='deep':
            continue
        if len(values)==1:
            ids=np.zeros((draws,1),dtype=int)
            mode='deterministic'
        elif family in ('initial','reset_continuation','neural_only','attainable_only','transfer_only'):
            ids=selected
            mode='paired neural initialization or checkpoint'
        else:
            ids=rng.integers(len(values),size=(draws,len(values)))
            mode='independent training seeds'
        differences=main-means(values,ids)
        lo,hi=np.quantile(differences,[.025,.975])
        effects.append(dict(family=family,method=method,lead=float(current.mean()-values.mean()),
                            lo=float(lo),hi=float(hi),positive_fraction=float((differences>1e-10).mean()),
                            seed_pairing=mode))
        kind='external' if family in ('fixed','stream','planner','rule') else 'mechanism'
        groups[kind].append(differences)
    groups['all']=groups['external']+groups['mechanism']
    joint={}
    for family,vectors in groups.items():
        if not vectors:
            continue
        smallest=np.min(vectors,axis=0)
        lo,hi=np.quantile(smallest,[.025,.975])
        joint[family]=dict(comparisons=len(vectors),lo=float(lo),hi=float(hi),
                           all_positive_fraction=float((smallest>1e-10).mean()))
    return effects,dict(draws=draws,seed=seed,cases=len(cases),training_seeds=3,strata=len(strata),groups=joint)


def export(evidence,panel,number):
    effects,joint=paired_seed_intervals(read_csv(evidence/f'panel_{panel}_scores.csv'),f'r{number:02}')
    write_csv(evidence/'confirmation_case_and_seed_intervals.csv',effects)
    atomic_json(evidence/'confirmation_joint_uncertainty.json',joint)
