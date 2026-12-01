"""Seed and case resampling keeps deterministic baselines and matched neural ablations distinct."""
from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from drl_uncertainty import paired_seed_intervals


def scores():
    rows=[]
    for cell in (0,1):
        for rep in (0,1,2):
            key=dict(cell=cell,case=f'c{cell}-{rep}')
            baseline=.35+.1*cell+.02*rep
            rows.append(dict(**key,family='rule',method='spt',seed=0,eta=baseline))
            rows.append(dict(**key,family='prior_only',method='r08',seed=1,eta=baseline))
            for seed in (1,2,3):
                for family,offset in [('deep',.04),('initial',.02),('neural_only',.04)]:
                    rows.append(dict(**key,family=family,method='r08',seed=seed,eta=baseline+offset+.03*seed))
    return rows


def test_seed_case_intervals_keep_paired_differences_and_ties():
    effects,joint=paired_seed_intervals(scores(),'r08',draws=250)
    matched=next(r for r in effects if r['family']=='initial')
    np.testing.assert_allclose([matched[k] for k in ('lo','hi','lead')],.02)
    tied=next(r for r in effects if r['family']=='neural_only')
    assert tied['positive_fraction']==0 and abs(tied['hi'])<1e-12
    assert joint['groups']['all']['all_positive_fraction']==0
    assert joint['groups']['external']['all_positive_fraction']==1
    assert joint['training_seeds']==3 and joint['cases']==6


def test_seed_case_intervals_reject_duplicate_and_incomplete_units():
    rows=scores()
    with pytest.raises(ValueError,match='Duplicate'):
        paired_seed_intervals([*rows,rows[0]],'r08',draws=3)
    with pytest.raises(ValueError,match='Incomplete'):
        paired_seed_intervals(rows[:-1],'r08',draws=3)
