import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from agent.query_dispatch import ADVISER,CHEAP,RELATION,TOKEN,WIDTH,PairedReturn,QueryActorCritic,pack
from configs.experiment import ROOT
from query_learning import CounterfactualCorpus
from train_drl_epochs import read


def test_query_policy_reverses_paired_value_and_respects_permutation_and_padding():
    torch.manual_seed(3);torch.set_num_threads(1);estimate=PairedReturn().eval()
    a,b,g=torch.randn(7,TOKEN),torch.randn(7,TOKEN),torch.randn(7,35)
    value,event=estimate(a,b,g);reverse,swapped=estimate(b,a,g)
    torch.testing.assert_close(value,-reverse);torch.testing.assert_close(event,swapped.flip(1))
    spec=read(ROOT/'configs/drl_rounds/r11.json');policy=QueryActorCritic(spec).eval()
    rng=np.random.default_rng(491);x=rng.normal(size=(4,WIDTH)).astype(np.float32);x[:,CHEAP:]=0.;x[:,RELATION]=3
    x[0,CHEAP]=1.;x[2,ADVISER]=1.;order=np.array([2,0,3,1]);short=x[[0,2]]
    y,v=policy(*pack([x,short]));rotated,v2=policy(*pack([x[order]]))
    torch.testing.assert_close(rotated[0],y[0,order],atol=1e-5,rtol=1e-5);torch.testing.assert_close(v2[0],v[0]);assert (y[1,2:]<-1e8).all()
    wrong=x.copy();wrong[:,CHEAP]=0
    with pytest.raises(ValueError):policy(*pack([wrong]))


def test_active_case_utility_labels_match_the_public_menu_and_training_shop_partition():
    data=CounterfactualCorpus()
    fitting=[s['shop'] for s in data.meta['shops'] if s['split']=='fit' and s['disagreements']>0]
    assert len(fitting)==175 and np.array_equal(data.fit,fitting) and np.max(data.shop)==215
    assert len(data.background)==3240 and len(data.contests)==2672
    for i in (0,len(data.contests)//2,len(data.contests)-1):
        frame=data.contests[i];a=int(frame[:,CHEAP].argmax());b=int(frame[:,ADVISER].argmax())
        assert a!=b
        np.testing.assert_array_equal(frame[a,:TOKEN],data.a[i].numpy());np.testing.assert_array_equal(frame[b,:TOKEN],data.b[i].numpy())
        np.testing.assert_allclose(frame[:,:28].mean(0),data.g[i,:28].numpy(),atol=1e-6)
    assert data.y[data.shop<180].gt(0).sum()==283 and data.y[data.shop<180].lt(0).sum()==209
